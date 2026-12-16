import hashlib
import os
import pickle

import numpy as np

from limlike import templates
from limlike.lines import line_key, line_rest_freq


def spec_fields(spec):
    t, key = spec
    if t == 'gl':
        return ('gal', key[0]), ('ll', key[1])
    kind = 'gal' if t == 'gg' else 'll'
    return (kind, key[0]), (kind, key[1])


def field_power(like, fields):
    fid = like.fid
    chans = [v for t, v in fields if t == 'll']
    gals = [v for t, v in fields if t == 'gal']
    ci = {nu: i for i, nu in enumerate(chans)}
    C, G = len(chans), len(gals)
    P = np.zeros((like.n_ell, C + G, C + G))

    # fiducial amplitude and shot of each line in each channel, zero where the line is out of band
    z = {J: line_rest_freq(J) / np.array(chans) - 1 for J in like.J_range}
    amp = {J: np.array([10**fid.amp(J, zi) if zi >= 0 else 0.0 for zi in z[J]]) for J in like.J_range}

    for J1 in like.J_range:
        for J2 in like.J_range:
            # the templates are stored lower channel first, so fill the upper triangle, a (lo, hi) key winning
            T = np.zeros((like.n_ell, C, C))
            pairs = like.ll_templates_cov.get((line_key(J1), line_key(J2)), {})
            for flip in (True, False):
                for (n1, n2), cl in pairs.items():
                    if (n1 > n2) == flip and n1 in ci and n2 in ci:
                        lo, hi = sorted((ci[n1], ci[n2]))
                        T[:, lo, hi] = cl
            P[:, :C, :C] += fid.r_ll(J1, J2) * amp[J1][:, None] * amp[J2][None, :] * T
    iu = np.triu_indices(C, 1)
    P[:, iu[1], iu[0]] = P[:, iu[0], iu[1]]
    # shot only on the auto-frequency spectra, or the Knox covariance goes near rank 1 at high ell
    for i, nu in enumerate(chans):
        P[:, i, i] += sum(fid.shot(J, z[J][i]) for J in like.J_range if z[J][i] >= 0)
        if like.noise_power:
            P[:, i, i] += like._noise_power(nu)

    bias = np.array([fid.bias(np.mean(v)) for v in gals])
    for i, va in enumerate(gals):
        for j, vb in enumerate(gals):
            P[:, C + i, C + j] = bias[i] * bias[j] * templates.gg(like.gg_templates_cov, va, vb)
        P[:, C + i, C + i] += fid.gal_shot(va)

    for J in like.J_range:
        for i, z_gal in enumerate(gals):
            r = fid.r_corr(J) * fid.r_gl(J, z_gal) * bias[i]
            for j, nu in enumerate(chans):
                if z[J][j] >= 0:
                    P[:, C + i, j] += r * amp[J][j] * templates.gl(like.gl_templates_cov, z_gal, nu, J)
    P[:, :C, C:] = P[:, C:, :C].transpose(0, 2, 1)
    return P


def knox(like):
    pairs = [spec_fields(s) for s in like.specs]
    fields = sorted({f for p in pairs for f in p}, key=lambda f: (f[0] == 'gal', f[1]))
    idx = {f: i for i, f in enumerate(fields)}
    a = np.array([idx[p[0]] for p in pairs])
    b = np.array([idx[p[1]] for p in pairs])
    P = field_power(like, fields)

    prefactor = 1.0 / ((2 * like.ells + 1) * like.delta_ells * like.fsky)
    cov = (P[:, a[:, None], a[None, :]] * P[:, b[:, None], b[None, :]]
           + P[:, a[:, None], b[None, :]] * P[:, b[:, None], a[None, :]]) * prefactor[:, None, None]
    like.log.info(f'Covariance: {like.n_spec} spectra from {len(fields)} fields')
    for i, c in enumerate(cov):
        ev = np.linalg.eigvalsh(c)
        like.log.info(f'  ell[{i}]: eig {ev[0]:.2e} to {ev[-1]:.2e}, {np.sum(ev < 0)} negative, '
                      f'nan={np.any(np.isnan(c))}')
    return cov


def truncate(like, cov, tol_rel=1e-8):
    U_keep, evs_keep = [], []
    for i, c in enumerate(cov):
        evs, V = np.linalg.eigh(c)
        keep = evs > evs[-1] * tol_rel
        U_keep.append(V[:, keep])
        evs_keep.append(evs[keep])
        like.log.info(f'Truncate ell[{i}]: kept {keep.sum()}/{len(evs)} modes '
                      f'(min kept {evs[keep][0]:.2e}, max {evs[-1]:.2e})')
    return U_keep, evs_keep


def fingerprint(like):
    # cov_inflate, model_unc and include_noise are gone but stay hashed at their old values, so older caches stay valid
    h = hashlib.sha256()
    _digest({'fsky': like.fsky, 'include_noise': bool(like.noise_power),
             'noise_power': like.noise_power, 'gg_cov_inflate': 1.0, 'll_cov_inflate': 1.0,
             'model_unc': 0.0, 'cov_reg': like.cov_reg, 'transfer_file': like.transfer_file,
             'n_spec': like.n_spec, 'n_ell': like.n_ell}, h)
    _digest(like.ells, h)
    _digest(like.delta_ells, h)
    _digest(like.specs, h)
    _digest(like.fiducial_amps, h)
    files = [like.templates_ll, like.templates_gal, like.templates_ll_ideal, like.templates_gal_ideal]
    if isinstance(like.data_file, str):
        files.append(like.data_file)
    for path in files:
        if path and os.path.exists(path):
            st = os.stat(path)
            _digest((path, st.st_size, st.st_mtime_ns), h)
    return h.hexdigest()


def _digest(obj, h):
    if isinstance(obj, np.ndarray):
        h.update(b'ndarray')
        h.update(str(obj.dtype).encode())
        h.update(str(obj.shape).encode())
        h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, np.generic):
        h.update(repr(obj.item()).encode())
    elif isinstance(obj, dict):
        h.update(b'dict')
        for k in sorted(obj, key=repr):
            _digest(k, h)
            _digest(obj[k], h)
    elif isinstance(obj, (list, tuple)):
        h.update(b'seq')
        for v in obj:
            _digest(v, h)
    else:
        h.update(repr(obj).encode())


def load_cache(path, fp):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        cache = pickle.load(f)
    return cache if cache['fingerprint'] == fp else None


def save_cache(path, cache):
    # pid-unique tmp and an atomic replace, so MPI ranks writing at once don't clobber each other
    tmp = f'{path}.tmp.{os.getpid()}'
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(tmp, 'wb') as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
