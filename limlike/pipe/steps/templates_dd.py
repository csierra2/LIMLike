import os
import pickle
from itertools import combinations_with_replacement

import h5py
import numpy as np
from scipy.interpolate import interp1d

from limlike.lines import line_freqs, line_key, line_rest_freq

from .. import paths

eps = 1e-12
gzip = dict(compression='gzip', compression_opts=4)


def _interp(d):
    return interp1d(np.asarray(d['zbins']), np.asarray(d['MAPs']), fill_value='extrapolate')


def fiducial_functions(fid):
    amp = {L: _interp(d) for L, d in fid.items()
           if L in line_freqs and isinstance(d, dict) and 'zbins' in d}
    shot = {L: _interp(d) for L, d in fid.get('shot_noise', {}).items()}
    rgl = {L: _interp(d) for L, d in fid.get('r_GL', {}).items()}
    bias = _interp(fid['bias_gal'])
    rsc = fid.get('r_shot_cross', {})

    def A(L, z): return 10 ** float(amp[L](z))
    def S(L, z): return 10 ** float(shot[L](z)) if L in shot else 0.0
    def b(z): return float(bias(z))
    def r_gl(L, z): return float(rgl[L](z)) if L in rgl else 1.0

    def S_cross(lo, hi, z_lo, z_hi):
        rho = rsc.get(f'{lo}x{hi}', rsc.get(f'{hi}x{lo}'))
        if rho is None:
            return None
        return float(rho) * np.sqrt(max(S(lo, z_lo) * S(hi, z_hi), 0.0))

    return A, S, b, r_gl, S_cross


def _round_pair(a, b):
    return round(float(a), 2), round(float(b), 2)


def _round_z(zb):
    return tuple(round(z, 6) for z in zb)


def transfer_lookups(config):
    if not config['apply_transfer']:
        return (lambda nu1, nu2: 1.0), (lambda zb, nu: 1.0)
    tf = np.load(paths.transfer(config), allow_pickle=True).item()
    ll_tf = {_round_pair(*k): v for k, v in tf['ll_transfer'].items()}
    gl_tf = {(_round_z(zb), round(float(nu), 2)): v for (zb, nu), v in tf['gl_transfer'].items()}

    def T_ll(nu1, nu2):
        return ll_tf.get(_round_pair(nu1, nu2), ll_tf.get(_round_pair(nu2, nu1), 1.0))

    def T_gl(zb, nu):
        return gl_tf.get((_round_z(zb), round(nu, 2)), 1.0)

    return T_ll, T_gl


def ll_templates(comps, cross, fid, config, T_ll):
    A, S, _, _, S_cross = fiducial_functions(fid)
    # F has no r_ll_values on purpose, so r_ll is 1.0 here and in the likelihood
    r_ll_fid = fid.get('r_ll_values') or {}
    zmax = config['line_zmax']
    ll_pairs = [_round_pair(*p) for p in comps['ll_pairs']]
    ll_mean = {L: v.mean(-1) for L, v in comps['ll_data'].items()}
    cross_mean = {k: v.mean(-1) for k, v in cross['ll_cross_data'].items()}

    for J1, J2 in combinations_with_replacement(config['analysis_lines'], 2):
        L1, L2 = line_key(J1), line_key(J2)
        entries = {}
        if L1 == L2:
            for j, (nu1, nu2) in enumerate(ll_pairs):
                z = line_rest_freq(J1) / nu1 - 1
                # no same-line cross-nu entries: they're noise and would let unmodeled pairs into the data vector
                if abs(nu1 - nu2) > 1e-6 or z < 0 or z > zmax.get(L1, np.inf):
                    continue
                denom = A(L1, z) ** 2
                if denom >= eps:
                    entries[(nu1, nu2)] = (ll_mean[L1][:, j] - S(L1, z)) / denom * T_ll(nu1, nu2)
        else:
            # the cross file and the likelihood both put the lower-rest line first, at the lower channel nu_lo
            lo, hi = sorted((L1, L2), key=line_rest_freq)
            label = f'{lo}x{hi}'
            if label not in cross_mean:
                continue
            r_ll = float(r_ll_fid.get('__'.join(sorted((L1, L2))), 1.0))
            for j, (nu_lo, nu_hi) in enumerate(cross['ll_cross_pairs'][label]):
                nu_lo, nu_hi = _round_pair(nu_lo, nu_hi)
                z_lo = line_rest_freq(lo) / nu_lo - 1
                z_hi = line_rest_freq(hi) / nu_hi - 1
                if (z_lo < 0 or z_hi < 0
                        or z_lo > zmax.get(lo, np.inf) or z_hi > zmax.get(hi, np.inf)):
                    continue
                meas = cross_mean[label][:, j]
                s_x = S_cross(lo, hi, z_lo, z_hi)
                if s_x is not None:
                    meas = meas - s_x
                denom = A(lo, z_lo) * A(hi, z_hi) * r_ll
                if abs(denom) >= eps:
                    entries[(nu_lo, nu_hi)] = meas / denom * T_ll(nu_lo, nu_hi)
        if entries:
            yield (f'{L1}x{L2}' if L1 == L2 else label), entries


def gl_templates(comps, fid, config, T_gl):
    A, _, b, r_gl, _ = fiducial_functions(fid)
    zmax = config['line_zmax']
    gl_pairs = [(_round_z(zb), round(float(nu), 2)) for zb, nu in comps['gl_pairs']]
    for J in config['analysis_lines']:
        L = line_key(J)
        gl_mean = comps['gl_data'][L].mean(-1)
        entries = {}
        for i, (zb, nu) in enumerate(gl_pairs):
            z_lim = line_rest_freq(J) / nu - 1
            if z_lim < 0 or z_lim > zmax.get(L, np.inf):
                continue
            zc = float(np.mean(zb))
            # the likelihood puts r_GL back in both the model and the covariance, so never strip one side only
            denom = b(zc) * A(L, z_lim) * r_gl(L, zc)
            if abs(denom) >= eps:
                entries[(zb, nu)] = gl_mean[:, i] / denom * T_gl(zb, nu)
        if entries:
            yield L, entries


def gg_templates(comps, fid):
    _, _, b, _, _ = fiducial_functions(fid)
    shot = {_round_z(k): v for k, v in comps['gal_shot'].items()}
    out = {}
    for kind in ('auto', 'cross'):
        mean = comps[f'gg_{kind}_data'].mean(-1)
        for i, (z1, z2) in enumerate(comps[f'gg_{kind}_pairs']):
            z1, z2 = _round_z(z1), _round_z(z2)
            meas = mean[:, i] - shot[z1] if kind == 'auto' else mean[:, i]
            denom = b(float(np.mean(z1))) * b(float(np.mean(z2)))
            if abs(denom) >= eps:
                out[(z1, z2)] = meas / denom
    return out


def _zname(zb):
    return '_'.join(f'{z:.6f}' for z in zb)


def run(config):
    comps = np.load(paths.comps_ens(config), allow_pickle=True).item()
    cross = np.load(paths.crossline_ens(config), allow_pickle=True).item()
    with open(paths.fiducials_binned(config), 'rb') as f:
        fid = pickle.load(f)
    T_ll, T_gl = transfer_lookups(config)
    os.makedirs(config['templates_path'], exist_ok=True)

    # write to .partial and rename once complete, so a crash can't leave a file --skip-existing would trust
    out_ll = paths.dd_ll(config)
    with h5py.File(out_ll + '.partial', 'w') as f:
        f.create_dataset('ells', data=comps['ells'])
        grp = f.require_group('ll_pairs')
        for label, entries in ll_templates(comps, cross, fid, config, T_ll):
            g = grp.create_group(label)
            for (nu1, nu2), cl in entries.items():
                g.create_dataset(f'{nu1:.2f}_{nu2:.2f}', data=cl.astype(np.float32), **gzip)
            print(f'  LL {label}: {len(entries)} pairs'
                  + ('' if label.split('x')[0] == label.split('x')[1] else '  [cross-line]'))
    os.replace(out_ll + '.partial', out_ll)
    print(f'Saved: {out_ll}')

    out_gal = paths.dd_gal(config)
    with h5py.File(out_gal + '.partial', 'w') as f:
        f.create_dataset('ells', data=comps['ells'])
        gl_grp = f.require_group('gl_pairs')
        gg_grp = f.require_group('gg_pairs')
        for L, entries in gl_templates(comps, fid, config, T_gl):
            g = gl_grp.create_group(L)
            for (zb, nu), cl in entries.items():
                g.create_dataset(f'zgal_{_zname(zb)}_nu_{nu:.2f}', data=cl.astype(np.float32), **gzip)
            print(f'  GL {L}: {len(entries)} pairs')
        gg = gg_templates(comps, fid)
        for (z1, z2), cl in gg.items():
            gg_grp.create_dataset(f'z1_{_zname(z1)}_z2_{_zname(z2)}', data=cl.astype(np.float32), **gzip)
        print(f'  GG: {len(gg)} pairs (auto shot-subtracted)')
    os.replace(out_gal + '.partial', out_gal)
    print(f'Saved: {out_gal}')
    return out_ll, out_gal
