import h5py
import numpy as np

from limlike.lines import line_key


def load_ll(path, ell_mask):
    out = {}
    with h5py.File(path, 'r') as f:
        for name, group in f['ll_pairs'].items():
            out[tuple(name.split('x'))] = {tuple(map(float, key.split('_'))): cl[ell_mask]
                                           for key, cl in group.items()}
    return out


def load_gal(path, ell_mask):
    gl, gg = {}, {}
    with h5py.File(path, 'r') as f:
        for line, group in f['gl_pairs'].items():
            gl[line] = {}
            for key, cl in group.items():
                zs, nu = key.split('_nu_')
                z_gal = tuple(float(x) for x in zs.replace('zgal_', '').split('_'))
                gl[line][(z_gal, float(nu))] = cl[ell_mask]
        for key, cl in f['gg_pairs'].items():
            z1, z2 = key.split('_z2_')
            gg[(tuple(float(x) for x in z1.replace('z1_', '').split('_')),
                tuple(float(x) for x in z2.split('_')))] = cl[ell_mask]
    return gl, gg


# the lookups return 0.0 for a pair with no template

def ll(tmpl, nu1, nu2, J1, J2):
    pairs = tmpl.get((line_key(J1), line_key(J2)), {})
    key = (round(nu1, 2), round(nu2, 2))
    return pairs.get(key, pairs.get(key[::-1], 0.0))


def gl(tmpl, z_gal, nu, J):
    key = (tuple(round(x, 6) for x in z_gal), round(nu, 2))
    return tmpl.get(line_key(J), {}).get(key, 0.0)


def gg(tmpl, z1, z2):
    k1, k2 = tuple(round(x, 6) for x in z1), tuple(round(x, 6) for x in z2)
    return tmpl.get((k1, k2), tmpl.get((k2, k1), 0.0))


def load_transfer(path, ell_mask):
    tf = np.load(path, allow_pickle=True).item()
    T = {k: np.asarray(v)[ell_mask] for k, v in tf['ll_transfer'].items()}
    return T, np.asarray(tf['ll_operator']), [round(float(f), 2) for f in tf['operator_freqs']]


def pair_transfer(T, nu1, nu2):
    key = (round(float(nu1), 2), round(float(nu2), 2))
    return T[key] if key in T else T[key[::-1]]


def cleaned_noise(M, freqs, noise_power):
    # M N M^T. T doesn't carry the noise, and the raw N is up to 21% too high at the band edges and has no
    # cross-frequency term
    N = np.array([noise_power[f] for f in freqs])
    C = M @ (N[:, None] * M.T)
    return {(f1, f2): float(C[a, b]) for a, f1 in enumerate(freqs) for b, f2 in enumerate(freqs)}
