import numpy as np

from limlike.lines import line_rest_freq


def make_co_mask(freqs, zbins, J_lines, pad=2.0):
    mask = np.ones(len(freqs), dtype=bool)
    for zbin in zbins:
        for J in J_lines:
            nu_rest = line_rest_freq(J)
            nu_lo = nu_rest / (1.0 + zbin[1]) - pad
            nu_hi = nu_rest / (1.0 + zbin[0]) + pad
            if nu_hi >= freqs.min() and nu_lo <= freqs.max():
                mask[(freqs >= nu_lo) & (freqs <= nu_hi)] = False
    return mask


def adaptive_mbb_pad(freqs, zbin, J_lines, pad_nominal,
                     hf_frac=0.7, min_hf_channels=5, pad_step=0.5):
    nu_hf = freqs.min() + hf_frac * (freqs.max() - freqs.min())
    p = pad_nominal
    while p >= 0:
        mask = make_co_mask(freqs, [zbin], J_lines, p)
        if int(np.sum(mask & (freqs >= nu_hf))) >= min_hf_channels:
            break
        p -= pad_step
    else:
        p, mask = 0.0, make_co_mask(freqs, [zbin], J_lines, 0.0)
    p = max(p, 0.0)
    # an unconstrained fit would quietly leave the continuum in the transfer function
    if mask.sum() < 3:
        raise RuntimeError(
            f'Cleaning mask for z-bin {zbin} leaves only {int(mask.sum())} channels '
            f'even at pad=0 (J_lines={J_lines}, band {freqs.min():.0f}-'
            f'{freqs.max():.0f} GHz). Revisit cleaning_lines, mbb_pad or the band.')
    return p, mask


def gl_cleaning_masks(freqs, gal_zbins, config):
    nu_hf = freqs.min() + config['hf_frac'] * (freqs.max() - freqs.min())
    masks = {}
    print('Per-bin CO masks:')
    for zb in gal_zbins:
        pad, mask = adaptive_mbb_pad(freqs, zb, config['cleaning_lines'], config['mbb_pad'],
                                     hf_frac=config['hf_frac'],
                                     min_hf_channels=config['min_hf_channels'])
        masks[zb] = mask
        n_hf = int(np.sum(mask & (freqs >= nu_hf)))
        note = f"  ** pad reduced {config['mbb_pad']} -> {pad:.1f}" if pad < config['mbb_pad'] else ''
        print(f'  z={zb}: {mask.sum()}/{len(mask)} channels unmasked, '
              f'{n_hf} above {nu_hf:.0f} GHz{note}')
    return masks


def _vandermonde(freqs, poly_order):
    nu_norm = (freqs - freqs.mean()) / freqs.std()
    return np.column_stack([nu_norm**k for k in range(poly_order + 1)])


def masked_poly_detrend_cube(cube_uk, freqs, mask, poly_order=2):
    V = _vandermonde(freqs, poly_order)
    cube_2d = cube_uk.reshape(cube_uk.shape[0], -1)
    coeffs, _, _, _ = np.linalg.lstsq(V[mask], cube_2d[mask], rcond=None)
    return (cube_2d - V @ coeffs).reshape(cube_uk.shape)


def poly_detrend_operator(freqs, mask, poly_order=2):
    V = _vandermonde(freqs, poly_order)
    M = np.eye(len(freqs))
    M[:, mask] -= V @ np.linalg.pinv(V[mask])
    return M
