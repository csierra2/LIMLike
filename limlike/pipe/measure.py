import itertools

import numpy as np
from pixell import enmap

from limlike.power_spectrum import cross_power

from .lines import cube_ext, valid_line_ratios
from .tile_io import load_cube_uk


def build_ll_pairs(freqs, config):
    all_pairs = list(itertools.combinations_with_replacement(freqs, 2))
    if not config['restrict_ll_pairs']:
        return all_pairs
    ratios = valid_line_ratios(config['analysis_lines'])
    kept = [(nu1, nu2) for nu1, nu2 in all_pairs
            if np.isclose(nu1, nu2, atol=0.1)
            or any(np.isclose(max(nu1, nu2) / min(nu1, nu2), r, rtol=config['ratio_rtol'])
                   for r in ratios)]
    print(f"LL pair restriction: kept {len(kept)}/{len(all_pairs)} pairs "
          f"(autos + valid-ratio crosses, rtol={config['ratio_rtol']})")
    return kept


def gg_pairs(gal_zbins):
    return ([(zb, zb) for zb in gal_zbins],
            [(z1, z2) for i, z1 in enumerate(gal_zbins) for z2 in gal_zbins[i + 1:]])


def apod_window(wcs, shape, apod_pix):
    return enmap.apod(enmap.ones(shape, wcs), width=apod_pix)


def as_map(cube, wcs, window):
    # a view, so cube is demeaned in place
    omap = enmap.ndmap(cube, wcs)
    omap -= (omap * window).sum(axis=(-2, -1), keepdims=True) / window.sum()
    return omap


def line_maps(config, tile, lines, freqs, fmask):
    maps = {}
    for L in lines:
        cube, wcs = load_cube_uk(config, tile, cube_ext(L, config['line_ext_overrides']),
                                 freqs, fmask)
        if not maps:
            window = apod_window(wcs, cube.shape[-2:], config['apod_pix'])
        maps[L] = as_map(cube, wcs, window)
    return maps, window


def galaxy_maps(gal_counts, n_bins, wcs, window):
    gmaps = enmap.zeros((n_bins,) + window.shape, wcs)
    for j in range(n_bins):
        n_bar = np.mean(gal_counts[j])
        gmaps[j] = (gal_counts[j] - n_bar) / n_bar
    return as_map(gmaps, wcs, window)


def bandpower(map1, map2, window, binning):
    return cross_power(map1, map2, taper=window, lmin=binning['ell_min'],
                       lmax=binning['ell_max'], num_bins=binning['N_lbin'],
                       log_bin=binning['log_bin'])[1]


def _columns(rows, binning):
    return np.reshape(rows, (len(rows), binning['N_lbin'])).T


def ll_spectra(omap, ll_pairs, freqs, window, binning):
    idx = {nu: i for i, nu in enumerate(freqs)}
    return _columns([bandpower(omap[idx[a]], omap[idx[b]], window, binning)
                     for a, b in ll_pairs], binning)


def gl_spectra(gmap, omap, window, binning):
    return _columns([bandpower(gmap, chan, window, binning) for chan in omap], binning)


def gg_spectra(gmaps, window, binning):
    n = len(gmaps)
    auto = [bandpower(gmaps[i], gmaps[i], window, binning) for i in range(n)]
    cross = [bandpower(gmaps[i], gmaps[j], window, binning)
             for i in range(n) for j in range(i + 1, n)]
    return _columns(auto, binning), _columns(cross, binning)


def ell_edges(binning):
    if binning['log_bin']:
        return np.logspace(np.log10(binning['ell_min']), np.log10(binning['ell_max']),
                           binning['N_lbin'] + 1)
    return np.linspace(binning['ell_min'], binning['ell_max'], binning['N_lbin'] + 1)


def ell_axis(binning):
    edges = ell_edges(binning)
    return (edges[1:] + edges[:-1]) / 2.0, np.diff(edges)


def gal_shot(tile_counts, gal_zbins, wcs, window):
    pixel_sr = abs(wcs.wcs.cdelt[0] * wcs.wcs.cdelt[1]) * (np.pi / 180)**2
    n_pix = window.shape[-2] * window.shape[-1]
    print('\n=== Galaxy Shot Noise ===')
    shot = {}
    for j, zb in enumerate(gal_zbins):
        n_bar_pix = np.sum([counts[j] for counts in tile_counts]) / (len(tile_counts) * n_pix)
        shot[zb] = (1.0 / n_bar_pix) * pixel_sr if n_bar_pix > 0 else 0.0
        print(f'z={zb}: N_bar={n_bar_pix:.2f} gal/pix, N_shot={shot[zb]:.2e}')
    return shot


def sky_area_deg2(wcs, window):
    w2 = float(np.mean(window**2))
    w4 = float(np.mean(window**4))
    return window.shape[-2] * window.shape[-1] * abs(wcs.wcs.cdelt[0] * wcs.wcs.cdelt[1]) * w2**2 / w4
