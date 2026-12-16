import os
import time

import numpy as np
import tqdm

from .. import paths
from ..lines import cube_ext
from ..measure import (apod_window, as_map, build_ll_pairs, ell_axis, gal_shot,
                       galaxy_maps, gg_pairs, gg_spectra, gl_spectra, ll_spectra,
                       sky_area_deg2)
from ..tile_io import load_cube_uk, load_gal_cat, load_gal_zbins, read_freq_grid, select_tiles


def run(config):
    start = time.time()
    tiles = select_tiles(config)
    lines = config['analysis_lines']
    exts = [cube_ext(L, config['line_ext_overrides']) for L in lines]
    n_sim = len(tiles)

    freqs, fmask, _ = read_freq_grid(config, tiles[0], exts[0])
    gal_zbins, sigma_z = load_gal_zbins(config, tiles[0])
    ll_pairs = build_ll_pairs(freqs, config)
    gl_pairs = [(zb, nu) for zb in gal_zbins for nu in freqs]
    gg_auto_pairs, gg_cross_pairs = gg_pairs(gal_zbins)

    n_ell = config['N_lbin']
    ll = {L: np.zeros((n_ell, len(ll_pairs), n_sim)) for L in lines}
    gl = {L: np.zeros((n_ell, len(gl_pairs), n_sim)) for L in lines}
    gg_auto = np.zeros((n_ell, len(gg_auto_pairs), n_sim))
    gg_cross = np.zeros((n_ell, len(gg_cross_pairs), n_sim))
    counts = []

    for s, tile in enumerate(tqdm.tqdm(tiles)):
        gal_counts = load_gal_cat(config['gal_cats_base'], config['gal_name'], tile)['gal_counts']
        counts.append([np.sum(c) for c in gal_counts[:len(gal_zbins)]])
        for L, ext in zip(lines, exts):
            cube, wcs = load_cube_uk(config, tile, ext, freqs, fmask)
            if L == lines[0]:
                window = apod_window(wcs, cube.shape[-2:], config['apod_pix'])
                gmaps = galaxy_maps(gal_counts, len(gal_zbins), wcs, window)
            omap = as_map(cube, wcs, window)
            ll[L][:, :, s] = ll_spectra(omap, ll_pairs, freqs, window, config)
            gl[L][:, :, s] = np.concatenate([gl_spectra(g, omap, window, config) for g in gmaps],
                                            axis=1)
        gg_auto[:, :, s], gg_cross[:, :, s] = gg_spectra(gmaps, window, config)

    ells, delta_ells = ell_axis(config)
    metadata = {
        'cube_name': config['cube_name'], 'gal_name': config['gal_name'],
        'N_sim': n_sim,
        'freq_min': config['freq_min'], 'freq_max': config['freq_max'], 'dnu': config['dnu'],
        'ell_min': config['ell_min'], 'ell_max': config['ell_max'],
        'N_lbin': config['N_lbin'], 'log_bin': config['log_bin'],
        'apod_pix': config['apod_pix'], 'add_noise': False,
        'sigma_z': sigma_z, 'gal_zbins': gal_zbins, 'fg_method': 'none',
        'comps_list': lines,
        'sky_area_deg2': sky_area_deg2(wcs, window),
    }
    comps = {
        'll_pairs': ll_pairs, 'gl_pairs': gl_pairs,
        'gg_auto_pairs': gg_auto_pairs, 'gg_cross_pairs': gg_cross_pairs,
        'gl_lines': [], 'gal_shot': gal_shot(counts, gal_zbins, wcs, window),
        'll_data': ll, 'gl_data': gl,
        'gg_auto_data': gg_auto, 'gg_cross_data': gg_cross,
        'ells': ells, 'delta_ells': delta_ells,
        'metadata': metadata,
    }
    os.makedirs(config['spectra_path'], exist_ok=True)
    out = paths.comps_ens(config)
    np.save(out, comps, allow_pickle=True)
    print(f'\nDone in {time.time() - start:.1f} s ({n_sim} tiles)  ->  {out}')
    return out
