import itertools
import os
import time

import numpy as np
import tqdm

from limlike.lines import line_freqs

from .. import paths
from ..lines import cube_ext, valid_line_ratios
from ..measure import bandpower, ell_axis, line_maps
from ..tile_io import read_freq_grid, select_tiles


def crossline_channel_pairs(rest1, rest2, valid_ratios, freqs,
                            ratio_rtol=3e-3, dz_tol=0.05, zmax1=np.inf, zmax2=np.inf):
    grid = [round(float(nu), 2) for nu in freqs]
    pairs = []
    for nu1 in grid:
        z1 = rest1 / nu1 - 1
        if z1 < 0 or z1 > zmax1:
            continue
        for nu2 in grid:
            if nu2 <= nu1:
                continue
            if not any(np.isclose(nu2 / nu1, r, rtol=ratio_rtol) for r in valid_ratios):
                continue
            z2 = rest2 / nu2 - 1
            if 0 <= z2 <= zmax2 and abs(z1 - z2) <= dz_tol:
                pairs.append((nu1, nu2))
    return pairs


def line_pairs(config, freqs):
    lines, zmax = config['analysis_lines'], config['line_zmax']
    ratios = valid_line_ratios(lines)
    pairs = {}
    for La, Lb in itertools.combinations(lines, 2):
        L1, L2 = sorted((La, Lb), key=lambda L: line_freqs[L])
        cp = crossline_channel_pairs(line_freqs[L1], line_freqs[L2], ratios, freqs,
                                     config['ratio_rtol'], config['dz_tol'],
                                     zmax.get(L1, np.inf), zmax.get(L2, np.inf))
        if cp:
            pairs[f'{L1}x{L2}'] = cp
    if not pairs:
        raise RuntimeError('No cross-line channel pairs in band. Check freq_min/freq_max '
                           'against the line rest frequencies.')
    return pairs


def run(config):
    start = time.time()
    tiles = select_tiles(config)
    lines = config['analysis_lines']
    freqs, fmask, _ = read_freq_grid(
        config, tiles[0], cube_ext(lines[0], config['line_ext_overrides']))
    freq_idx = {round(float(nu), 2): i for i, nu in enumerate(freqs)}

    pairs = line_pairs(config, freqs)
    print(f'{len(pairs)} cross-line pairs, {sum(map(len, pairs.values()))} channel pairs '
          f"total (ratio_rtol={config['ratio_rtol']}, dz_tol={config['dz_tol']}):")
    for label, cp in pairs.items():
        print(f'  {label}: {len(cp)} channel pairs (nu1 {cp[0][0]:.0f}-{cp[-1][0]:.0f} GHz)')

    needed = sorted({L for label in pairs for L in label.split('x')})
    data = {label: np.zeros((config['N_lbin'], len(cp), len(tiles))) for label, cp in pairs.items()}
    for s, tile in enumerate(tqdm.tqdm(tiles)):
        maps, window = line_maps(config, tile, needed, freqs, fmask)
        for label, cp in pairs.items():
            L1, L2 = label.split('x')
            for j, (nu1, nu2) in enumerate(cp):
                data[label][:, j, s] = bandpower(maps[L1][freq_idx[nu1]], maps[L2][freq_idx[nu2]],
                                                 window, config)

    ells, delta_ells = ell_axis(config)
    metadata = {
        'cube_name': config['cube_name'],
        'N_sim': len(tiles), 'freq_min': config['freq_min'],
        'freq_max': config['freq_max'], 'dnu': config['dnu'],
        'ell_min': config['ell_min'], 'ell_max': config['ell_max'],
        'N_lbin': config['N_lbin'], 'log_bin': config['log_bin'],
        'apod_pix': config['apod_pix'], 'add_noise': False, 'fg_method': 'none',
        'ratio_rtol': config['ratio_rtol'], 'dz_tol': config['dz_tol'], 'comps_list': lines,
        'line_zmax': dict(config['line_zmax']),
    }
    crossline = {
        'll_cross_pairs': pairs,
        'll_cross_data': data,
        'll_cross_lines': list(pairs),
        'ells': ells, 'delta_ells': delta_ells,
        'metadata': metadata,
    }
    os.makedirs(config['spectra_path'], exist_ok=True)
    out = paths.crossline_ens(config)
    np.save(out, crossline, allow_pickle=True)
    print(f'\nDone in {time.time() - start:.1f} s ({len(tiles)} tiles)  ->  {out}')
    return out
