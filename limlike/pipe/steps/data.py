import os
import time

import numpy as np
import tqdm

from limlike import mode_coupling

from .. import paths
from ..cleaning import gl_cleaning_masks, masked_poly_detrend_cube, poly_detrend_operator
from ..measure import (apod_window, as_map, build_ll_pairs, ell_axis, ell_edges,
                       gal_shot, galaxy_maps, gg_pairs, gg_spectra, gl_spectra,
                       ll_spectra, sky_area_deg2)
from ..noise import add_cmb_to_cube, add_photon_noise, get_photon_noise_net, noise_params
from ..tile_io import load_cube_uk, load_gal_cat, load_gal_zbins, read_freq_grid, select_tiles


def cube_spectra(cube, freqs, wcs, window, gmaps, gl_masks, ll_pairs, clean, config):
    # without cleaning, cube is demeaned in place
    poly = config['poly_order']
    all_channels = np.ones(len(freqs), dtype=bool)
    omap = as_map(masked_poly_detrend_cube(cube, freqs, all_channels, poly) if clean else cube,
                  wcs, window)
    ll = ll_spectra(omap, ll_pairs, freqs, window, config)
    gl = []
    for gmap, mask in zip(gmaps, gl_masks.values()):
        omap_gl = as_map(masked_poly_detrend_cube(cube, freqs, mask, poly), wcs, window) if clean else omap
        gl.append(gl_spectra(gmap, omap_gl, window, config))
    return ll, np.concatenate(gl, axis=1)


def transfer_spectra(config, tile, freqs, fmask, window, gmaps, gl_masks, ll_pairs):
    co, wcs = load_cube_uk(config, tile, config['lines_ext'], freqs, fmask)
    filt = cube_spectra(co, freqs, wcs, window, gmaps, gl_masks, ll_pairs, True, config)
    unfilt = cube_spectra(co, freqs, wcs, window, gmaps, gl_masks, ll_pairs, False, config)
    return unfilt[0], filt[0], unfilt[1], filt[1]


def ratio_and_std(filt, unfilt, n_tiles, sigma_floor):
    mu_num = np.mean(filt, axis=1)
    mu_den = np.mean(unfilt, axis=1)
    if np.any(np.isclose(mu_den, 0, atol=1e-30)):
        return np.zeros_like(mu_num), np.full_like(mu_num, np.inf)
    ratio = mu_num / mu_den
    if n_tiles < 2:
        return ratio, np.full_like(mu_num, sigma_floor)
    var_num = np.var(filt, axis=1, ddof=1) / n_tiles
    var_den = np.var(unfilt, axis=1, ddof=1) / n_tiles
    cov_nd = np.mean((filt - mu_num[:, None]) * (unfilt - mu_den[:, None]), axis=1) / n_tiles
    frac_var = var_num / mu_num**2 + var_den / mu_den**2 - 2 * cov_nd / (mu_num * mu_den)
    return ratio, np.sqrt(np.maximum(0, frac_var))


def run(config):
    start = time.time()
    tiles = select_tiles(config)
    comp, ext = ('Full', config['full_ext']) if config['cib'] else ('all_lines', config['lines_ext'])
    n_draws = config['n_noise_real'] if config['add_noise'] else 1
    n_tiles, n_sim = len(tiles), len(tiles) * n_draws

    freqs, fmask, hdr = read_freq_grid(config, tiles[0], ext)
    noise = noise_params(config, hdr)
    print(f"Noise: dnu={noise['dnu_ghz'] * 1e3:.2f} MHz, beam={config['beam_fwhm_arcmin']:.2f} "
          f"arcmin, t_pix={noise['t_int']:.2f} s | N_tiles={n_tiles}, draws/tile={n_draws}")
    pixel_sr = abs(hdr['CDELT1'] * hdr['CDELT2']) * (np.pi / 180)**2
    noise_power = {round(float(nu), 2): get_photon_noise_net(float(nu), **noise)**2 * pixel_sr
                   for nu in freqs}

    gal_zbins, sigma_z = load_gal_zbins(config, tiles[0])
    ll_pairs = build_ll_pairs(freqs, config)
    gl_pairs = [(zb, nu) for zb in gal_zbins for nu in freqs]
    gg_auto_pairs, gg_cross_pairs = gg_pairs(gal_zbins)
    gl_masks = gl_cleaning_masks(freqs, gal_zbins, config)

    n_ell, n_ll, n_gl = config['N_lbin'], len(ll_pairs), len(gl_pairs)
    ll, gl = np.zeros((n_ell, n_ll, n_sim)), np.zeros((n_ell, n_gl, n_sim))
    gg_auto = np.zeros((n_ell, len(gg_auto_pairs), n_sim))
    gg_cross = np.zeros((n_ell, len(gg_cross_pairs), n_sim))
    # the transfer spectra are per tile, not per draw
    ll_unfilt, ll_filt = np.zeros((n_ell, n_ll, n_tiles)), np.zeros((n_ell, n_ll, n_tiles))
    gl_unfilt, gl_filt = np.zeros((n_ell, n_gl, n_tiles)), np.zeros((n_ell, n_gl, n_tiles))
    counts, M_mc = [], None

    for t, tile in enumerate(tqdm.tqdm(tiles)):
        cube, wcs = load_cube_uk(config, tile, ext, freqs, fmask)
        # the CMB goes in before noise and cleaning; the lines-only cubes never get it, so T stays CMB-free
        if config['add_cmb'] and config['cib']:
            add_cmb_to_cube(cube, freqs, config, tile)
        window = apod_window(wcs, cube.shape[-2:], config['apod_pix'])
        gal_counts = load_gal_cat(config['gal_cats_base'], config['gal_name'], tile)['gal_counts']
        gmaps = galaxy_maps(gal_counts, len(gal_zbins), wcs, window)
        if config['apply_mode_coupling'] and M_mc is None:
            M_mc = mode_coupling.compute_M(window, ell_edges(config))
            print(f"Computed bandpower mode-coupling matrix (apod={config['apod_pix']}): "
                  f'cond={np.linalg.cond(M_mc):.3f}')

        for d in range(n_draws):
            s = t * n_draws + d
            rng = np.random.default_rng(config['noise_seed'] + s)
            noisy = add_photon_noise(cube, freqs, rng, **noise) if config['add_noise'] else cube
            ll[:, :, s], gl[:, :, s] = cube_spectra(noisy, freqs, wcs, window, gmaps, gl_masks,
                                                    ll_pairs, config['cib'], config)
            counts.append([np.sum(c) for c in gal_counts[:len(gal_zbins)]])
        # the galaxies carry no instrument noise, so GG is the same for every draw
        auto, cross = gg_spectra(gmaps, window, config)
        gg_auto[:, :, t * n_draws:(t + 1) * n_draws] = auto[:, :, None]
        gg_cross[:, :, t * n_draws:(t + 1) * n_draws] = cross[:, :, None]

        if config['apply_transfer']:
            (ll_unfilt[:, :, t], ll_filt[:, :, t],
             gl_unfilt[:, :, t], gl_filt[:, :, t]) = transfer_spectra(
                config, tile, freqs, fmask, window, gmaps, gl_masks, ll_pairs)

    ells, delta_ells = ell_axis(config)
    metadata = {
        'run_tag': config['run_tag'], 'cube_name': config['cube_name'],
        'gal_name': config['gal_name'],
        'N_sim': n_sim, 'N_tiles': n_tiles, 'n_noise_real': n_draws,
        'freq_min': config['freq_min'], 'freq_max': config['freq_max'], 'dnu': config['dnu'],
        'ell_min': config['ell_min'], 'ell_max': config['ell_max'],
        'N_lbin': config['N_lbin'], 'log_bin': config['log_bin'],
        'apod_pix': config['apod_pix'], 'add_noise': config['add_noise'],
        't_days': config['t_days'], 'Tsky': config['T_bg'], 'N_feeds': config['N_feeds'],
        'eta': config['eta'], 'n_pol': config['n_pol'], 'T_opt': config['T_opt'],
        'add_cmb': config['add_cmb'], 'beam_fwhm_arcmin': config['beam_fwhm_arcmin'],
        'sigma_z': sigma_z, 'gal_zbins': gal_zbins, 'z_max_gl': config['z_max_gl'],
        'fg_method': 'masked_poly', 'poly_order': config['poly_order'],
        'mbb_pad': config['mbb_pad'], 'J_lines': config['cleaning_lines'],
        'sky_area_deg2': sky_area_deg2(wcs, window),
        'apply_mode_coupling': M_mc is not None,
    }
    data = {
        'll_pairs': ll_pairs, 'gl_pairs': gl_pairs,
        'gg_auto_pairs': gg_auto_pairs, 'gg_cross_pairs': gg_cross_pairs,
        'gl_lines': [], 'noise_power': noise_power,
        'gal_shot': gal_shot(counts, gal_zbins, wcs, window),
        'll_data': {comp: ll}, 'gl_data': {comp: gl},
        'gg_auto_data': gg_auto, 'gg_cross_data': gg_cross,
        'ells': ells, 'delta_ells': delta_ells,
        'metadata': metadata,
    }
    if M_mc is not None:
        data['M_mc'] = M_mc
        data['M_mc_ell_edges'] = ell_edges(config)
    os.makedirs(config['spectra_path'], exist_ok=True)
    data_out = paths.data_vector(config)
    np.save(data_out, data, allow_pickle=True)
    print(f'\nSpectra saved -> {data_out}')

    if not config['apply_transfer']:
        print(f'Done in {time.time() - start:.1f} s (no transfer requested)')
        return data_out, None

    floor = config['transfer_sigma_floor']
    ll_floor, gl_floor = (floor['ll'], floor['gl']) if isinstance(floor, dict) else (floor, floor)
    if n_tiles < 2:
        print(f'N_tiles=1: transfer tile scatter undefined, fractional sigma floors '
              f'applied (ll={ll_floor}, gl={gl_floor}).')
    ll_transfer, ll_transfer_std, gl_transfer, gl_transfer_std = {}, {}, {}, {}
    for j, (nu1, nu2) in enumerate(ll_pairs):
        key = (round(float(nu1), 2), round(float(nu2), 2))
        ll_transfer[key], ll_transfer_std[key] = ratio_and_std(
            ll_filt[:, j], ll_unfilt[:, j], n_tiles, ll_floor)
    for j, (zb, nu) in enumerate(gl_pairs):
        key = (tuple(round(z, 6) for z in zb), round(float(nu), 2))
        gl_transfer[key], gl_transfer_std[key] = ratio_and_std(
            gl_filt[:, j], gl_unfilt[:, j], n_tiles, gl_floor)

    # a nan here would reach the likelihood covariance without a sound
    for name, d in (('ll_transfer', ll_transfer), ('gl_transfer', gl_transfer)):
        bad = [k for k, v in d.items() if not np.all(np.isfinite(v))]
        assert not bad, f'{name}: non-finite transfer ratio for {bad[:5]}...'
    for name, d in (('ll_transfer_std', ll_transfer_std), ('gl_transfer_std', gl_transfer_std)):
        nan = [k for k, v in d.items() if np.any(np.isnan(v))]
        assert not nan, f'{name}: NaN std for {nan[:5]}...'
        n_inf = sum(np.any(~np.isfinite(v)) for v in d.values())
        if n_inf:
            print(f'{name}: {n_inf} pairs with inf std (zero-denominator).')

    # the exact cleaning operators that made T (cleaned = M @ cube along frequency), keyed like T
    transfer = {
        'll_transfer': ll_transfer, 'gl_transfer': gl_transfer,
        'll_transfer_std': ll_transfer_std, 'gl_transfer_std': gl_transfer_std,
        'll_operator': poly_detrend_operator(freqs, np.ones(len(freqs), dtype=bool),
                                             config['poly_order']),
        'gl_operator': {tuple(round(z, 6) for z in zb): poly_detrend_operator(
                            freqs, mask, config['poly_order'])
                        for zb, mask in gl_masks.items()},
        'operator_freqs': np.array([round(float(nu), 2) for nu in freqs]),
        'ells': ells,
        'metadata': {
            'cube_name': config['cube_name'], 'co_ext': config['lines_ext'],
            'freq_min': config['freq_min'], 'freq_max': config['freq_max'],
            'dnu': config['dnu'], 'N_sim': n_tiles,
            'ell_min': config['ell_min'], 'ell_max': config['ell_max'],
            'N_lbin': config['N_lbin'], 'log_bin': config['log_bin'],
            'fg_method': 'masked_poly', 'll_fg': 'unmasked_poly',
            'gl_fg': 'masked_poly_per_bin',
            'poly_order': config['poly_order'], 'mbb_pad': config['mbb_pad'],
            'transfer_sigma_floor': {'ll': ll_floor, 'gl': gl_floor} if n_tiles < 2 else None,
        },
    }
    os.makedirs(config['templates_path'], exist_ok=True)
    transfer_out = paths.transfer(config)
    np.save(transfer_out, transfer, allow_pickle=True)
    print(f'Transfer saved -> {transfer_out}  '
          f'(LL {len(ll_transfer)}, GL {len(gl_transfer)}, tiles {n_tiles})')
    print(f'Done in {time.time() - start:.1f} s')
    return data_out, transfer_out
