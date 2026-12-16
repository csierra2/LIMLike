import copy

from .. import roots
from .datasets import datasets
from .lines import check_no_blends, in_band_z_range

defaults = {
    'sides_path': roots.cubes,
    'gal_cats_base': roots.gal_cats,
    'spectra_path': roots.spectra,
    'templates_path': roots.templates,
    'fiducials_path': roots.fiducials,

    'ell_min': 100, 'ell_max': 1000, 'N_lbin': 5, 'log_bin': True,
    'apod_pix': 40,
    # measured pseudo-Cl already carry the mode coupling, so this only puts M_mc on the CCL theory templates
    'apply_mode_coupling': False,

    'mbb_pad': 4.0,
    'poly_order': 2,
    'min_hf_channels': 2,
    'hf_frac': 0.64,

    # restrict_ll_pairs keeps only the autos and the line-ratio crosses, within ratio_rtol
    'restrict_ll_pairs': False,
    'ratio_rtol': 3e-3,
    # crossline measures two lines in a channel pair when their redshifts agree within dz_tol
    'dz_tol': 0.05,

    # per-line cube suffixes that break the {line}_nobeam_MJy_sr.fits rule, and per-line analysis z_max
    'line_ext_overrides': {},
    'line_zmax': {},

    # eta: end-to-end optical efficiency, n_pol: detectors per feed, T_opt: temperature of the lossy elements
    'eta': 1.0, 'n_pol': 1, 'T_opt': 0.0,

    # lensed CMB added to the full cube before noise and cleaning, one map per tile at cmb_ref_freq in uK_RJ
    'add_cmb': False,
    'cmb_maps_path': roots.cmb_maps,
    'cmb_ref_freq': 150.0,

    # seeded noise draws per tile, which fill the N_sim axis of a single-realization dataset
    'n_noise_real': 1,
    'noise_seed': 1234,
    # fractional transfer sigma when there's one tile and so no scatter, a number or {'ll': ..., 'gl': ...}
    'transfer_sigma_floor': 0.02,

    'do_lim': True, 'do_gal': True,
    'apply_transfer': True,
    'cosmo_params': {
        'Omega_c': 0.265, 'Omega_b': 0.045, 'h': 0.67,
        'sigma8': 0.8, 'n_s': 0.96,
        'transfer_function': 'eisenstein_hu',
        'matter_power_spectrum': 'halofit',
    },
    'gal_matter_power_spectrum': 'halofit',

    # fiducials_n_sims is how many sims of E we fit and average
    'fiducials_max_iter': 2,
    'fiducials_fit_shot': True,
    'fiducials_specz': False,
    'fiducials_n_sims': 1,
    # run the crossshot stage, attach r_shot_cross to F and strip the cross-line shot from the cross templates
    'crossshot': False,

    # only tile_idx with limit_tiles, otherwise the first n_tiles (None = all)
    'limit_tiles': False,
    'tile_idx': 0,
    'n_tiles': None,
}


def build_config(dataset, variant='cib', **overrides):
    # variant 'cib' is the full cube, cleaned, with a transfer. 'nocib' is the lines-only cube with neither
    cfg = copy.deepcopy(defaults)
    cfg.update(copy.deepcopy(datasets[dataset]))
    cfg.update(dataset=dataset, variant=variant, cib={'cib': True, 'nocib': False}[variant])
    if not cfg['cib']:
        cfg['apply_transfer'] = False
    cfg.update(overrides)

    # comps_tag names the CIB-blind artifacts, so it has no variant suffix
    cfg.setdefault('run_tag', f'{dataset}_{variant}')
    cfg.setdefault('comps_tag', dataset)

    lines = cfg['analysis_lines']
    check_no_blends(lines)
    dead = [L for L in lines if in_band_z_range(L, cfg['freq_min'], cfg['freq_max']) is None]
    if dead:
        raise ValueError(f"Analysis lines never in band [{cfg['freq_min']}, "
                         f"{cfg['freq_max']}] GHz: {dead}")
    return cfg
