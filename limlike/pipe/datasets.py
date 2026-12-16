datasets = {
    # SLIM 100 deg2 x LSST, the dataset of the paper: 16 tiles, each a full-survey realization
    'SLIM_100deg2': {
        'cube_name': 'SLIM_100deg2',
        'gal_name': 'LSST_100deg2',

        'freq_min': 125, 'freq_max': 175, 'dnu': 1,

        # we mask every cleaning_line when we fit the continuum, so it's a superset of analysis_lines
        'analysis_lines': ['CO21', 'CO32', 'CO43', 'CO54',
                           'CO65', 'CO76', 'CO87', 'CI10'],
        'cleaning_lines': ['CO21', 'CO32', 'CO43', 'CO54',
                           'CO65', 'CO76', 'CO87', 'CI10'],

        'full_ext': 'full_Lagache_nobeam_MJy_sr.fits',        # lines + CIB
        'lines_ext': 'all_lines_Lagache_nobeam_MJy_sr.fits',  # all lines, no CIB

        'z_max_gl': 1.6,

        'fiducials_zmin': 0.3, 'fiducials_zmax': 6.5, 'fiducials_delta_z': 0.3,
        'kernel_zmax': 7.0,            # top of the CCL tracer z grid

        # SPT-SLIM pixels are dual-pol, so 200 feeds carry 400 detectors; T_opt=0 assumes the lost 80% ends up cold
        'add_noise': True,
        't_days': 30 * 12, 'T_bg': 15, 'N_feeds': 200, 'beam_fwhm_arcmin': 1.0,
        'eta': 0.2, 'n_pol': 2, 'T_opt': 0.0,

        'crossshot': True,
    },

    # mmLIM-Wideband (117 deg2) x LSST: one realization, no tiles, 125 to 310 GHz, run in forecast mode
    # templates and data share the one density field, so recovery tests are circular; only the sigmas are honest
    # CI21 blends with CO76 in the same channel (ratio 1.0033), so it's a cleaning line with no analysis params
    'mmLIM-Wideband': {
        'cube_name': 'mmLIM-Wideband',
        'gal_name': 'LSST_117deg2',

        'freq_min': 125, 'freq_max': 310, 'dnu': 1,

        'analysis_lines': ['CO21', 'CO32', 'CO43', 'CO54',
                           'CO65', 'CO76', 'CO87', 'CI10', 'CII'],
        'cleaning_lines': ['CO21', 'CO32', 'CO43', 'CO54',
                           'CO65', 'CO76', 'CO87', 'CI10', 'CI21', 'CII'],
        'line_ext_overrides': {'CII': 'CII_Lagache_nobeam_MJy_sr.fits'},
        'line_zmax': {'CII': 8.0},

        'full_ext': 'full_Lagache_nobeam_MJy_sr.fits',
        'lines_ext': 'all_lines_Lagache_nobeam_MJy_sr.fits',

        'z_max_gl': 1.6,

        'fiducials_zmin': 0.3, 'fiducials_zmax': 8.0, 'fiducials_delta_z': 0.3,
        'kernel_zmax': 8.5,            # has to cover the CII fiducial fits to z = 8

        # TODO mmLIM-Wideband: SLIM placeholders, confirm the real instrument noise before any science claim
        'add_noise': True,
        't_days': 30 * 12,
        'T_bg': 15,
        'N_feeds': 200,
        'beam_fwhm_arcmin': 1.0,
        'eta': 0.2, 'n_pol': 2, 'T_opt': 0.0,

        # 186 channels give 17 391 LL pairs, so we keep only the autos and line-ratio crosses the likelihood uses
        'restrict_ll_pairs': True,
        # one realization has no tile scatter, so these floors come from the SLIM 16-tile measurement
        # the GL scatter really is ~50%, and flattening it to the LL value makes GL over-informative
        # TODO mmLIM-Wideband: replace with an empirical estimate from the sub-tiling cross-check
        'transfer_sigma_floor': {'ll': 0.03, 'gl': 0.5},
        # these draws carry the scatter from noise and the cleaning fit, not signal sample variance
        'n_noise_real': 16,
    },
}
