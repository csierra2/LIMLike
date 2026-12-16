# comps_tag artifacts are shared by cib and nocib, but not across changes to the binning, frequencies or window


def data_vector(cfg):
    return cfg.get('data_vector_file') or \
        f"{cfg['spectra_path']}/{cfg['run_tag']}_noisy_data.npy"


def transfer(cfg):
    return cfg.get('transfer_file') or \
        f"{cfg['templates_path']}/{cfg['run_tag']}_transfer.npy"


def comps_ens(cfg):
    return cfg.get('comps_ens_file') or \
        f"{cfg['spectra_path']}/{cfg['comps_tag']}_ideal_comps_ens_data.npy"


def crossline_ens(cfg):
    return cfg.get('crossline_ens_file') or \
        f"{cfg['spectra_path']}/{cfg['comps_tag']}_crossline_comps_ens_data.npy"


def crossshot(cfg):
    return cfg.get('crossshot_fid_file') or \
        f"{cfg['fiducials_path']}/{cfg['comps_tag']}_crossshot_fid.pkl"


def ideal_ll(cfg):
    return cfg.get('ideal_ll_file') or \
        f"{cfg['templates_path']}/{cfg['comps_tag']}_LL_ideal.h5"


def ideal_gal(cfg):
    return cfg.get('ideal_gal_file') or \
        f"{cfg['templates_path']}/{cfg['comps_tag']}_GL_GG_ideal.h5"


def ccl_ll(cfg):
    return f"{cfg['templates_path']}/{cfg['comps_tag']}_LL.h5"


def ccl_gal(cfg):
    return f"{cfg['templates_path']}/{cfg['comps_tag']}_GL_GG.h5"


def fiducials_binned(cfg):
    return cfg.get('fiducials_file') or \
        f"{cfg['fiducials_path']}/{cfg['comps_tag']}_fiducials_binned.pkl"


def fiducials_prefix(cfg):
    return f"{cfg['fiducials_path']}/{cfg['comps_tag']}_fiducials"


def dd_ll(cfg):
    return f"{cfg['templates_path']}/{cfg['run_tag']}_LL_datadriven.h5"


def dd_gal(cfg):
    return f"{cfg['templates_path']}/{cfg['run_tag']}_GL_GG_datadriven.h5"


stage_order = ['data', 'comps', 'crossline', 'crossshot', 'ideal', 'fiducials', 'templates']


def stage_io(cfg):
    cube_dir = f"{cfg['sides_path']}/{cfg['cube_name']}"
    T = [transfer(cfg)] if cfg['apply_transfer'] else []
    shot = [crossshot(cfg)] if cfg['crossshot'] else []
    io = {
        'data': {'inputs': [cube_dir], 'outputs': [data_vector(cfg)] + T},
        'comps': {'inputs': [cube_dir], 'outputs': [comps_ens(cfg)]},
        'crossline': {'inputs': [cube_dir], 'outputs': [crossline_ens(cfg)]},
        'crossshot': {'inputs': [cube_dir, crossline_ens(cfg)], 'outputs': [crossshot(cfg)]},
        # the ideal templates take their pairs and binning from D
        'ideal': {'inputs': [data_vector(cfg)] + T, 'outputs': [ideal_ll(cfg), ideal_gal(cfg)]},
        'fiducials': {'inputs': [comps_ens(cfg), ideal_ll(cfg), ideal_gal(cfg)] + shot,
                      'outputs': [fiducials_binned(cfg)]},
        'templates': {'inputs': [comps_ens(cfg), crossline_ens(cfg), fiducials_binned(cfg)] + T,
                      'outputs': [dd_ll(cfg), dd_gal(cfg)]},
    }
    if not cfg['crossshot']:
        del io['crossshot']
    return io
