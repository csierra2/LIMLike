import os

data = os.environ.get('LIMLIKE_DATA', 'data')


def root(name):
    return os.environ.get(f'LIMLIKE_{name.upper()}', os.path.join(data, name))


cubes = root('cubes')            # mock intensity cubes, one directory per cube_name
halo_cats = root('halo_cats')    # halo catalogs the galaxy catalogs are drawn from
gal_cats = root('gal_cats')      # galaxy count maps, one directory per gal_name
spectra = root('spectra')        # measured bandpowers (D, E)
templates = root('templates')    # transfer functions and templates (T, ideal, TPL)
fiducials = root('fiducials')    # fiducial amplitudes (F)
chains = root('chains')          # cobaya yamls, chains, covariance caches
cmb_maps = root('cmb_maps')      # optional per-tile CMB maps for add_cmb
