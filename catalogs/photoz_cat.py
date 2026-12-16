"""
Run this to make the LSST-like photo-z galaxy count maps on every SIDES tile.

    python catalogs/photoz_cat.py
"""
import numpy as np

from limlike import cube_utils as cu

name = 'LSST_100deg2'
zmin = 0.2
zmax = 1.9          # the survey thins out past here, and CO masking gets hard above ~1.6
sigmaz = 0.03
pixel_size = 60     # arcsec
sky_area = 100      # deg^2 per tile, to scale up the 1 deg^2 DES field
survey_mult = 10    # LSST is ~10x denser than DES

zbins = [zmin]
while zbins[-1] < zmax:
    zbins.append(zbins[-1] + 3 * sigmaz * (1 + zbins[-1]))
zbins = np.array(zbins)
print(f'Z-bins ({len(zbins) - 1}): {np.round(zbins, 3)}')

dndz = cu.des_dndz(zbins, zmin, zmax, sky_area * survey_mult)
cu.make_count_maps(name, zbins, dndz, sigmaz, pixel_size)
