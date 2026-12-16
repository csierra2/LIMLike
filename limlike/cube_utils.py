import os
import time

import astropy.units as u
import numpy as np
import pandas as pd
from astropy import wcs
from astropy.io import fits
from tqdm import tqdm

from limlike import roots


def des_dndz(zbins, zmin, zmax, depth_factor):
    # galaxies per bin in the 1 deg^2 DES field times depth_factor
    df = pd.read_parquet(f'{roots.data}/DES.parquet')
    ra, dec, z = np.array(df['ra']), np.array(df['dec']), np.array(df['bpz_zmean_sof'])
    keep = (ra > 44.5) & (ra < 45.5) & (dec > -45.5) & (dec < -44.5) & (z > zmin) & (z < zmax)
    dndz, _ = np.histogram(z[keep], bins=zbins)
    return (dndz * depth_factor).astype(int)


def apply_z_error(cat, z_err=0.05):
    z0 = cat['redshift']
    cat['redshift'] = np.random.normal(z0, z_err * (1 + z0))
    return cat


def select_by_mstar(cat, zbins, ngals):
    for z_a, z_b, ngal in zip(zbins[:-1], zbins[1:], ngals):
        in_bin = (cat['redshift'] > z_a) & (cat['redshift'] < z_b)
        mstar = cat['Mstar'][in_bin]
        mcut = np.sort(mstar)[::-1][np.searchsorted(np.arange(len(mstar)), ngal) - 1]
        mask = np.zeros(len(cat), dtype=bool)
        mask[in_bin] = mstar > mcut
        yield mask


def pixel_grid(cat, pixel_size):
    ra = np.asarray(cat['ra']) * u.deg
    dec = np.asarray(cat['dec']) * u.deg
    res = pixel_size / 3600.
    half_ra = 0.5 * (ra.max() - ra.min()).value / res
    half_dec = 0.5 * (dec.max() - dec.min()).value / res
    w = wcs.WCS(naxis=2)
    w.wcs.crval = [0.5 * (ra.max() + ra.min()).value, 0.5 * (dec.max() + dec.min()).value]
    w.wcs.crpix = [half_ra, half_dec]
    w.wcs.cdelt = [res, res]
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.cunit = [u.deg, u.deg]
    x, y = w.wcs_world2pix(ra, dec, 0)
    w.wcs.crpix = [half_ra - np.min(x), half_dec - np.min(y)]
    x, y = w.wcs_world2pix(ra, dec, 0)
    shape = tuple(int(np.ceil(p.max())) // 2 * 2 + 1 for p in (y, x))
    return y, x, shape


def make_count_maps(name, zbins, dndz, sigmaz, pixel_size):
    out_dir = f'{roots.gal_cats}/{name}'
    os.makedirs(out_dir, exist_ok=True)
    print('Waiting 10 s before processing tiles, in case the bins look wrong...')
    time.sleep(10)
    start = time.time()
    for fn in sorted(os.listdir(roots.halo_cats)):
        tile = fn[-15:-5]               # pySIDES_from_MDPL2_tile_00_00.fits -> tile_00_00
        out = f'{out_dir}/{name}_{tile}.npy'
        if os.path.exists(out):
            print(f'already processed {tile}!')
            continue
        print(f'processing {tile}')
        hdu = fits.open(f'{roots.halo_cats}/{fn}')
        cat = hdu[1].data
        hdu.close()
        if sigmaz > 0:
            cat = apply_z_error(cat, z_err=sigmaz)
        y, x, shape = pixel_grid(cat, pixel_size)
        edges = [np.arange(-0.5, n + 0.5, 1) for n in shape]
        counts = np.zeros((len(zbins) - 1,) + shape)
        for k, mask in enumerate(tqdm(select_by_mstar(cat, zbins, dndz), total=len(zbins) - 1)):
            counts[k], _ = np.histogramdd((y[mask], x[mask]), bins=edges)
        np.save(out, {'gal_counts': counts, 'zbins': zbins, 'sigmaz': sigmaz}, allow_pickle=True)
    print(f'\nDone in {time.time() - start:.1f} s')
