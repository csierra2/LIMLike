import os

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

single_tile = '__single__'


def list_tiles(sides_path, cube_name):
    cube_dir = f'{sides_path}/{cube_name}'
    tiles = sorted(e for e in os.listdir(cube_dir)
                   if e.startswith('tile_') and os.path.isdir(os.path.join(cube_dir, e)))
    return tiles or [single_tile]


def select_tiles(config):
    tiles = list_tiles(config['sides_path'], config['cube_name'])
    if config['limit_tiles']:
        return [tiles[config['tile_idx']]]
    return tiles[:config['n_tiles']]


def cube_file(sides_path, cube_name, tile, ext):
    if tile == single_tile:
        return f'{sides_path}/{cube_name}/{cube_name}_{ext}'
    return f'{sides_path}/{cube_name}/{tile}/{cube_name}_{tile}_{ext}'


def read_freq_grid(config, tile, ext):
    hdr = fits.getheader(cube_file(config['sides_path'], config['cube_name'], tile, ext))
    freqs_all = np.arange(hdr['CRVAL3'] * 1e-9,
                          (hdr['CRVAL3'] + hdr['NAXIS3'] * hdr['CDELT3']) * 1e-9,
                          hdr['CDELT3'] * 1e-9)
    fmask = (freqs_all >= config['freq_min']) & (freqs_all <= config['freq_max'])
    return freqs_all[fmask][::config['dnu']], fmask, hdr


def load_cube_uk(config, tile, ext, freqs, fmask):
    with fits.open(cube_file(config['sides_path'], config['cube_name'], tile, ext)) as hdu:
        cube = hdu[0].data[fmask][::config['dnu']]
        wcs = WCS(hdu[0].header).sub(2)
    nu = freqs[:, np.newaxis, np.newaxis] * u.GHz
    return (cube * u.MJy / u.sr).to(u.uK, equivalencies=u.brightness_temperature(nu)).value, wcs


def load_gal_cat(gal_cats_base, gal_name, tile):
    base = f'{gal_cats_base}/{gal_name}/{gal_name}'
    if tile == single_tile:
        with np.load(f'{base}_gal_maps.npz', allow_pickle=True) as f:
            return {k: f[k] for k in f.files}
    return np.load(f'{base}_{tile}.npy', allow_pickle=True).item()


def load_gal_zbins(config, tile):
    cat = load_gal_cat(config['gal_cats_base'], config['gal_name'], tile)
    zbins = [tuple(p) for p in zip(cat['zbins'][:-1], cat['zbins'][1:])]
    keep = [zb[0] < config['z_max_gl'] for zb in zbins]
    sigma_z = cat['sigmaz']
    if np.ndim(sigma_z):
        sigma_z = [float(s) for s, k in zip(sigma_z, keep) if k]
    return [zb for zb, k in zip(zbins, keep) if k], sigma_z
