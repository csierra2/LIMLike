"""
Run this to make the DESI-like spec-z galaxy count maps on every SIDES tile.

    python catalogs/specz_cat.py
"""
import numpy as np

from limlike import cube_utils as cu

name = 'DESI_100deg2'
freq_min, freq_max, delta_nu = 125, 175, 1    # GHz, the SLIM channels
# rigid-rotor CO(J -> J-1) at J * nu_CO10, a little off the limlike.lines values
nu_CO10 = 115.2712
J_lines = [2, 3, 4, 5, 6, 7]
z_min_gal = 0.2
z_max_gal = 1.6     # z_max_gl
sigmaz = 0.0
pixel_size = 60     # arcsec
sky_area = 100      # deg^2 per tile, to scale up the 1 deg^2 DES field
survey_mult = 0.1   # DESI is ~10x sparser than DES

freq_edges = np.arange(freq_min, freq_max + delta_nu / 2, delta_nu)
edges = {z_min_gal, z_max_gal}
for J in J_lines:
    for nu_lo, nu_hi in zip(freq_edges[:-1], freq_edges[1:]):
        z_lo, z_hi = nu_CO10 * J / nu_hi - 1, nu_CO10 * J / nu_lo - 1
        if z_lo < 0 or z_hi < z_min_gal or z_lo > z_max_gal:
            continue
        edges |= {round(max(z_lo, z_min_gal), 6), round(min(z_hi, z_max_gal), 6)}
zbins = np.array(sorted(edges))
zbins = zbins[(zbins >= z_min_gal) & (zbins <= z_max_gal)]

print(f'Number of galaxy z-bins: {len(zbins) - 1}')
print(f'Z-bin edges: {np.round(zbins, 4)}')
print(f'Bin widths : {np.round(np.diff(zbins), 5)}\n')
for J in J_lines:
    z_lo = max(nu_CO10 * J / freq_max - 1, z_min_gal)
    z_hi = min(nu_CO10 * J / freq_min - 1, z_max_gal)
    if z_hi >= z_lo:
        n = np.sum((zbins[:-1] >= z_lo - 1e-8) & (zbins[1:] <= z_hi + 1e-8))
        print(f'  CO({J}-{J - 1}): z = [{z_lo:.4f}, {z_hi:.4f}]  ->  {n} galaxy bins')

dndz = cu.des_dndz(zbins, z_min_gal, z_max_gal, sky_area * survey_mult)
print(f'\nTotal galaxies per tile (scaled): {dndz.sum()}')
cu.make_count_maps(name, zbins, dndz, sigmaz, pixel_size)
