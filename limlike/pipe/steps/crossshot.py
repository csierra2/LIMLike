import os
import pickle
import time
from collections import defaultdict

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from limlike.lines import line_rest_freq

from .. import paths
from ..lines import cube_ext
from ..measure import bandpower, ell_axis, line_maps
from ..tile_io import read_freq_grid, select_tiles

# the shots are the plateau of the fine bins, averaged over shot_band
fine_bins = {'ell_min': 100, 'ell_max': 4000, 'N_lbin': 18, 'log_bin': True}
shot_band = (1500.0, 3500.0)


def tile_spectra(maps, window, slots, freq_idx, config):
    autos = {}

    def auto(L, nu):
        if (L, nu) not in autos:
            m = maps[L][freq_idx[nu]]
            autos[L, nu] = (bandpower(m, m, window, fine_bins), bandpower(m, m, window, config))
        return autos[L, nu]

    out = {}
    for slot in slots:
        _, la, lb, _, nu_a, nu_b = slot
        a, b = maps[la][freq_idx[nu_a]], maps[lb][freq_idx[nu_b]]
        ab = (bandpower(a, b, window, fine_bins), bandpower(a, b, window, config))
        out[slot] = (ab, auto(la, nu_a), auto(lb, nu_b))
    return out


def run(config):
    start = time.time()
    tiles = select_tiles(config)
    cross = np.load(paths.crossline_ens(config), allow_pickle=True).item()
    slots = [(label, *label.split('x'), s, float(nu_a), float(nu_b))
             for label, cp in cross['ll_cross_pairs'].items()
             for s, (nu_a, nu_b) in enumerate(cp)]
    lines = sorted({L for slot in slots for L in slot[1:3]})
    print(f"{len(slots)} slots across {len(cross['ll_cross_pairs'])} pairs; {len(tiles)} tiles.")

    freqs, fmask, _ = read_freq_grid(config, tiles[0], cube_ext(lines[0], config['line_ext_overrides']))
    freq_idx = {round(float(nu), 2): i for i, nu in enumerate(freqs)}
    per_tile = []
    for tile in tiles:
        maps, window = line_maps(config, tile, lines, freqs, fmask)
        per_tile.append(tile_spectra(maps, window, slots, freq_idx, config))
        print(f'  done {tile}')

    ells_fine, _ = ell_axis(fine_bins)
    ells_coarse, _ = ell_axis(config)
    band = (ells_fine >= shot_band[0]) & (ells_fine <= shot_band[1])
    p = config['cosmo_params']
    cosmo = FlatLambdaCDM(H0=100 * p['h'], Om0=p['Omega_c'] + p['Omega_b'])

    records = []
    n_bad_rho = n_bad_clust = 0
    max_rt = 0.0
    for slot in slots:
        label, la, lb, s, nu_a, nu_b = slot
        # (ab, aa, bb) x (fine, coarse), each the mean over tiles
        (ab_f, ab_c), (aa_f, aa_c), (bb_f, bb_c) = [
            [np.mean([t[slot][k][f] for t in per_tile], axis=0) for f in (0, 1)]
            for k in range(3)]
        S_aa, S_bb, S_ab = (float(np.mean(x[band])) for x in (aa_f, bb_f, ab_f))
        flat = (float(np.std(ab_f[band]) / abs(np.mean(ab_f[band])))
                if np.mean(ab_f[band]) != 0 else np.nan)
        cs = np.sqrt(max(S_aa * S_bb, 0.0))
        rho = S_ab / cs if cs > 0 else np.nan

        clust_aa, clust_bb, clust_ab = aa_c - S_aa, bb_c - S_bb, ab_c - S_ab
        max_rt = max(max_rt, float(np.max(np.abs((clust_ab + S_ab) - ab_c))))
        with np.errstate(invalid='ignore', divide='ignore'):
            r_clust = clust_ab / np.sqrt(np.where(clust_aa > 0, clust_aa, np.nan)
                                         * np.where(clust_bb > 0, clust_bb, np.nan))
        if not 0.0 <= rho <= 1.0:
            n_bad_rho += 1
        if np.any(clust_ab[:3] < 0) or np.nanmax(r_clust[:3]) > 1.05:
            n_bad_clust += 1

        za = line_rest_freq(la) / nu_a - 1
        zb = line_rest_freq(lb) / nu_b - 1
        dchi = abs(cosmo.comoving_distance(za).value - cosmo.comoving_distance(zb).value)
        records.append(dict(pair=label, la=la, lb=lb, slot=s, nu_a=nu_a, nu_b=nu_b,
                            z=0.5 * (za + zb), dchi=dchi, S_aa=S_aa, S_bb=S_bb, S_ab=S_ab,
                            rho=rho, shot_flat_frac=flat, r_clust=r_clust,
                            ells_coarse=ells_coarse))

    print(f'\nShot plateau over ell in [{shot_band[0]:.0f},{shot_band[1]:.0f}], {len(tiles)} tiles.\n')
    print(f"{'pair':12s} {'nslot':>5s} {'rho:min':>8s} {'rho:med':>8s} "
          f"{'rho:max':>8s} {'flatfrac':>9s} {'rho in[0,1]':>11s}")
    print('-' * 70)
    by_pair = defaultdict(list)
    for r in records:
        by_pair[r['pair']].append(r)
    for label, rs in by_pair.items():
        rh = np.array([r['rho'] for r in rs])
        ok = 'YES' if np.all((rh >= 0) & (rh <= 1)) else 'NO <--'
        print(f"{label:12s} {len(rs):5d} {np.nanmin(rh):8.3f} {np.nanmedian(rh):8.3f} "
              f"{np.nanmax(rh):8.3f} {np.nanmedian([r['shot_flat_frac'] for r in rs]):9.3f} {ok:>11s}")
    n = len(records)
    print(f'\nrho in [0,1]       : {n - n_bad_rho}/{n} slots ({n_bad_rho} outside)')
    print(f'round trip         : max|(clust+S)-C| = {max_rt:.2e} (should be ~machine eps of C)')
    print(f'physical clustering: {n - n_bad_clust}/{n} slots have clust_ab >= 0 and '
          f'r_clust <= 1 at low ell ({n_bad_clust} flagged)')

    out = paths.crossshot(config)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump(dict(records=records, ells_coarse=ells_coarse, ells_fine=ells_fine,
                         shot_band=shot_band, n_tiles=len(tiles)), f)
    print(f'\nSaved the cross-line shot measurement -> {out}  ({time.time() - start:.1f} s)')
    return out
