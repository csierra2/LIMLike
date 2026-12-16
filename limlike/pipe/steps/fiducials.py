import logging
import os
import pickle
import time
from collections import defaultdict

import h5py
import numpy as np
from scipy.optimize import minimize

from limlike.likelihood import LIMLike
from limlike.lines import line_key, line_rest_freq

from .. import paths

# the LIMLike options our fits want different from the class defaults
like_defaults = {'min_lim_channels': 0}


def make_like(comps, sim_idx, templates, fiducial_amps, **options):
    like = LIMLike.__new__(LIMLike)
    like.log = logging.getLogger('LIMLike')
    like.data_file = comps
    like.sim_idx = sim_idx
    like.templates_ll = templates['ll']
    like.templates_gal = templates['gal']
    like.fiducial_amps = fiducial_amps
    for k, v in {**like_defaults, **options}.items():
        setattr(like, k, v)
    like.initialize()
    return like


def zstr(z):
    return f'{z:.3f}'.replace('.', 'p')


def zbinned(flat, prefix):
    pts = sorted((float(k.split('_zbin_')[-1].replace('p', '.')), v)
                 for k, v in flat.items() if k.startswith(f'{prefix}_zbin_'))
    if pts:
        return {'zbins': np.array([z for z, _ in pts]), 'MAPs': np.array([v for _, v in pts])}
    return None


def format_fiducials(flat, lines, zbins):
    out = {}
    entries = [('bias_gal', zbinned(flat, 'bias_gal'))]
    for J in lines:
        L = line_key(J)
        if 'z0' in flat and f'log_A0_{L}' in flat:
            x = np.maximum((1 + zbins) / (1 + flat['z0']), 1e-10)
            bI = 10 ** flat[f'log_A0_{L}'] * 2.0 / (x**(-flat[f'alpha_{L}']) + x**flat[f'beta_{L}'])
            entries.append((L, {'zbins': zbins, 'MAPs': np.log10(np.clip(bI, 1e-30, None))}))
        else:
            entries.append((L, zbinned(flat, f'log{L}')))
    entries.append(('shot_noise', {line_key(J): zbinned(flat, f'log_shot_{line_key(J)}')
                                   for J in lines}))
    entries.append(('gal_shot_noise', zbinned(flat, 'log_gal_shot')))
    entries.append(('r_GL', {line_key(J): zbinned(flat, f'r_GL_{line_key(J)}') for J in lines}))
    for k, v in entries:
        if isinstance(v, dict) and 'zbins' not in v:
            v = {L: d for L, d in v.items() if d is not None}
        if v:
            out[k] = v
    return out


def dummy_fiducials(lines, zmin=0, zmax=6):
    zbins = np.linspace(zmin, zmax, 20)
    out = {'bias_gal': {'zbins': zbins, 'MAPs': np.ones_like(zbins)}}
    for J in lines:
        out[line_key(J)] = {'zbins': zbins, 'MAPs': np.full_like(zbins, -2.0)}
    return out


def fit_galaxy_bias(comps, templates, gal_edges, zmax, sim_idx, sky_area, line_zmax):
    print(f'\n=== Calibrating Galaxies (GG) [sim {sim_idx}], gal_shot pinned to 1/n_gal ===')
    options = dict(J_range=[2], sim_type='CO21', data_modes=['gg'], zmin=0., zmax=zmax,
                   sky_area=sky_area, zbins_edges=list(gal_edges), line_zmax=line_zmax)
    fid = dummy_fiducials([2], zmin=0., zmax=zmax)
    like = make_like(comps, sim_idx, templates, fid, **options)
    shot, gs_z, gs_v = {}, [], []
    for z1, z2 in zip(like.gg_z1, like.gg_z2):
        if z1 != z2:
            continue
        Sg = like._gal_shot(z1)
        if Sg > 0:
            zc = float(np.mean(z1))
            shot[f'log_gal_shot_zbin_{like._zbin_str(zc)}'] = float(np.log10(Sg))
            gs_z.append(zc)
            gs_v.append(float(np.log10(Sg)))
    # fit again with the shot held there, or it's unconstrained at low z and pushes b_gal high and A_CO low
    order = np.argsort(gs_z)
    fid = {**fid, 'gal_shot_noise': {'zbins': np.array(gs_z)[order], 'MAPs': np.array(gs_v)[order]}}
    like = make_like(comps, sim_idx, templates, fid, **options)
    maps, _ = like.optimize({'bias_gal': (0.1, 5.0), 'logCO21': (-2, 2)})
    return {**{k: v for k, v in maps.items() if 'bias_gal' in k}, **shot}


def line_zbin_edges(zmin, zmax, delta_z, gal_edges, specz, z_floor):
    if specz:
        edges = {round(z, 6) for z in np.arange(zmin, zmax + delta_z, delta_z)} | {zmax}
    else:
        gal = {round(float(e), 6) for e in gal_edges if zmin - 1e-6 <= float(e) <= zmax + 1e-6}
        top = max(gal, default=zmin)
        edges = (gal or {zmin}) | {zmax}
        z = zmin
        while z < zmax:
            z = round(z + delta_z, 6)
            if z > top:
                edges.add(z)
    edges = np.array(sorted(edges))
    # LIMLike would raise on channels below the first edge, so add a floor edge at z_floor
    if z_floor < edges[0] - 1e-6:
        edges = np.concatenate([[round(max(z_floor, 0.0), 6)], edges])
        print(f'  added z-bin floor edge {edges[0]} (data extends below zmin coverage)')
    print(f'  z-bin edges ({len(edges)}): {np.array2string(edges, precision=3, separator=", ")}')
    return edges


def fit_line_amplitudes(comps, templates, fid, lines, zbins_edges, config, sim_idx, sky_area):
    print(f'\n=== Calibrating Lines (LL, binned) [sim {sim_idx}] ===')
    flat = {}
    for J in lines:
        L = line_key(J)
        print(f'  > Fitting {L}...')
        priors = {f'log{L}': (-2, 2)}
        if config['fiducials_fit_shot']:
            priors[f'log_shot_{L}'] = (-10.0, -5.0)
        like = make_like(comps, sim_idx, templates, fid, J_range=[J], sim_type=L,
                         data_modes=['ll'], zmin=config['fiducials_zmin'],
                         zmax=config['fiducials_zmax'], sky_area=sky_area,
                         delta_z=config['fiducials_delta_z'], zbins_edges=list(zbins_edges),
                         line_zmax=dict(config['line_zmax']))
        maps, _ = like.optimize(priors)
        flat.update({k: v for k, v in maps.items() if L in k})
    return flat


def load_gl_templates(path):
    out = {}
    with h5py.File(path, 'r') as f:
        for L, grp in f['gl_pairs'].items():
            out[L] = {}
            for name, ds in grp.items():
                zpart, nu = name.split('_nu_')
                out[L][(tuple(float(x) for x in zpart.replace('zgal_', '').split('_')),
                        float(nu))] = np.array(ds)
    return out


def fit_r_gl(comps, gal_templates, gal_flat, line_flat, lines, sim_idx):
    print('\n=== Calibrating GL clustering correction r_GL (line x z_gal) ===')
    templates = load_gl_templates(gal_templates)
    gl_pairs = [(tuple(round(x, 6) for x in zb), round(float(nu), 2)) for zb, nu in comps['gl_pairs']]
    bias = zbinned(gal_flat, 'bias_gal')
    gal_zbins = sorted({zg for zg, _ in gl_pairs}, key=np.mean)
    out = {}
    for J in lines:
        L = line_key(J)
        if L not in templates:
            print(f'  {L}: no GL template, skip')
            continue
        amp = zbinned(line_flat, f'log{L}')
        data = comps['gl_data'][L][:, :, sim_idx]
        for z_gal in gal_zbins:
            samples = []
            for j, (zg, nu) in enumerate(gl_pairs):
                z_lim = line_rest_freq(J) / nu - 1
                tmpl = templates[L].get((zg, nu))
                if zg != z_gal or not z_gal[0] - 1e-6 <= z_lim <= z_gal[-1] + 1e-6 or tmpl is None:
                    continue
                A = 10 ** float(np.interp(z_lim, amp['zbins'], amp['MAPs'])) if amp else 0.0
                if A <= 0:
                    continue
                model = float(np.interp(np.mean(zg), bias['zbins'], bias['MAPs'])) * A * tmpl
                ok = np.abs(model) > 1e-30
                if np.any(ok):
                    samples.append(data[ok, j] / model[ok])
            key = f'r_GL_{L}_zbin_{zstr(float(np.mean(z_gal)))}'
            if not samples:
                out[key] = 1.0
                continue
            arr = np.concatenate(samples)
            if len(arr) >= 10:
                lo, hi = np.percentile(arr, [10, 90])
                arr = arr[(arr >= lo) & (arr <= hi)]
            out[key] = float(np.mean(arr))
            print(f'  {L} z_gal=[{z_gal[0]:.2f},{z_gal[-1]:.2f}]  r_GL={out[key]:.3f}  '
                  f'(n={len(np.concatenate(samples))} ell x nu samples)')
    return out


def reduce_cross_shot_coherence(path, zero_pairs=(('CO32', 'CI10'),)):
    with open(path, 'rb') as f:
        records = pickle.load(f)['records']

    def label(a, b):
        return f'{a}x{b}' if line_rest_freq(a) <= line_rest_freq(b) else f'{b}x{a}'

    rhos = defaultdict(list)
    for r in records:
        if r.get('rho') is not None and np.isfinite(r['rho']):
            rhos[label(r['la'], r['lb'])].append(float(r['rho']))
    rsc = {k: float(np.median(v)) for k, v in rhos.items()}
    # the measured CO32xCI10 rho comes from a near-degenerate slot geometry, not from shared emitters
    for a, b in zero_pairs:
        if label(a, b) in rsc:
            rsc[label(a, b)] = 0.0
    return rsc


def has_converged(old, new, atol=0.01, rtol=0.02):
    common = set(old) & set(new)
    if not common:
        return False
    return all(abs(new[k] - old[k]) <= atol or abs(new[k] - old[k]) / max(abs(old[k]), 1e-10) <= rtol
               for k in common)


def fit_powerlaw(binned_flat, binned_struct, lines):
    print('\n=== Fitting Double Power Law (per-line alpha & beta) ===')
    names = [line_key(J) for J in lines if line_key(J) in binned_struct]
    n = len(names)
    zdata = {L: np.array(binned_struct[L]['zbins']) for L in names}
    ydata = {L: np.array(binned_struct[L]['MAPs']) for L in names}

    def shape(L, z0, alpha, beta):
        x = np.maximum((1 + zdata[L]) / (1 + z0), 1e-10)
        return np.log10(2.0 / (x**(-alpha) + x**beta))

    def log_A0(z0, alphas, betas):
        return {L: float(np.mean(ydata[L] - shape(L, z0, a, b)))
                for L, a, b in zip(names, alphas, betas)}

    def chi2(p):
        z0, alphas, betas = p[0], p[1:1 + n], p[1 + n:]
        A0 = log_A0(z0, alphas, betas)
        return sum(np.sum((ydata[L] - (A0[L] + shape(L, z0, a, b)))**2)
                   for L, a, b in zip(names, alphas, betas))

    bounds = [(0.5, 6.0)] + [(0.1, 10.)] * n + [(0.1, 15.)] * n
    starts = [[2.0] + [3.5] * n + [5.0] * n,
              [3.5] + [2.0] * n + [7.0] * n,
              [1.5] + [4.5] * n + [4.0] * n,
              [4.0] + [3.0] * n + [8.0] * n]
    best = min((minimize(chi2, p0, bounds=bounds, method='L-BFGS-B',
                         options={'maxiter': 2000, 'ftol': 1e-14, 'gtol': 1e-9})
                for p0 in starts), key=lambda res: res.fun)

    z0 = float(best.x[0])
    alphas = [float(a) for a in best.x[1:1 + n]]
    betas = [float(b) for b in best.x[1 + n:]]
    A0 = log_A0(z0, alphas, betas)
    print(f'  z0={z0:.3f}  (chi2={best.fun:.4f})')
    out = {k: v for k, v in binned_flat.items()
           if 'bias_gal' in k or 'log_shot_' in k or 'log_gal_shot_' in k}
    out['z0'] = z0
    for L, a, b in zip(names, alphas, betas):
        print(f'  {L}: log_A0={A0[L]:.3f}, alpha={a:.3f}, beta={b:.3f}')
        out[f'log_A0_{L}'] = A0[L]
        out[f'alpha_{L}'] = a
        out[f'beta_{L}'] = b
    return out


def average_flat(flats):
    mean = {k: float(np.mean([f[k] for f in flats])) for k in flats[0]}
    std = {k: float(np.std([f[k] for f in flats])) for k in flats[0]}
    return mean, std


def average_struct(structs):
    def avg(entries):
        maps = np.array([e['MAPs'] for e in entries])
        return {'zbins': entries[0]['zbins'], 'MAPs': np.mean(maps, axis=0),
                'MAPs_std': np.std(maps, axis=0)}

    out = {}
    for k, v in structs[0].items():
        if k in ('shot_noise', 'r_GL'):
            out[k] = {L: avg([s[k][L] for s in structs]) for L in v}
        else:
            out[k] = avg([s[k] for s in structs])
    return out


def print_scatter_summary(flats, std):
    n = len(flats)
    print(f'\nTile scatter over {n} sims (std in the units of each key; '
          f'error on the mean = std/sqrt({n}) = std/{np.sqrt(n):.2f}):')
    families = defaultdict(list)
    for k in std:
        families[k.split('_zbin_')[0]].append(std[k])
    for fam in sorted(families):
        s = np.array(families[fam])
        print(f'  {fam:28s} n_bins={len(s):3d}  std median={np.median(s):.3f}  max={s.max():.3f}')


def fit_sim(comps, templates, config, sim_idx, gal_edges, z_centers, zbins_edges, sky_area):
    lines = config['analysis_lines']
    gal_flat = fit_galaxy_bias(comps, templates, gal_edges, config['fiducials_zmax'],
                               sim_idx, sky_area, dict(config['line_zmax']))
    line_flat = {}
    for it in range(config['fiducials_max_iter']):
        print(f"\n  ITERATION {it + 1}/{config['fiducials_max_iter']}")
        fid = format_fiducials({**gal_flat, **line_flat}, lines, z_centers)
        for k, v in dummy_fiducials(lines).items():
            fid.setdefault(k, v)
        new = fit_line_amplitudes(comps, templates, fid, lines, zbins_edges, config,
                                  sim_idx, sky_area)
        converged = has_converged(line_flat, new)
        line_flat = new
        if converged:
            print(f'\n*** Converged after {it + 1} iterations ***')
            break
    # r_GL divides by the prediction b_fid A_fid, so it comes after both fits
    r_gl = fit_r_gl(comps, templates['gal'], gal_flat, line_flat, lines, sim_idx)
    binned = {**gal_flat, **line_flat, **r_gl}
    powerlaw = fit_powerlaw(binned, format_fiducials(binned, lines, z_centers), lines)
    powerlaw.update(r_gl)
    return binned, powerlaw


def run(config):
    comps_file = paths.comps_ens(config)
    comps = np.load(comps_file, allow_pickle=True).item()
    print(f'Comps input: {comps_file}')
    templates = {'ll': paths.ideal_ll(config), 'gal': paths.ideal_gal(config)}
    lines = config['analysis_lines']
    sky_area = comps['metadata']['sky_area_deg2']
    print(f'Sky area: {sky_area:.2f} deg2')

    gal_edges = np.unique(np.array(comps['gg_auto_pairs'])[:, 0].flatten())
    z_centers = (gal_edges[:-1] + gal_edges[1:]) / 2
    # the lowest z any analysis line reaches in band, 0 when the band reaches its rest frequency
    z_floor = min(max(0.0, line_rest_freq(J) / config['freq_max'] - 1.0) for J in lines)
    zbins_edges = line_zbin_edges(config['fiducials_zmin'], config['fiducials_zmax'],
                                  config['fiducials_delta_z'], gal_edges,
                                  config['fiducials_specz'], z_floor)

    n_avail = comps['ll_data'][line_key(lines[0])].shape[2]
    n_sims = min(config['fiducials_n_sims'], n_avail)
    print(f'\nFound {n_avail} sims in comps; fitting {n_sims}.')
    binned, powerlaw = [], []
    for sim_idx in range(n_sims):
        print(f'\n  SIMULATION {sim_idx + 1}/{n_sims}')
        t0 = time.time()
        b, p = fit_sim(comps, templates, config, sim_idx, gal_edges, z_centers,
                       zbins_edges, sky_area)
        binned.append(b)
        powerlaw.append(p)
        print(f'\n[sim {sim_idx}] fitted in {time.time() - t0:.1f} s')

    print(f'\nAveraging over {n_sims} simulations')
    prefix = paths.fiducials_prefix(config)
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    for kind, flats in (('binned', binned), ('powerlaw', powerlaw)):
        mean, std = average_flat(flats)
        if kind == 'binned' and n_sims > 1:
            print_scatter_summary(flats, std)
        # F has no r_ll_values on purpose: the measured templates already carry the cross-line decorrelation
        struct = average_struct([format_fiducials(f, lines, z_centers) for f in flats])
        # templates_dd strips rho*sqrt(S_aa S_bb) from the cross templates and the likelihood adds it back
        if kind == 'binned' and config['crossshot']:
            struct['r_shot_cross'] = reduce_cross_shot_coherence(paths.crossshot(config))
            print(f"Attached r_shot_cross ({len(struct['r_shot_cross'])} pairs) "
                  f'from {paths.crossshot(config)}')
        for suffix, obj in (('', struct), ('_flat', mean), ('_flat_std', std), ('_all', flats)):
            with open(f'{prefix}_{kind}{suffix}.pkl', 'wb') as f:
                pickle.dump(obj, f)
        print(f'Saved {kind} fiducials -> {prefix}_{kind}.pkl')
    return f'{prefix}_binned.pkl', f'{prefix}_powerlaw.pkl'
