import pickle

import numpy as np
import yaml

from limlike.binning import default_zbins_edges, zbin_str
from limlike.fiducial import Fiducial
from limlike.lines import line_freqs, line_in, line_key, line_rest_freq

amp_prior = [-2.0, 2.0]
shot_prior = [-10.0, -5.0]


def gen_config(
    data_file,
    sim_idx,
    templates,                # {'ll', 'gal'} data-driven h5s, optionally 'll_ideal', 'gal_ideal' for the covariance
    fiducial_file,
    output_prefix=None,
    transfer_file=None,
    ll_cross_tf_range=None,   # [t_min, t_max]; drops LL cross slots whose T is unusable
    J_range=[2, 3, 4, 5, 6],
    sim_type='Full',
    data_modes=['ll', 'gl', 'gg'],
    use_sled=False,
    sled_J_ref=5,
    sled_auto_fraction_threshold=0.5,
    fix_gal_bias=True,
    independent_gal_bins=False,
    fix_shot_noise=False,
    fix_gal_shot=False,
    gal_shot_prior=[-10.0, -5.0],
    fit_shot_cross=False,
    fit_shot_cross_pairs=None,
    fix_r_clust=True,
    r_clust_val=1.0,
    r_clust_prior=[0.4, 1.0],
    zmin=0.3,
    zmax=6.5,
    delta_z=0.3,
    zbins_edges=None,         # explicit amplitude bin edges instead of binning.default_zbins_edges
    min_lim_channels=5,
    mask_auto_only_tail=True,
    line_zmax=None,           # per-line clamps, e.g. {'CII': 8.0}; must sit on a bin edge
    fix_params=[],            # names to fix at the fiducial, or {name: value}
    cov_reg=0.0,
    ell_min=0,
    ell_max=15e3,
    cov_cache_file=None,
    covmat=None,
    learn_proposal_Rminus1_max=30,
    # cobaya silently uses this gate instead of learn_proposal_Rminus1_max when the seed covmat
    # misses a sampled param, and ours always miss r_shot_cross. None mirrors the gate above
    learn_proposal_Rminus1_max_early=None,
    # accepted samples per chain between adaptations; None leaves cobaya's '40d' (40 x n_params)
    learn_every=None,
):
    survey = read_survey(data_file)
    freqs = survey['freqs']
    if zbins_edges is not None:
        edges = sorted(float(e) for e in zbins_edges)
    else:
        edges = default_zbins_edges(survey['gg_auto_pairs'], zmin, zmax, delta_z,
                                    independent_gal_bins, J_range, freqs[-1])
    zbins = [[lo, hi] for lo, hi in zip(edges[:-1], edges[1:])]
    print(f'  {len(zbins)} z-bins from z={edges[0]} to {edges[-1]}')

    with open(fiducial_file, 'rb') as f:
        fid = pickle.load(f)
    # put in the r_values = 1 the likelihood would use anyway, or the covariance fingerprint changes
    fid.setdefault('r_values', {line_key(J): 1.0 for J in J_range})
    fid_lookup = Fiducial(fid, survey['gal_shot'], {}, False)

    needs_gal = 'gl' in data_modes or 'gg' in data_modes
    gl_zmax = survey['gal_zmax'] if needs_gal else 0.0    # how far the GL spectra reach
    line_zmax = dict(line_zmax or {})
    if mask_auto_only_tail:
        line_zmax = mask_auto_only_tails(line_zmax, J_range, data_modes, gl_zmax, freqs, edges)
    for J, zm in sorted(line_zmax.items(), key=lambda kv: line_rest_freq(kv[0])):
        print(f'  {line_key(J)}: amplitude forced to 0 above z={zm:.2f}')

    priors, fixed = {}, {}
    if 'gl' in data_modes:
        for J in J_range:
            name = f'r_clust_{line_key(J)}'
            if fix_r_clust:
                fixed[name] = float(fid['r_values'].get(line_key(J), r_clust_val))
            else:
                priors[name] = r_clust_prior
    if use_sled:
        priors.update(sled_params(J_range, data_modes, gl_zmax, freqs, line_zmax,
                                  sled_auto_fraction_threshold, fix_shot_noise))
    else:
        priors.update(binned_params(J_range, zbins, freqs, line_zmax, min_lim_channels,
                                    fix_shot_noise))
        if fit_shot_cross and not fix_shot_noise:
            priors.update(shot_cross_params(fid['r_shot_cross'], fit_shot_cross_pairs))
    if needs_gal:
        gal_priors, gal_fixed = galaxy_params(survey['gg_auto_pairs'], survey['gal_zmax'], data_modes,
                                              fix_gal_bias, fix_gal_shot, gal_shot_prior, fid_lookup)
        priors.update(gal_priors)
        fixed.update(gal_fixed)

    for name, value in (fix_params.items() if isinstance(fix_params, dict)
                        else [(p, None) for p in fix_params]):
        priors.pop(name)
        fixed[name] = float(fid[name] if value is None else value)

    if cov_cache_file is None and output_prefix:
        # next to the chain, so restarts and the Fisher step share one build
        cov_cache_file = f'{output_prefix}.covcache.pkl'

    likelihood = {
        'data_file': data_file,
        'sim_idx': sim_idx,
        'templates_ll': templates['ll'],
        'templates_gal': templates['gal'],
        'templates_ll_ideal': templates.get('ll_ideal', ''),
        'templates_gal_ideal': templates.get('gal_ideal', ''),
        'fiducial_amps': _serialize_fiducials(fid),
        'transfer_file': transfer_file,
        'll_cross_tf_range': list(ll_cross_tf_range or []),
        'cov_cache_file': cov_cache_file or '',
        'J_range': J_range,
        'sim_type': sim_type,
        'sky_area': survey['sky_area'],
        'zmin': zmin,
        'zmax': zmax,
        'delta_z': delta_z,
        **({'zbins_edges': edges} if zbins_edges is not None else {}),
        'use_sled': use_sled,
        'sled_J_ref': sled_J_ref,
        'line_zmax': line_zmax,
        'fix_gal_bias': fix_gal_bias,
        'independent_gal_bins': independent_gal_bins,
        'noise_power': survey['noise_power'],
        'data_modes': data_modes,
        'min_lim_channels': min_lim_channels,
        'cov_reg': cov_reg,
        'ell_min': ell_min,
        'ell_max': ell_max,
        'input_params': list(priors) + list(fixed),
    }
    params = {name: param_block(name, lo, hi, fid, fid_lookup, survey['gal_shot'], use_sled)
              for name, (lo, hi) in priors.items()}
    params.update({name: float(v) for name, v in fixed.items()})
    sampler = {'mcmc': {
        'drag': False,
        'proposal_scale': 2.4,
        'Rminus1_stop': 0.01,
        'Rminus1_cl_stop': 0.2,
        'max_tries': 10000,
        'learn_proposal': True,
        'learn_proposal_Rminus1_max': learn_proposal_Rminus1_max,
        'learn_proposal_Rminus1_max_early': (learn_proposal_Rminus1_max
                                             if learn_proposal_Rminus1_max_early is None
                                             else learn_proposal_Rminus1_max_early),
        **({'learn_every': learn_every} if learn_every else {}),
        **({'covmat': covmat} if covmat else {}),
    }}
    config = {'likelihood': {'limlike.likelihood.LIMLike': likelihood}, 'params': params,
              'sampler': sampler, 'output': output_prefix}
    print(f'  {len(priors)} sampled params, {len(fixed)} fixed')
    return config, fid, fixed, priors


def read_survey(data_file):
    print(f'Loading data from: {data_file}')
    results = np.load(data_file, allow_pickle=True).item()
    meta = results['metadata']
    survey = dict(
        sky_area=float(meta['sky_area_deg2']),
        noise_power=results['noise_power'] if meta['add_noise'] else {},
        gal_shot=results.get('gal_shot', {}),
        freqs=sorted({round(float(nu), 2) for p in results['ll_pairs'] for nu in p}),
        gg_auto_pairs=results['gg_auto_pairs'],
        gal_zmax=meta['z_max_gl'],    # highest galaxy bin the bias params reach
    )
    print(f"  {survey['sky_area']:.2f} deg2, {survey['freqs'][0]:.1f}-{survey['freqs'][-1]:.1f} GHz, "
          f"noise {'on' if survey['noise_power'] else 'off'}, galaxies to z={survey['gal_zmax']}")
    return survey


def binned_params(J_range, zbins, freqs, line_zmax, min_lim_channels, fix_shot_noise):
    priors = {}
    for J in J_range:
        lk, nu_rest = line_key(J), line_rest_freq(J)
        zmin_J, zmax_J = nu_rest / freqs[-1] - 1, nu_rest / freqs[0] - 1
        for zb in zbins:
            zc = np.mean(zb)
            # strict at the bottom, so the bin that ends exactly where the line enters the band gets nothing
            if not (zmax_J > zb[0] - 1e-4 and zmin_J < zb[1] - 1e-6):
                continue
            if zc > line_zmax.get(J, np.inf):
                continue
            # no parameter for a bin with too few channels of this line, the likelihood holds it at the fiducial
            nu_lo = max(nu_rest / (1 + zb[1]), freqs[0])
            nu_hi = min(nu_rest / (1 + zb[0]), freqs[-1])
            if sum(nu_lo - 0.5 <= nu <= nu_hi + 0.5 for nu in freqs) < min_lim_channels:
                continue
            priors[f'log{lk}_zbin_{zbin_str(zc)}'] = amp_prior
            if not fix_shot_noise:
                priors[f'log_shot_{lk}_zbin_{zbin_str(zc)}'] = shot_prior
    return priors


def shot_cross_params(r_shot_cross, pairs=None):
    # rho in [0, 1] so the prior enforces Cauchy-Schwarz, and pairs with rho_fid <= 0 stay fixed
    chosen = r_shot_cross if pairs is None else {p: r_shot_cross[p] for p in pairs}
    return {f'r_shot_cross_{pair}': [0.0, 1.0] for pair, rho in r_shot_cross.items()
            if pair in chosen and float(rho) > 0.0}


def galaxy_params(gg_auto_pairs, gal_zmax, data_modes, fix_gal_bias, fix_gal_shot,
                  gal_shot_prior, fid):
    # the nodes are the galaxy bins, never the amplitude bins, which can drop the lowest galaxy bin and drag
    # logCO21_zbin_0p367 down
    priors, fixed = {}, {}
    centres = [zc for zc in (np.mean(zb) for zb in sorted({(min(z1), max(z1)) for z1, _ in gg_auto_pairs}))
               if zc <= gal_zmax]
    for zc in centres:
        name = f'bias_gal_zbin_{zbin_str(zc)}'
        if fix_gal_bias:
            fixed[name] = fid.bias(zc)
        else:
            priors[name] = [0.5, 5.0]
    if 'gg' in data_modes and not fix_gal_shot:
        for zc in centres:
            priors[f'log_gal_shot_zbin_{zbin_str(zc)}'] = gal_shot_prior
    return priors, fixed


def _cross_coverage(J, J_range, data_modes, gal_zmax, freq_min, freq_max):
    nu_J = line_rest_freq(J)
    lo, hi = max(0.0, nu_J / freq_max - 1), nu_J / freq_min - 1
    covered = []
    if 'gl' in data_modes and gal_zmax > lo:
        covered.append((lo, min(gal_zmax, hi)))
    for J2 in J_range:
        if J2 == J:
            continue
        nu_lo, nu_hi = sorted((nu_J, line_rest_freq(J2)))
        if nu_hi / nu_lo >= freq_max / freq_min:
            continue
        # the higher rest frequency leaves the top of the band first, the lower one the bottom
        a, b = max(nu_hi / freq_max - 1, lo), min(nu_lo / freq_min - 1, hi)
        if b > a:
            covered.append((a, b))
    merged = []
    for a, b in sorted(covered):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return lo, hi, merged


def auto_only_fraction(J, J_range, data_modes, gal_zmax, freq_min, freq_max):
    lo, hi, merged = _cross_coverage(J, J_range, data_modes, gal_zmax, freq_min, freq_max)
    if hi - lo <= 0:
        return 0.0
    if not merged:
        return 1.0
    return 1.0 - sum(b - a for a, b in merged) / (hi - lo)


def mask_auto_only_tails(line_zmax, J_range, data_modes, gal_zmax, freqs, edges):
    line_zmax = dict(line_zmax)
    for J in J_range:
        lo, hi, merged = _cross_coverage(J, J_range, data_modes, gal_zmax, freqs[0], freqs[-1])
        if hi - lo <= 0 or not merged or merged[-1][1] >= hi - 1e-6:
            continue
        snapped = max(e for e in edges if e <= merged[-1][1] + 1e-6)
        if snapped < edges[-1]:
            line_zmax[J] = min(snapped, line_zmax.get(J, np.inf))
    return line_zmax


def sled_params(J_range, data_modes, gal_zmax, freqs, line_zmax, threshold, fix_shot_noise):
    # A(J, z) = A0_J * 2 / (x^-alpha_J + x^beta_J) with x = (1+z)/(1+z0). z0 is shared, except a line whose
    # auto-only fraction exceeds threshold gets its own
    fracs = {J: auto_only_fraction(J, J_range, data_modes, gal_zmax, freqs[0], freqs[-1])
             for J in J_range}
    separate = [J for J in J_range if fracs[J] > threshold]
    print(f'  SLED shapes (auto_fraction_threshold={threshold}):')
    for J in J_range:
        zm = f'  zmax_mask={line_zmax[J]:.2f}' if J in line_zmax else ''
        print(f'    {line_key(J)}: auto_fraction={fracs[J]:.2f} -> '
              f'{"separate" if J in separate else "shared"} shape{zm}')
    priors = {}
    for J in J_range:
        lk = line_key(J)
        priors[f'log_A0_{lk}'] = amp_prior
        priors[f'alpha_{lk}'] = [0.0, 10.0]
        priors[f'beta_{lk}'] = [0.0, 15.0]
    if len(separate) < len(J_range):
        priors['z0'] = [0.5, 6.0]
    for J in separate:
        priors[f'z0_{line_key(J)}'] = [0.5, 6.0]
    if not fix_shot_noise:
        for J in J_range:
            priors[f'log_S0_{line_key(J)}'] = shot_prior
        priors['gamma_shot'] = [-3.0, 3.0]
    return priors


def param_block(name, lo, hi, fid, fid_lookup, gal_shot, use_sled):
    loc, scale, proposal = _ref(name, lo, hi, fid, fid_lookup, gal_shot, use_sled)
    return {'prior': {'min': float(lo), 'max': float(hi)},
            'ref': {'dist': 'norm', 'loc': float(loc), 'scale': float(scale)},
            'proposal': float(proposal),
            'latex': _latex(name)}


def _ref(name, lo, hi, fid, fid_lookup, gal_shot, use_sled):
    def suffix(prefix):
        return name.startswith(prefix) and name[len(prefix):] in line_freqs

    def zc():
        return float(name.split('_zbin_')[-1].replace('p', '.'))

    if use_sled and suffix('log_A0_'):
        return float(fid[name]), 0.5, 0.5 / 3
    if use_sled and (name == 'alpha' or suffix('alpha_')):
        return float(fid[name] if name in fid else fid['alpha']), 1.0, 0.3
    if use_sled and (name == 'z0' or suffix('z0_')):
        return float(fid.get(name, fid['z0'])), 0.5, 0.15
    if use_sled and (name == 'beta' or suffix('beta_')):
        return float(fid[name] if name in fid else fid['beta']), 2.0, 0.5
    if use_sled and name == 'gamma_shot':
        return float(fid['gamma_shot']), 1.0, 0.3
    if name.startswith('bias_gal_zbin_'):
        return fid_lookup.bias(zc()), 0.3, 0.1
    if name.startswith('log_shot_'):
        sn = fid.get('shot_noise', {}).get(name.split('_zbin_')[0][len('log_shot_'):])
        if sn is not None and len(sn.get('MAPs', [])) > 0:
            return float(np.interp(zc(), np.array(sn['zbins']), np.array(sn['MAPs']))), 0.5, 0.5 / 3
        return (lo + hi) / 2, 0.5, 0.5 / 3
    if name.startswith('r_shot_cross_'):
        # proposal matches the measured posterior width (0.14-0.21), the covmat seeds don't cover these
        return float(fid['r_shot_cross'][name[len('r_shot_cross_'):]]), 0.15, 0.15
    if name.startswith('log_gal_shot_zbin_'):
        # the truth is the data file's 1/n_gal, since fid['gal_shot_noise'] railed to the -10 floor at low z
        shot = next((v for k, v in gal_shot.items() if abs(np.mean(k) - zc()) < 1e-4), None)
        if shot is not None and shot > 0:
            return float(np.log10(shot)), 0.3, 0.1
        if 'gal_shot_noise' in fid:
            d = fid['gal_shot_noise']
            return float(np.interp(zc(), np.array(d['zbins']), np.array(d['MAPs']))), 0.3, 0.1
        return (lo + hi) / 2, 0.3, 0.1
    if not use_sled and name.startswith('log') and '_zbin_' in name:
        return fid_lookup.amp(name.split('_zbin_')[0][3:], zc()), 0.2, 0.2 / 3
    width = (hi - lo) / 6
    return (lo + hi) / 2, width, width / 3


def _serialize_fiducials(fid):
    out = {}
    for k, v in fid.items():
        if isinstance(v, dict):
            out[k] = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out


def _line_tag(line):
    if line.startswith('CO'):
        return line[2]
    if line == 'CI10':
        return r'[\rm CI]'
    return line


def _latex(name):
    line = line_in(name)
    tag = _line_tag(line) if line else None
    z = name.split('_zbin_')[-1].replace('p', '.')
    if line and name.startswith('log') and '_zbin_' in name and 'shot' not in name:
        return f'\\log A_{{{tag}}}(z{{=}}{name.split("_zbin_")[-1]})'
    if line and name.startswith('log_A0_'):
        return f'\\log A_{{0}}^{{{tag}}}'
    if line and name.startswith('log_S0_'):
        return f'\\log S_{{0}}^{{{tag}}}'
    for prefix, symbol in (('alpha', r'\alpha'), ('z0', r'z_0'), ('beta', r'\beta')):
        if name == prefix or (line and name.startswith(f'{prefix}_')):
            return symbol + (f'_{{{tag}}}' if line else '')
    if name == 'gamma_shot':
        return r'\gamma_{\rm shot}'
    if 'log_gal_shot' in name:
        return f'\\log P_{{gg,shot}}(z{{=}}{z})'
    if 'log_shot' in name and line:
        if '_zbin_' in name:
            return f'\\log P_{{shot}}^{{{tag}}}(z{{=}}{z})'
        return f'\\log P_{{shot}}^{{{tag}}}'
    if 'bias_gal' in name:
        return f'b_g(z{{=}}{z})'
    if line and name.startswith('r_clust_'):
        return f'r_{{{tag}}}^{{\\rm clust}}'
    return name


def save_config(config, filename):
    with open(filename, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    print(f'Saved: {filename}')
