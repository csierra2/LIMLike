import os
from contextlib import contextmanager
from itertools import combinations_with_replacement

import h5py
import numpy as np
import pyccl as ccl
from scipy.special import erf

from limlike.lines import line_key, line_rest_freq

from .. import paths
from ..measure import ell_edges

gzip = dict(compression='gzip', compression_opts=4)


def bandpower_cl(cosmo, tr1, tr2, binning):
    edges = ell_edges(binning)
    ell = np.arange(int(np.floor(binning['ell_min'])), int(np.ceil(binning['ell_max'])) + 1)
    cl = ccl.angular_cl(cosmo, tr1, tr2, ell)
    out = np.empty(binning['N_lbin'])
    for b in range(binning['N_lbin']):
        m = (ell > edges[b]) & (ell <= edges[b + 1])
        out[b] = np.average(cl[m], weights=ell[m])
    return out


def _tracer(cosmo, z_arr, dndz):
    return ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z_arr, dndz),
                                  bias=(z_arr, np.ones_like(z_arr)))


def lim_tracer(cosmo, zbin, z_arr):
    dndz = np.exp(-0.5 * ((z_arr - zbin.mean()) / (abs(np.diff(zbin)[0]) / 2))**2)
    return dndz, _tracer(cosmo, z_arr, dndz)


def gal_tracer(cosmo, zbin, sigma_z, z_arr):
    z_lo, z_hi = np.min(zbin), np.max(zbin)
    if sigma_z > 0:
        sig = sigma_z * (1 + np.mean(zbin))
        dndz = 0.5 * (erf((z_arr - z_lo) / (np.sqrt(2) * sig))
                      - erf((z_arr - z_hi) / (np.sqrt(2) * sig)))
    else:
        dndz = np.zeros_like(z_arr)
        if z_hi > z_lo:
            dndz[(z_arr >= z_lo) & (z_arr <= z_hi)] = 1.0 / (z_hi - z_lo)
    return dndz, _tracer(cosmo, z_arr, dndz)


def sigma_z_of(metadata):
    sigma_z = metadata['sigma_z']
    if not np.ndim(sigma_z):
        return lambda zb: sigma_z
    by_lo = {round(float(zb[0]), 5): float(s) for zb, s in zip(metadata['gal_zbins'], sigma_z)}
    return lambda zb: by_lo[round(float(np.min(zb)), 5)]


def _zmax(config, J):
    return float(config['line_zmax'].get(line_key(J), np.inf))


def _channel_zbin(nu0, nu, dnu):
    return nu0 / np.array((nu - dnu / 2, nu + dnu / 2)) - 1.0


def ll_entries(results, config, cosmo, z_arr):
    md = results['metadata']
    for J1, J2 in combinations_with_replacement(config['analysis_lines'], 2):
        if line_rest_freq(J1) > line_rest_freq(J2):
            J1, J2 = J2, J1
        nu0_1, nu0_2 = line_rest_freq(J1), line_rest_freq(J2)
        entries = []
        for nu1, nu2 in results['ll_pairs']:
            nu1, nu2 = float(nu1), float(nu2)
            if nu1 > nu0_1 or nu2 > nu0_2:
                continue
            if nu0_1 / nu1 - 1 > _zmax(config, J1) or nu0_2 / nu2 - 1 > _zmax(config, J2):
                continue
            zbin1, zbin2 = _channel_zbin(nu0_1, nu1, md['dnu']), _channel_zbin(nu0_2, nu2, md['dnu'])
            dndz1, tr1 = lim_tracer(cosmo, zbin1, z_arr)
            dndz2, tr2 = lim_tracer(cosmo, zbin2, z_arr)
            kernel = dict(nu1=nu1, nu2=nu2, z1_bin=zbin1, z2_bin=zbin2,
                          z1_center=np.mean(zbin1), z2_center=np.mean(zbin2),
                          dndz1=dndz1, dndz2=dndz2)
            entries.append(((np.round(nu1, 2), np.round(nu2, 2)),
                            bandpower_cl(cosmo, tr1, tr2, md), kernel))
        if entries:
            label = f'{line_key(J1)}x{line_key(J2)}'
            print(f'  Computed {label}: {len(entries)} pairs')
            yield label, entries


def gl_entries(results, config, cosmo, cosmo_gal, z_arr):
    md = results['metadata']
    sig_of = sigma_z_of(md)
    for J in config['analysis_lines']:
        nu0 = line_rest_freq(J)
        entries = []
        for z_gal, nu_lim in results['gl_pairs']:
            nu_lim = float(nu_lim)
            # above its rest frequency the line isn't there, and CCL's Limber integrator fails on that kernel
            z_lim = nu0 / nu_lim - 1
            if z_lim < 0 or z_lim > _zmax(config, J):
                continue
            zbin_lim = _channel_zbin(nu0, nu_lim, md['dnu'])
            dndz_gal, gal_tr = gal_tracer(cosmo_gal, z_gal, sig_of(z_gal), z_arr)
            dndz_lim, lim_tr = lim_tracer(cosmo, zbin_lim, z_arr)
            try:
                cl = bandpower_cl(cosmo_gal, gal_tr, lim_tr, md)
            except Exception as e:
                # barely overlapping kernels can still trip the integrator, and the template is ~0 there
                print(f'  WARNING GL {line_key(J)} z_gal={z_gal} nu={nu_lim:.2f}: '
                      f'CCL failed ({e}); writing zeros')
                cl = np.zeros(md['N_lbin'])
            kernel = dict(z_gal_bin=np.array(z_gal), z_gal_center=np.mean(z_gal),
                          nu_lim=nu_lim, z_lim_bin=zbin_lim, z_lim_center=np.mean(zbin_lim),
                          dndz_gal=dndz_gal, dndz_lim=dndz_lim)
            entries.append(((tuple(np.round(np.array(z_gal), 6)), np.round(nu_lim, 2)), cl, kernel))
        if entries:
            print(f'  Computed GL {line_key(J)}: {len(entries)} pairs')
            yield line_key(J), entries


def gg_entries(results, cosmo_gal, z_arr):
    md = results['metadata']
    sig_of = sigma_z_of(md)
    entries = []
    for z1, z2 in results['gg_auto_pairs'] + results['gg_cross_pairs']:
        is_auto = np.array_equal(z1, z2)
        dndz1, tr1 = gal_tracer(cosmo_gal, np.array(z1), sig_of(z1), z_arr)
        dndz2, tr2 = (dndz1, tr1) if is_auto else gal_tracer(cosmo_gal, np.array(z2), sig_of(z2), z_arr)
        k1, k2 = tuple(np.round(np.array(z1), 6)), tuple(np.round(np.array(z2), 6))
        name = f"z1_{'_'.join(f'{z:.6f}' for z in k1)}_z2_{'_'.join(f'{z:.6f}' for z in k2)}"
        kernel = dict(z1_bin=np.array(k1), z2_bin=np.array(k2),
                      z1_center=np.mean(k1), z2_center=np.mean(k2),
                      is_auto=is_auto, dndz1=dndz1, dndz2=dndz2)
        entries.append((name, bandpower_cl(cosmo_gal, tr1, tr2, md), kernel))
    print(f'  Computed GG: {len(entries)} pairs')
    return entries


def ll_transfer(tf, nu1, nu2):
    d = tf['ll_transfer']
    key = (round(float(nu1), 2), round(float(nu2), 2))
    return d[key] if key in d else d[key[::-1]]


def gl_transfer(tf, z_gal, nu):
    return tf['gl_transfer'][(tuple(round(z, 6) for z in z_gal), round(float(nu), 2))]


def _finish(cl, M_mc):
    return (cl if M_mc is None else M_mc @ cl).astype(np.float32)


def _write_kernel(grp, kernel):
    for k, v in kernel.items():
        if k.startswith('dndz'):
            grp.create_dataset(k, data=v.astype(np.float32), **gzip)
        else:
            grp.create_dataset(k, data=v)


def write_ll(f, label, entries, tf, M_mc):
    pairs = f.require_group('ll_pairs').create_group(label)
    kernels = f.require_group('ll_kernels').create_group(label)
    for key, cl, kernel in entries:
        name = f'{key[0]:.2f}_{key[1]:.2f}'
        if tf is not None:
            cl = cl * ll_transfer(tf, kernel['nu1'], kernel['nu2'])
        pairs.create_dataset(name, data=_finish(cl, M_mc), **gzip)
        _write_kernel(kernels.create_group(name), kernel)


def write_gl(f, label, entries, tf, M_mc):
    pairs = f.require_group('gl_pairs').create_group(label)
    kernels = f.require_group('gl_kernels').create_group(label)
    for (z_gal, nu), cl, kernel in entries:
        name = f"zgal_{'_'.join(f'{z:.6f}' for z in z_gal)}_nu_{nu:.2f}"
        if tf is not None:
            cl = cl * gl_transfer(tf, kernel['z_gal_bin'], kernel['nu_lim'])
        pairs.create_dataset(name, data=_finish(cl, M_mc), **gzip)
        _write_kernel(kernels.create_group(name), kernel)


def write_gg(f, entries, M_mc):
    pairs = f.require_group('gg_pairs')
    kernels = f.require_group('gg_kernels')
    for name, cl, kernel in entries:
        pairs.create_dataset(name, data=_finish(cl, M_mc), **gzip)
        _write_kernel(kernels.create_group(name), kernel)


@contextmanager
def template_files(config, ideal_path, ccl_path, tf, ells, z_arr):
    targets = [(ideal_path, None)] + ([(ccl_path, tf)] if tf is not None else [])
    files = [(h5py.File(p + '.partial', 'w'), t) for p, t in targets]
    try:
        for f, t in files:
            f.create_dataset('ells', data=ells)
            f.create_dataset('z_arr', data=z_arr)
            f.attrs['apply_transfer'] = t is not None
            f.attrs['transfer_file'] = paths.transfer(config) if t is not None else ''
        yield files
    finally:
        for f, _ in files:
            f.close()
    for p, _ in targets:
        os.replace(p + '.partial', p)
        print(f'Saved: {p}')


def run(config):
    results = np.load(paths.data_vector(config), allow_pickle=True).item()
    ells = results['ells']
    M_mc = results.get('M_mc') if config['apply_mode_coupling'] else None
    if M_mc is not None:
        print(f'Applying bandpower mode-coupling M_mc {M_mc.shape} to theory templates.')
    z_arr = np.linspace(0, config['kernel_zmax'], 10000)

    cosmo_params = config['cosmo_params']
    gal_mps = config['gal_matter_power_spectrum']
    cosmo = ccl.Cosmology(**cosmo_params)
    cosmo_gal = ccl.Cosmology(**{**cosmo_params, 'matter_power_spectrum': gal_mps})
    print(f"LIM power spectrum: {cosmo_params['matter_power_spectrum']}  |  "
          f'Galaxy power spectrum: {gal_mps}')

    tf = None
    if config['apply_transfer']:
        tf = np.load(paths.transfer(config), allow_pickle=True).item()
        # T on other bandpowers would multiply the templates by garbage without complaint
        if not np.allclose(tf['ells'], ells, rtol=1e-3):
            raise ValueError(f"Transfer ells {tf['ells']} do not match template ells {ells}")
        print(f"Loaded transfer functions: {len(tf['ll_transfer'])} LL, "
              f"{len(tf['gl_transfer'])} GL pairs")

    os.makedirs(config['templates_path'], exist_ok=True)
    out_ll = out_gal = None
    if config['do_lim']:
        print('Building LL templates...')
        out_ll = paths.ideal_ll(config)
        with template_files(config, out_ll, paths.ccl_ll(config), tf, ells, z_arr) as files:
            for label, entries in ll_entries(results, config, cosmo, z_arr):
                for f, t in files:
                    write_ll(f, label, entries, t, M_mc)
    if config['do_gal']:
        print('Building GL and GG templates...')
        out_gal = paths.ideal_gal(config)
        with template_files(config, out_gal, paths.ccl_gal(config), tf, ells, z_arr) as files:
            for label, entries in gl_entries(results, config, cosmo, cosmo_gal, z_arr):
                for f, t in files:
                    write_gl(f, label, entries, t, M_mc)
            gg = gg_entries(results, cosmo_gal, z_arr)
            for f, _ in files:
                write_gg(f, gg, M_mc)
    return out_ll, out_gal
