import numpy as np
from astropy import constants as const

T_cmb = 2.7255


def _occupation(freq_hz, T):
    if T <= 0:
        return 0.0
    return 1.0 / (np.exp(const.h.value * freq_hz / (const.k_B.value * T)) - 1.0)


def get_photon_noise_net(freq_ghz, dnu_ghz, t_int=1.0, T_bg=250.0, N_feeds=1,
                         eta=1.0, n_pol=1, T_opt=0.0):
    # rms in uK_RJ after t_int seconds, so the NET in uK rt-s at t_int=1
    freq = freq_ghz * 1e9
    dnu = dnu_ghz * 1e9
    # the detector sees eta*n(T_bg) plus (1-eta)*n(T_opt), and the response to the sky carries the 1/eta
    # artifacts built before 2026-09-11 had T_bg and n swapped here and carry ~3x too little noise
    n_det = eta * _occupation(freq, T_bg) + (1.0 - eta) * _occupation(freq, T_opt)
    net_k = (const.h.value * freq / const.k_B.value) / eta * np.sqrt(
        n_det * (n_det + 1.0) / (dnu * t_int * N_feeds * n_pol))
    return net_k * 1e6


def add_photon_noise(cube_uk, freqs_ghz, rng, dnu_ghz=1.0, t_int=1.0,
                     T_bg=250.0, N_feeds=1, eta=1.0, n_pol=1, T_opt=0.0):
    noisy = cube_uk.copy()
    for i, freq in enumerate(freqs_ghz):
        net = get_photon_noise_net(freq, dnu_ghz, t_int, T_bg, N_feeds,
                                   eta, n_pol, T_opt)
        noisy[i] += rng.normal(0, net, size=cube_uk.shape[1:])
    return noisy


def noise_params(config, hdr):
    # t_int is the time per pixel, with the tile counting as the whole survey
    beam_sigma = np.radians(config['beam_fwhm_arcmin'] / 60.0) / np.sqrt(8 * np.log(2))
    omega_beam = 2 * np.pi * beam_sigma**2
    pixel_sr = abs(hdr['CDELT1'] * hdr['CDELT2']) * (np.pi / 180)**2
    survey_sr = hdr['NAXIS1'] * hdr['NAXIS2'] * pixel_sr
    return dict(dnu_ghz=abs(hdr['CDELT3']) * 1e-9,
                t_int=60 * 60 * 24 * config['t_days'] * omega_beam / survey_sr,
                T_bg=config['T_bg'], N_feeds=config['N_feeds'],
                eta=config['eta'], n_pol=config['n_pol'], T_opt=config['T_opt'])


def cmb_rj_scaling(freqs_ghz, ref_ghz=150.0):
    def f(nu):
        x = const.h.value * np.asarray(nu, float) * 1e9 / (const.k_B.value * T_cmb)
        return x**2 * np.exp(x) / np.expm1(x)**2
    return f(freqs_ghz) / f(ref_ghz)


def cmb_map_file(config, tile):
    return (f"{config['cmb_maps_path']}/{config['cube_name']}_{tile}_"
            f"{config['cmb_ref_freq']:.0f}GHz_uK_RJ.npy")


def add_cmb_to_cube(cube_uk, freqs_ghz, config, tile):
    cmb = np.load(cmb_map_file(config, tile))
    scale = cmb_rj_scaling(freqs_ghz, config['cmb_ref_freq'])
    cube_uk += cmb[None, :, :] * scale[:, None, None]
    return cube_uk
