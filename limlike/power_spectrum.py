import numpy as np
from pixell import enmap


def _bin(power, imap, edges):
    digitized = np.digitize(imap.modlmap().ravel(), edges, right=True)
    n = len(edges) - 1
    return np.bincount(digitized, power.ravel())[1:n + 1] / np.bincount(digitized)[1:n + 1]


def cross_power(map1, map2, taper=1, lmin=0, lmax=15000, num_bins=20, log_bin=True):
    # the mode coupling stays in, so this is a pseudo-Cl
    kmap1 = enmap.fft(map1 * taper, normalize='phys')
    kmap2 = enmap.fft(map2 * taper, normalize='phys')
    power = np.real(kmap1 * np.conj(kmap2)) / np.mean(taper**2)
    if log_bin:
        edges = np.logspace(np.log10(lmin), np.log10(lmax), num_bins + 1)
    else:
        edges = np.linspace(lmin, lmax, num_bins + 1)
    return (edges[1:] + edges[:-1]) / 2., _bin(power, map1, edges)
