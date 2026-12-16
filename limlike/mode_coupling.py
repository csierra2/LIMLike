import numpy as np
from pixell import enmap


def _bin_masks(modlmap, ell_edges):
    masks = []
    for b in range(len(ell_edges) - 1):
        m = (modlmap > ell_edges[b]) & (modlmap <= ell_edges[b + 1])
        if not m.any():
            raise ValueError(f'No Fourier modes in ({ell_edges[b]:.1f}, '
                             f'{ell_edges[b + 1]:.1f}] on this grid.')
        masks.append(m)
    return masks


def compute_M(taper, ell_edges):
    # M includes the 1/<W^2> that cross_power divides by, so cross_power ~ M @ Cl_true
    masks = _bin_masks(taper.modlmap(), ell_edges)
    n_bins = len(masks)

    # |W~(k)|^2 and the window autocorrelation; pixell's ifft wants complex input
    W_k = enmap.fft(taper, normalize='phys')
    W2_k = enmap.ndmap((np.abs(W_k) ** 2).astype(np.complex128), taper.wcs)
    w2_x = enmap.ndmap(np.real(enmap.ifft(W2_k, normalize='phys')), taper.wcs)
    w2_scalar = float(np.mean(np.asarray(taper) ** 2))

    # the 'phys' FFT leaves an extra sqrt(A_tot) to divide by, A_tot the area of the whole grid
    A_tot = float(taper.area())

    M = np.zeros((n_bins, n_bins))
    for bp, mbp in enumerate(masks):
        ind_k = enmap.ndmap(mbp.astype(np.complex128), taper.wcs)
        ind_x = enmap.ndmap(np.real(enmap.ifft(ind_k, normalize='phys')), taper.wcs)
        conv_k = np.real(enmap.fft(enmap.ndmap(w2_x * ind_x, taper.wcs), normalize='phys'))
        for b, mb in enumerate(masks):
            M[b, bp] = conv_k[mb].mean() / (w2_scalar * np.sqrt(A_tot))
    return M
