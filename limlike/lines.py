import numpy as np

line_freqs = {
    'CO10': 115.2712,
    'CO21': 230.5380,
    'CO32': 345.7959,
    'CO43': 461.0408,
    'CO54': 576.2679,
    'CO65': 691.4731,
    'CO76': 806.6518,
    'CO87': 921.7997,
    'CI10': 492.16065,
    # CI21 is 0.33% from CO76 and blends with it, so keep it out of J_range until we have a blend template
    'CI21': 809.34197,
    'CII':  1900.5369,   # [CII] 2P3/2 -> 2P1/2 (158 um)
}


def line_key(item):
    # a J_range item is an integer J, meaning CO(J -> J-1), or a name in line_freqs
    if isinstance(item, (int, np.integer)):
        return f'CO{int(item)}{int(item)-1}'
    return str(item)


def line_rest_freq(item):
    return line_freqs[line_key(item)]


def pair_key(J1, J2):
    lo, hi = (J1, J2) if line_rest_freq(J1) <= line_rest_freq(J2) else (J2, J1)
    return f'{line_key(lo)}x{line_key(hi)}'


def line_in(name):
    for line in sorted(line_freqs, key=len, reverse=True):
        if line in name:
            return line
    return None
