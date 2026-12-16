from limlike.lines import line_freqs


def cube_ext(line, overrides):
    return overrides.get(line, f'{line}_nobeam_MJy_sr.fits')


def valid_line_ratios(lines):
    rest = sorted(line_freqs[L] for L in lines)
    return [rest[j] / rest[i] for i in range(len(rest)) for j in range(i + 1, len(rest))]


def check_no_blends(lines, blend_tol=5e-3):
    for i, La in enumerate(lines):
        for Lb in lines[i + 1:]:
            r = line_freqs[Lb] / line_freqs[La]
            r = max(r, 1.0 / r)
            if abs(r - 1.0) < blend_tol:
                raise ValueError(
                    f'Analysis lines {La} ({line_freqs[La]:.3f} GHz) and {Lb} '
                    f'({line_freqs[Lb]:.3f} GHz) are a same-channel blend (rest ratio '
                    f'{r:.4f}). Move one to cleaning_lines only.')


def in_band_z_range(line, freq_min, freq_max):
    nu0 = line_freqs[line]
    z_lo = nu0 / freq_max - 1.0
    z_hi = nu0 / freq_min - 1.0
    if z_hi < 0:
        return None
    return (max(z_lo, 0.0), z_hi)
