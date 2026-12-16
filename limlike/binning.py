from limlike.lines import line_rest_freq


def zbin_str(z):
    return f'{z:.3f}'.replace('.', 'p')


def default_zbins_edges(gg_auto_pairs, zmin, zmax, delta_z, independent_gal_bins,
                        J_range, freq_max):
    gal = set()
    if not independent_gal_bins:
        for z1, _ in gg_auto_pairs:
            gal.update(e for e in (min(z1), max(z1)) if zmin <= e <= zmax)

    # start at the lowest galaxy edge at or below zmin, so the first bin isn't a stub
    below = [e for e in gal if e <= zmin + 1e-6]
    edges = {min(below) if below else min(gal, default=zmin), zmax} | gal

    # step by delta_z from zmin, not from the last galaxy edge, and keep a last edge past zmax
    top = max(gal, default=zmin)
    z = zmin
    while z < zmax:
        z = round(z + delta_z, 6)
        if z > top:
            edges.add(z)

    # a band reaching above CO21's rest frequency needs a floor edge so every channel lands in a bin
    floor = min(max(0.0, line_rest_freq(J) / freq_max - 1.0) for J in J_range)
    if floor < min(edges) - 1e-6:
        edges.add(round(floor, 6))
    return sorted(edges)
