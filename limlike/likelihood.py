import numpy as np
from scipy.linalg import solve_triangular
from cobaya.likelihood import Likelihood

from limlike import covariance, fisher, templates
from limlike.binning import default_zbins_edges, zbin_str
from limlike.fiducial import Fiducial
from limlike.lines import line_in, line_key, line_rest_freq, pair_key


class LIMLike(Likelihood):
    # a resumed chain may change cov_cache_file, it only says where the covariance is cached
    _at_resume_prefer_new = Likelihood._at_resume_prefer_new + ['cov_cache_file']

    data_file: str                # *_noisy_data.npy from the spectra stage, or that dict loaded
    sim_idx: int                  # which realization in the data file is the data
    templates_ll: str             # data-driven templates (h5), the model
    templates_gal: str
    fiducial_amps: dict
    templates_ll_ideal: str = ''  # ideal templates for the covariance; empty uses the model ones
    templates_gal_ideal: str = ''
    # the LL transfer and cleaning operator from the transfer stage, empty for data with no continuum to clean
    transfer_file: str = ''
    # drop the LL cross slots whose T leaves (t_min, t_max] in any kept ell bin, empty keeps them all.
    # T is a ratio of two near-zero numbers on faint pairs, which rails r_shot_cross_CO76xCO87 to zero
    ll_cross_tf_range: list = []

    J_range: list = [2, 3, 4, 5]  # integer J for CO(J -> J-1), else a name in lines.line_freqs
    sim_type: str = 'CO_all'      # which cube's spectra in the data file
    data_modes: list = ['ll', 'gg', 'gl']   # 'll' or just 'll_auto' / 'll_cross', 'gl', 'gg'
    ell_min: float = 0
    ell_max: float = 15e3
    sky_area: float = 4           # deg^2
    noise_power: dict = {}        # white noise per channel; empty means no noise

    # amplitude bins are zbins_edges if given, else binning.default_zbins_edges
    zmin: float = 0.2
    zmax: float = 4.5
    delta_z: float = 0.3
    zbins_edges: list = []
    independent_gal_bins: bool = False   # True for spec-z: amplitude bins ignore the galaxy bins
    line_zmax: dict = {}          # {J: z}, line J's amplitude is zero above z
    # recorded for the yaml only, gen_config is what gives no parameter to bins with fewer channels
    min_lim_channels: int = 5
    fix_gal_bias: bool = False    # used by optimize only
    use_sled: bool = False        # amplitudes from a double power law per line instead of bins
    sled_J_ref: int = 5           # recorded for the yaml only, nothing reads it yet
    cov_reg: float = 0.0          # 'truncate' drops the near-singular modes per ell bin, else off
    cov_cache_file: str = ''      # where to cache the covariance; empty doesn't cache
    input_params: list = []

    def initialize(self):
        results = (self.data_file if isinstance(self.data_file, dict)
                   else np.load(self.data_file, allow_pickle=True).item())
        ells = results['ells']
        self.ell_mask = (ells > self.ell_min) & (ells < self.ell_max)
        self.ells = ells[self.ell_mask]
        self.n_ell = len(self.ells)
        self.delta_ells = results['delta_ells'][self.ell_mask]
        self.fsky = self.sky_area / (4 * np.pi * (180/np.pi)**2)
        self.zbins = self._make_zbins(results)

        self.line_zmax = self.line_zmax or {}    # yamls cobaya wrote store an empty dict as null
        self.fid = Fiducial(self.fiducial_amps, results.get('gal_shot', {}),
                            self.line_zmax, self.use_sled)

        self.T_ll = {}
        self._ll_noise_clean = {}
        if self.transfer_file:
            self.T_ll, M, freqs = templates.load_transfer(self.transfer_file, self.ell_mask)
            if self.noise_power:
                self._ll_noise_clean = templates.cleaned_noise(M, freqs, self.noise_power)
                att = [self._ll_noise_clean[(f, f)] / self.noise_power[f] for f in freqs]
                self.log.info(f'Cleaned noise M N M^T: auto attenuation {min(att):.3f}-{max(att):.3f}')

        self._load_templates()
        self._build_data(results)
        self._build_covariance()
        self._precompute_templates()
        self.log.info(f'Initialized: n_ell={self.n_ell}, n_spec={self.n_spec}, '
                      f'r_ll_values for {len(self.fiducial_amps.get("r_ll_values") or {})} line pairs '
                      f'(1 for the rest)')

    def _make_zbins(self, results):
        if self.zbins_edges:
            edges = list(self.zbins_edges)
        else:
            freq_max = max(round(float(nu), 2) for p in results['ll_pairs'] for nu in p)
            edges = default_zbins_edges(results['gg_auto_pairs'], self.zmin, self.zmax, self.delta_z,
                                        self.independent_gal_bins, self.J_range, freq_max)
        self.log.info(f'{len(edges) - 1} z-bins from z={edges[0]:.2f} to {edges[-1]:.2f}')
        return [[lo, hi] for lo, hi in zip(edges[:-1], edges[1:])]

    def _load_templates(self):
        self.ll_templates = templates.load_ll(self.templates_ll, self.ell_mask)
        self.gl_templates, self.gg_templates = templates.load_gal(self.templates_gal, self.ell_mask)
        self.ll_templates_cov = (templates.load_ll(self.templates_ll_ideal, self.ell_mask)
                                 if self.templates_ll_ideal else self.ll_templates)
        self.gl_templates_cov, self.gg_templates_cov = (
            templates.load_gal(self.templates_gal_ideal, self.ell_mask)
            if self.templates_gal_ideal else (self.gl_templates, self.gg_templates))

    def _build_data(self, results):
        self.specs, data = [], []
        rest = [line_rest_freq(J) for J in self.J_range]
        ratios = [rest[j] / rest[i] for i in range(len(rest)) for j in range(i + 1, len(rest))]
        want_auto = 'll' in self.data_modes or 'll_auto' in self.data_modes
        want_cross = 'll' in self.data_modes or 'll_cross' in self.data_modes

        if want_auto or want_cross:
            ll_data = results['ll_data'][self.sim_type][self.ell_mask][:, :, self.sim_idx]
            n_cut = 0
            for i, p in enumerate(results['ll_pairs']):
                nu1, nu2 = round(float(p[0]), 2), round(float(p[1]), 2)
                if not any((nu1, nu2) in self.ll_templates.get((line_key(J1), line_key(J2)), {})
                           for J1 in self.J_range for J2 in self.J_range):
                    continue
                if np.isclose(nu1, nu2, atol=0.1):
                    if want_auto:
                        self.specs.append(('ll_auto', (nu1, nu2)))
                        data.append(ll_data[:, i])
                elif want_cross:
                    # keep a cross slot only where two lines sit at one z
                    ratio = max(nu1, nu2) / min(nu1, nu2)
                    if not any(np.isclose(ratio, r, rtol=3e-3) for r in ratios):
                        continue
                    if self.ll_cross_tf_range and self._tf_unusable(nu1, nu2):
                        n_cut += 1
                        continue
                    self.specs.append(('ll_cross', (nu1, nu2)))
                    data.append(ll_data[:, i])
            if self.ll_cross_tf_range:
                n_kept = sum(t == 'll_cross' for t, _ in self.specs)
                self.log.info(f'LL cross: dropped {n_cut}/{n_cut + n_kept} slots with T outside '
                              f'({self.ll_cross_tf_range[0]}, {self.ll_cross_tf_range[1]}]')

        if 'gl' in self.data_modes:
            gl_data = results['gl_data'][self.sim_type][self.ell_mask][:, :, self.sim_idx]
            for i, p in enumerate(results['gl_pairs']):
                z_gal, nu = tuple(round(x, 6) for x in p[0]), round(float(p[1]), 2)
                if any(min(z_gal) <= line_rest_freq(J) / nu - 1 <= max(z_gal) for J in self.J_range):
                    self.specs.append(('gl', (z_gal, nu)))
                    data.append(gl_data[:, i])

        if 'gg' in self.data_modes:
            gg_data = np.concatenate([results['gg_auto_data'][self.ell_mask][:, :, self.sim_idx],
                                      results['gg_cross_data'][self.ell_mask][:, :, self.sim_idx]], axis=1)
            for i, (z1, z2) in enumerate(results['gg_auto_pairs'] + results['gg_cross_pairs']):
                z1, z2 = tuple(round(x, 6) for x in z1), tuple(round(x, 6) for x in z2)
                overlap = min(max(z1), max(z2)) > max(min(z1), min(z2))
                if overlap and (z1, z2) in self.gg_templates:
                    self.specs.append(('gg', (z1, z2)))
                    data.append(gg_data[:, i])

        self.data = np.column_stack(data)
        self.n_spec = len(self.specs)
        counts = {}
        for t, _ in self.specs:
            counts[t] = counts.get(t, 0) + 1
        self.log.info(f'Spectra: {counts}, total={self.n_spec}')

    def _tf_unusable(self, nu1, nu2):
        t_min, t_max = self.ll_cross_tf_range
        key = (round(float(nu1), 2), round(float(nu2), 2))
        T = self.T_ll.get(key, self.T_ll.get(key[::-1]))
        return T is None or bool(np.any(T <= t_min) or np.any(T > t_max))

    def _build_covariance(self):
        fp = covariance.fingerprint(self)
        cache = covariance.load_cache(self.cov_cache_file, fp) if self.cov_cache_file else None
        if cache is None:
            if self.cov_cache_file:
                self.log.info(f'No covariance for these inputs in {self.cov_cache_file}, building it')
            cov = covariance.knox(self)
            cache = dict(fingerprint=fp, cov_base=cov, truncated=self.cov_reg == 'truncate',
                         U_keep=None, evs_keep=None)
            if cache['truncated']:
                cache['U_keep'], cache['evs_keep'] = covariance.truncate(self, cov)
            if self.cov_cache_file:
                covariance.save_cache(self.cov_cache_file, cache)
        else:
            self.log.info(f'Loaded the covariance from {self.cov_cache_file}')
        self.cov_base = cache['cov_base']
        self._truncated = cache['truncated']
        self._U_keep, self._evs_keep = cache['U_keep'], cache['evs_keep']
        self._factor_covariance()

    def _factor_covariance(self):
        if self._truncated:
            self._inv_sqrt_evs = [1 / np.sqrt(e) for e in self._evs_keep]
            self._log_det = sum(np.sum(np.log(e)) for e in self._evs_keep)
        else:
            self._chol = [np.linalg.cholesky(c) for c in self.cov_base]
            self._log_det = sum(2 * np.sum(np.log(np.diag(L))) for L in self._chol)

    def _whiten(self, x):
        # multiply by 1/sqrt(evs), not divide, so the Fisher matrix stays bit for bit what the goldens have
        if self._truncated:
            return [(x[..., i, :] @ U) * w
                    for i, (U, w) in enumerate(zip(self._U_keep, self._inv_sqrt_evs))]
        return [solve_triangular(L, x[..., i, :].T, lower=True, check_finite=False).T
                for i, L in enumerate(self._chol)]

    def _precompute_templates(self):
        kinds = [t for t, _ in self.specs]
        self.ll_idx = [i for i, t in enumerate(kinds) if t.startswith('ll')]
        self.gl_idx = [i for i, t in enumerate(kinds) if t == 'gl']
        self.gg_idx = [i for i, t in enumerate(kinds) if t == 'gg']
        self.n_ll, self.n_gl, self.n_gg = len(self.ll_idx), len(self.gl_idx), len(self.gg_idx)

        ll = [self.specs[i] for i in self.ll_idx]
        self.ll_nu1 = np.array([key[0] for _, key in ll])
        self.ll_nu2 = np.array([key[1] for _, key in ll])
        self.ll_is_auto = np.array([t == 'll_auto' for t, _ in ll], dtype=bool)
        self.ll_tmpl, self.ll_coloc = {}, {}
        for J1 in self.J_range:
            for J2 in self.J_range:
                M = np.zeros((self.n_ell, self.n_ll))
                for k, (_, (nu1, nu2)) in enumerate(ll):
                    M[:, k] = templates.ll(self.ll_templates, nu1, nu2, J1, J2)
                self.ll_tmpl[(J1, J2)] = M
                # the slots where lines J1 and J2 share emitters, the only ones with a cross shot
                self.ll_coloc[(J1, J2)] = np.any(M != 0, axis=0)

        gl = [self.specs[i][1] for i in self.gl_idx]
        self.gl_zgal = [z_gal for z_gal, _ in gl]
        self.gl_nu = np.array([nu for _, nu in gl])
        self.gl_tmpl = {}
        for J in self.J_range:
            M = np.zeros((self.n_ell, self.n_gl))
            for k, (z_gal, nu) in enumerate(gl):
                M[:, k] = templates.gl(self.gl_templates, z_gal, nu, J)
            self.gl_tmpl[J] = M

        gg = [self.specs[i][1] for i in self.gg_idx]
        self.gg_z1 = [z1 for z1, _ in gg]
        self.gg_z2 = [z2 for _, z2 in gg]
        self.gg_tmpl = np.zeros((self.n_ell, self.n_gg))
        for k, (z1, z2) in enumerate(gg):
            self.gg_tmpl[:, k] = templates.gg(self.gg_templates, z1, z2)
        self._precompute_lines()

    def _precompute_lines(self):
        self.chans = np.array(sorted(set(self.ll_nu1) | set(self.ll_nu2) | set(self.gl_nu)))
        self.ll_c1 = np.searchsorted(self.chans, self.ll_nu1)
        self.ll_c2 = np.searchsorted(self.chans, self.ll_nu2)
        self.gl_c = np.searchsorted(self.chans, self.gl_nu)
        centres = [float(np.mean(zb)) for zb in self.zbins]

        self._lines = {}
        for J in self.J_range:
            lk = line_key(J)
            z = line_rest_freq(J) / self.chans - 1
            ok = z >= 0
            live = ok & (z <= self.line_zmax.get(J, np.inf))
            n = len(self.chans)
            L = dict(z=z, ok=ok, live=live, bin=np.full(n, -1), shape=np.zeros(n), fid_amp=np.zeros(n),
                     shot_bins=np.full((n, 2), -1), shot_shape=np.zeros((n, 2)),
                     fid_shot=np.array([self.fid.shot(J, zi) if o else 0.0 for zi, o in zip(z, ok)]),
                     amp_keys=[f'log{lk}_zbin_{zbin_str(zc)}' for zc in centres],
                     shot_keys=[f'log_shot_{lk}_zbin_{zbin_str(zc)}' for zc in centres])
            if not self.use_sled:
                for c in np.flatnonzero(ok):
                    # a z on an edge is in two bins: the amplitude takes the first, the shot the first with a parameter
                    inside = [i for i, zb in enumerate(self.zbins) if zb[0] - 1e-6 <= z[c] <= zb[1] + 1e-6]
                    for slot, i in enumerate(inside[:2]):
                        L['shot_bins'][c, slot] = i
                        L['shot_shape'][c, slot] = self.fid.bin_shape(J, z[c], centres[i], shot=True)
                    if live[c]:
                        if not inside:
                            raise ValueError(f'z={z[c]:.4f} of {lk} is in no z-bin {self.zbins}')
                        L['bin'][c] = inside[0]
                        L['shape'][c] = self.fid.bin_shape(J, z[c], centres[inside[0]])
                        L['fid_amp'][c] = 10**self.fid.amp(J, z[c])
            self._lines[J] = L

        # T on the slots that get a shot term: the autos and the colocated crosses
        shot_slots = self.ll_is_auto.copy()
        for m in self.ll_coloc.values():
            shot_slots |= m
        self._ll_T = np.zeros((self.n_ell, self.n_ll))
        for k in np.flatnonzero(shot_slots):
            self._ll_T[:, k] = self._ll_transfer(self.ll_nu1[k], self.ll_nu2[k])
        self._ll_noise = np.zeros(self.n_ll)
        if self.noise_power:
            self._ll_noise = np.array([self._noise_power(n1) if auto else self._noise_cross(n1, n2)
                                       for n1, n2, auto in zip(self.ll_nu1, self.ll_nu2, self.ll_is_auto)])

        self.gl_zc = np.array([np.mean(z_gal) for z_gal in self.gl_zgal])
        self.gl_rgl = {J: np.array([self.fid.r_gl(J, z_gal) for z_gal in self.gl_zgal]) for J in self.J_range}
        self.gg_z1c = np.array([np.mean(z1) for z1 in self.gg_z1])
        self.gg_z2c = np.array([np.mean(z2) for z2 in self.gg_z2])
        self._gg_autos = [(k, f'log_gal_shot_zbin_{zbin_str(np.mean(z1))}')
                          for k, (z1, z2) in enumerate(zip(self.gg_z1, self.gg_z2)) if z1 == z2]
        self._gg_fid_shot = {}

    def _line_amps(self, params):
        out = {}
        for J, L in self._lines.items():
            lk = line_key(J)
            if self.use_sled:
                alpha = params.get(f'alpha_{lk}', params.get('alpha'))
                z0 = params.get(f'z0_{lk}', params.get('z0'))
                beta = params.get(f'beta_{lk}', params.get('beta'))
                x = np.maximum((1 + L['z']) / (1 + z0), 1e-10)
                A = 10**params[f'log_A0_{lk}'] * 2.0 / (x**(-alpha) + x**beta)
            else:
                # no parameter for a bin holds it at the fiducial (an assumption on real data)
                p = np.array([10**params[k] if k in params else np.nan for k in L['amp_keys']])[L['bin']]
                A = np.where(np.isnan(p), L['fid_amp'], p * L['shape'])
            out[J] = np.where(L['live'], A, 0.0)
        return out

    def _line_shots(self, params):
        out = {}
        for J, L in self._lines.items():
            if self.use_sled:
                key = f'log_S0_{line_key(J)}'
                S = (10**params[key] * (1 + L['z'])**params.get('gamma_shot', 0.0) if key in params
                     else L['fid_shot'])
            else:
                p = np.array([10**params[k] if k in params else np.nan for k in L['shot_keys']] + [np.nan])
                S = L['fid_shot']
                for slot in (1, 0):
                    q = p[L['shot_bins'][:, slot]]
                    S = np.where(np.isnan(q), S, q * L['shot_shape'][:, slot])
            out[J] = np.where(L['ok'], S, 0.0)
        return out

    def _bias(self, z, params):
        nodes = sorted((float(k.split('_zbin_')[-1].replace('p', '.')), v)
                       for k, v in params.items() if 'bias_gal_zbin_' in k)
        return np.interp(z, [zn for zn, _ in nodes], [b for _, b in nodes])

    def _r_clust(self, J, **params):
        return params.get(f'r_clust_{line_key(J)}', 1.0)

    def _ll_transfer(self, nu1, nu2):
        # the shot we re-add needs the T that templates_dd applied, or model(truth) = data + S (1 - T)
        return templates.pair_transfer(self.T_ll, nu1, nu2) if self.transfer_file else 1.0

    def _noise_power(self, nu):
        if self._ll_noise_clean:
            return self._ll_noise_clean[(round(float(nu), 2), round(float(nu), 2))]
        return self.noise_power[float(nu)]

    def _noise_cross(self, nu1, nu2):
        return self._ll_noise_clean.get((round(float(nu1), 2), round(float(nu2), 2)), 0.0)

    def _model(self, **params):
        out = np.zeros((self.n_ell, self.n_spec))
        A = self._line_amps(params)
        if self.n_ll:
            out[:, self.ll_idx] = self._ll_model(A, params)
        if self.n_gl:
            out[:, self.gl_idx] = self._gl_model(A, params)
        if self.n_gg:
            out[:, self.gg_idx] = self._gg_model(params)
        return out

    def _ll_model(self, A, params):
        S = self._line_shots(params)
        c1, c2 = self.ll_c1, self.ll_c2
        block = np.zeros((self.n_ell, self.n_ll))
        for J1 in self.J_range:
            for J2 in self.J_range:
                block += self.fid.r_ll(J1, J2) * self.ll_tmpl[(J1, J2)] * (A[J1][c1] * A[J2][c2])
                if J1 == J2:
                    continue
                # cross-line shot from common emitters, rho sqrt(S_11 S_22), only at the colocated slots: anywhere
                # else it floods the cross and biases rho low. Zero when the fiducials have no r_shot_cross,
                # since the cross templates then still carry their shot
                key = f'r_shot_cross_{pair_key(J1, J2)}'
                rho = params[key] if key in params else self.fid.rho_shot_cross(J1, J2)
                if rho is not None and rho > 0:
                    m = self.ll_coloc[(J1, J2)]
                    block[:, m] += rho * np.sqrt(S[J1][c1[m]] * S[J2][c2[m]]) * self._ll_T[:, m]

        # each line's own shot goes on the autos only
        auto = self.ll_is_auto
        block[:, auto] += sum(S[J][c1[auto]] for J in self.J_range) * self._ll_T[:, auto]
        return block + self._ll_noise

    def _gl_model(self, A, params):
        b = self._bias(self.gl_zc, params)
        block = np.zeros((self.n_ell, self.n_gl))
        for J in self.J_range:
            block += self._r_clust(J, **params) * self.gl_rgl[J] * b * A[J][self.gl_c] * self.gl_tmpl[J]
        return block

    def _gg_model(self, params):
        block = self.gg_tmpl * (self._bias(self.gg_z1c, params) * self._bias(self.gg_z2c, params))
        for k, key in self._gg_autos:
            if key in params:
                shot = 10**params[key]
            else:
                if k not in self._gg_fid_shot:
                    self._gg_fid_shot[k] = self.fid.gal_shot(self.gg_z1[k])
                shot = self._gg_fid_shot[k]
            if shot > 0:
                block[:, k] += shot
        return block

    def logp(self, **params):
        residual = self.data - self._model(**params)
        chi2 = sum(w @ w for w in self._whiten(residual))
        return -0.5 * chi2 - 0.5 * self._log_det

    # standalone fits outside cobaya; pipe/steps/fiducials.py calls optimize, _gal_shot and _zbin_str

    _zbin_str = staticmethod(zbin_str)

    def _gal_shot(self, z_bin):
        return self.fid.catalog_gal_shot(z_bin)

    def optimize(self, prior_bounds, fixed_params=None, start=None, step=1e-3, max_iter=15,
                 tol=1e-4, fix_unconstrained=True):
        names, bounds, fixed = self._init_priors(prior_bounds, fixed_params)
        start = start or {}
        p = np.array([start[k] if k in start else np.mean(bounds[k]) for k in names])
        p, F = fisher.newton(self, names, p, fixed, np.array([bounds[k] for k in names]),
                             step=step, max_iter=max_iter, tol=tol,
                             fix_unconstrained=fix_unconstrained)
        cov = np.linalg.inv(F + np.eye(len(names)) * 1e-10 * max(np.max(np.diag(F)), 1e-10))
        return dict(zip(names, p)), cov

    def _init_priors(self, prior_bounds, fixed_params=None):
        fixed = dict(fixed_params or {})
        bounds = {}
        ll_freqs = [nu for t, key in self.specs if t.startswith('ll') for nu in key]
        freq_min, freq_max = (min(ll_freqs), max(ll_freqs)) if ll_freqs else (None, None)
        item = {line_key(J): J for J in self.J_range}

        for k, v in prior_bounds.items():
            if self.use_sled:
                if k in ['alpha', 'beta', 'z0', 'gamma_shot']:
                    bounds[k] = v
                elif k.startswith('log_A0_') or k.startswith('log_S0_'):
                    if line_in(k) in item:
                        bounds[k] = v
                elif 'r_clust_' in k and 'gl' in self.data_modes:
                    bounds[k] = v
                elif 'bias_gal' in k and 'gg' in self.data_modes:
                    self._init_bias_priors(bounds, fixed, k, v)
                elif 'gal_shot' in k and '_zbin_' not in k and 'gg' in self.data_modes:
                    self._init_gal_shot_priors(bounds, v)
                continue

            if 'r_clust' in k:
                if 'gl' in self.data_modes:
                    bounds[k] = v
            elif 'bias_gal' in k:
                if 'gg' in self.data_modes:
                    self._init_bias_priors(bounds, fixed, k, v)
            elif 'gal_shot' in k and '_zbin_' not in k:
                if 'gg' in self.data_modes:
                    self._init_gal_shot_priors(bounds, v)
            elif '_zbin_' in k:
                bounds[k] = v
            else:
                # 'logCO21' or 'log_shot_CO21' (a bare 'log_shot' means every line), one param per z-bin
                line = line_in(k)
                is_shot = 'log_shot' in k
                if not (is_shot or (line is not None and k.startswith('log'))) or not freq_min:
                    continue
                for J in ([item[line]] if line in item else self.J_range):
                    lk, nu_rest = line_key(J), line_rest_freq(J)
                    zmin_J, zmax_J = nu_rest / freq_max - 1, nu_rest / freq_min - 1
                    for zb in self.zbins:
                        if zmax_J > zb[0] and zmin_J < zb[1]:
                            zc = zbin_str(np.mean(zb))
                            bounds[f'log_shot_{lk}_zbin_{zc}' if is_shot else f'log{lk}_zbin_{zc}'] = v

        return [k for k in bounds if k not in fixed], bounds, fixed

    def _init_bias_priors(self, bounds, fixed, key, v):
        z_vals = []
        for t, spec_key in self.specs:
            if t == 'gg':
                z_vals.extend([np.mean(spec_key[0]), np.mean(spec_key[1])])
            elif t == 'gl':
                z_vals.append(np.mean(spec_key[0]))
        if not z_vals:
            return
        for zb in self.zbins:
            zc = np.mean(zb)
            if max(z_vals) > zb[0] and min(z_vals) < zb[1]:
                name = f'{key}_zbin_{zbin_str(zc)}'
                if self.fix_gal_bias:
                    fixed[name] = self.fid.bias(zc)
                else:
                    bounds[name] = v

    def _init_gal_shot_priors(self, bounds, v):
        for z1, z2 in zip(self.gg_z1, self.gg_z2):
            if z1 == z2:
                bounds[f'log_gal_shot_zbin_{zbin_str(np.mean(z1))}'] = v
