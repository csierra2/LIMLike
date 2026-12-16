import numpy as np
from scipy.interpolate import interp1d

from limlike.lines import line_key, pair_key


class Fiducial:
    # amplitudes are log10, and -5 (about zero) above line_zmax[J]. gal_shot is the catalog 1/n_gal

    def __init__(self, fid, gal_shot, line_zmax, use_sled):
        self.fid = fid
        self.catalog_shot = gal_shot
        self.line_zmax = line_zmax
        self.use_sled = use_sled
        self._amp = {}
        self._shot = {}
        self._shape = {}

    def amp(self, J, z):
        if z > self.line_zmax.get(J, np.inf):
            return -5.0
        key = line_key(J)
        if self.use_sled:
            if f'log_A0_{key}' not in self.fid:
                return -1.0   # about 0.1 Jy/sr, so the covariance has something
            fid = self.fid
            alpha = fid.get(f'alpha_{key}', fid.get('alpha'))
            z0 = fid.get(f'z0_{key}', fid.get('z0'))
            beta = fid.get(f'beta_{key}', fid.get('beta'))
            x = np.maximum((1 + z) / (1 + z0), 1e-10)
            return np.log10(10**fid[f'log_A0_{key}'] * 2.0 / (x**(-alpha) + x**beta))
        if key not in self._amp:
            self._amp[key] = interp1d(np.array(self.fid[key]['zbins']),
                                      np.array(self.fid[key]['MAPs']), fill_value='extrapolate')
        return float(self._amp[key](z))

    def shot(self, J, z):
        # extrapolate past the nodes like templates_dd does, or model(truth) != data at the band edges of every line
        key = line_key(J)
        if key not in self.fid.get('shot_noise', {}):
            return 0.0
        if key not in self._shot:
            d = self.fid['shot_noise'][key]
            self._shot[key] = interp1d(np.array(d['zbins']), np.array(d['MAPs']),
                                       fill_value='extrapolate')
        return 10**float(self._shot[key](z))

    def bin_shape(self, J, z, z_center, shot=False):
        # A(z) = 10**param * bin_shape. a flat amplitude per bin sawtooths against the data-driven templates and
        # biases the amplitudes
        key = (J, round(float(z), 9), round(float(z_center), 9), shot)
        if key not in self._shape:
            if shot:
                s_c = self.shot(J, z_center)
                self._shape[key] = float(self.shot(J, z) / s_c) if s_c > 0 else 1.0
            else:
                self._shape[key] = float(10**(self.amp(J, z) - self.amp(J, z_center)))
        return self._shape[key]

    def bias(self, z):
        if 'bias_gal' in self.fid:
            zb, b = self.fid['bias_gal']['zbins'], self.fid['bias_gal']['MAPs']
        else:
            keys = sorted((k for k in self.fid if k.startswith('bias_gal_zbin_')),
                          key=lambda k: float(k.split('bias_gal_zbin_')[-1]))
            zb = [float(k.split('bias_gal_zbin_')[-1]) for k in keys]
            b = [float(self.fid[k]) for k in keys]
        return float(interp1d(np.array(zb), np.array(b), fill_value='extrapolate')(z))

    def catalog_gal_shot(self, z_bin):
        z_bin = tuple(round(x, 6) for x in z_bin)
        for k, v in self.catalog_shot.items():
            if tuple(round(x, 6) for x in k) == z_bin:
                return v
        raise KeyError(f'no galaxy shot noise for z bin {z_bin} in the data file')

    def gal_shot(self, z_bin):
        if 'gal_shot_noise' not in self.fid:
            return self.catalog_gal_shot(z_bin)
        d = self.fid['gal_shot_noise']
        return float(10**np.interp(float(np.mean(z_bin)), np.array(d['zbins']), np.array(d['MAPs'])))

    def r_corr(self, J):
        return self.fid.get('r_values', {}).get(line_key(J), 1.0)

    def r_ll(self, J1, J2):
        if J1 == J2:
            return 1.0
        d = self.fid.get('r_ll_values') or {}
        return d.get('__'.join(sorted((line_key(J1), line_key(J2)))), 1.0)

    def r_gl(self, J, z_gal):
        # the data-driven GL template is divided by this, so the model and the covariance both have to put it back
        d = (self.fid.get('r_GL') or {}).get(line_key(J))
        if not d:
            return 1.0
        return float(np.interp(np.mean(z_gal), d['zbins'], d['MAPs']))

    def rho_shot_cross(self, J1, J2):
        v = (self.fid.get('r_shot_cross') or {}).get(pair_key(J1, J2))
        return None if v is None else float(v)
