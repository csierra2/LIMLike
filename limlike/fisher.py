# python -m limlike.fisher <chains>/<name>.yaml [out.covmat]
import os
import sys

import numpy as np
import yaml
from cobaya.model import get_model


def model_at(like, names, p, fixed):
    return like._model(**{**dict(zip(names, p)), **fixed})


def jacobian(like, names, p, fixed, step=1e-3):
    D = np.empty((len(names), like.n_ell, like.n_spec))
    for j in range(len(names)):
        h = step * (1 + abs(p[j]))
        pp, pm = p.copy(), p.copy()
        pp[j] += h
        pm[j] -= h
        D[j] = (model_at(like, names, pp, fixed) - model_at(like, names, pm, fixed)) / (2 * h)
    return D


def fisher_matrix(like, D):
    F = np.zeros((len(D), len(D)))
    for d in like._whiten(D):
        F += d @ d.T
    return F


def newton(like, names, p, fixed, bounds, step=1e-3, max_iter=15, tol=1e-4,
           fix_unconstrained=True, verbose=True):
    n = len(names)

    def loglike(q):
        return -0.5 * sum(w @ w for w in like._whiten(like.data - model_at(like, names, q, fixed)))

    if verbose:
        print('--- Fisher Optimization ---')
    active = np.ones(n, dtype=bool)
    F = np.zeros((n, n))
    for it in range(max_iter):
        D = jacobian(like, names, p, fixed, step)
        if not np.isfinite(D).all():
            print('Non-finite derivatives')
            break
        F = np.zeros((n, n))
        g = np.zeros(n)
        for d, r in zip(like._whiten(D), like._whiten(like.data - model_at(like, names, p, fixed))):
            F += d @ d.T
            g += d @ r

        unconstrained = np.diag(F) < 1e-20
        if it == 0 and np.any(unconstrained):
            if verbose:
                print(f'Unconstrained parameters: {[names[i] for i in np.flatnonzero(unconstrained)]}')
            if fix_unconstrained:
                if verbose:
                    print('  -> Fixing at current values')
                active &= ~unconstrained

        Fa = F[np.ix_(active, active)]
        Fa = Fa + np.diag(np.diag(Fa)) * 1e-6
        try:
            delta_a = np.linalg.solve(Fa, g[active])
        except np.linalg.LinAlgError:
            eig = np.linalg.eigvalsh(Fa)
            print(f'Singular Fisher: eigs [{eig.min():.2e}, {eig.max():.2e}]')
            break
        delta = np.zeros(n)
        delta[active] = delta_a

        pnew = np.clip(p + delta, bounds[:, 0], bounds[:, 1])
        ll_old, ll_new = loglike(p), loglike(pnew)
        scale = 1.0
        while ll_new < ll_old and scale > 1e-8:
            scale /= 2
            pnew = np.clip(p + scale * delta, bounds[:, 0], bounds[:, 1])
            ll_new = loglike(pnew)
        # the step actually taken, since a param pinned at a bound keeps a large delta
        norm = np.linalg.norm(pnew - p)
        p = pnew
        if verbose:
            print(f'  Iter {it + 1}: step={norm:.2e}')
        if norm < tol:
            break
    return p, F


def fisher_covmat(cfg_path, out_path=None):
    out_path = out_path or cfg_path.replace('.yaml', '.fisher.covmat')
    info = yaml.unsafe_load(open(cfg_path))
    info['debug'] = False
    model = get_model(info)
    like = model.likelihood[list(info['likelihood'])[0]]

    names = list(model.parameterization.sampled_params())
    truth = np.array([info['params'][k]['ref']['loc'] for k in names])
    fixed = model.parameterization.constant_params()
    print(f'{len(names)} sampled params, {len(fixed)} fixed. Building Fisher at truth...')
    F = fisher_matrix(like, jacobian(like, names, truth, fixed))
    F += np.eye(len(names)) * 1e-10 * np.max(np.diag(F))

    # flat priors go in as Gaussian precisions 12/(max-min)^2, or the unconstrained
    # shot and rho_cross directions make the proposal useless
    prior_var = np.array([(info['params'][k]['prior']['max'] - info['params'][k]['prior']['min'])**2 / 12.0
                          for k in names])
    # keep these two inverses separate, the regression goldens depend on the rounding
    cov = np.linalg.inv(F)
    cov = np.linalg.inv(np.linalg.inv(cov) + np.diag(1.0 / prior_var))

    # cobaya Choleskys this, so make it symmetric and PSD
    cov = 0.5 * (cov + cov.T)
    w, V = np.linalg.eigh(cov)
    if w.min() <= 0:
        print(f'  min eigenvalue {w.min():.3e} -> flooring at 1e-12 x max')
        w = np.clip(w, 1e-12 * w.max(), None)
        cov = V @ np.diag(w) @ V.T

    sig = np.sqrt(np.diag(cov))
    print(f'proposal sigma: median={np.median(sig):.4f}  min={sig.min():.4g}  max={sig.max():.4g}')
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    np.savetxt(out_path, cov, header=' '.join(names))
    print(f'wrote {out_path}')


if __name__ == '__main__':
    fisher_covmat(*sys.argv[1:])
