"""
Run this to write the cobaya yaml for one of the runs below to <chains>/<name>.yaml.

    python configs/make_config.py slim_joint
"""
import os
import sys

from limlike import roots
from limlike.cobaya_config import gen_config, save_config

# CI10xCO65 and CO54xCO76 lose every slot under ll_cross_tf_range, so they stay fixed
shot_cross_pairs = ['CO32xCO43', 'CO43xCO54', 'CO43xCI10', 'CO54xCO65',
                    'CI10xCO54', 'CO65xCO76', 'CO65xCO87', 'CO76xCO87']

base = dict(
    dataset='SLIM_100deg2',
    sim_idx=5,
    transfer=True,
    ll_cross_tf_range=[0.0, 2.0],
    J_range=[2, 3, 4, 5, 6, 7, 8, 'CI10'],
    data_modes=['ll', 'gl', 'gg'],
    sim_type='Full',
    fix_gal_bias=False,
    fix_shot_noise=False,
    fix_gal_shot=True,
    fit_shot_cross=True,
    fit_shot_cross_pairs=shot_cross_pairs,
    fix_r_clust=True,
    r_clust_val=1.0,
    zmin=0.3, zmax=6.5, delta_z=0.3,
    min_lim_channels=5,
    mask_auto_only_tail=False,
    cov_reg='truncate',
    learn_proposal_Rminus1_max=1e5,
    learn_every=250,
)

runs = {
    # paper baseline, LIM x LSST photo-z, and its LIM-only ablation
    'slim_joint': dict(min_lim_channels=1),
    'slim_llonly': dict(min_lim_channels=1, data_modes=['ll']),

    # cost of cleaning: the same analysis with and without the continuum
    'slim_cib': dict(),
    'slim_nocib': dict(data_tag='SLIM_100deg2_nocib', transfer=False, ll_cross_tf_range=None,
                       sim_type='all_lines', fit_shot_cross_pairs=None),

    # photo-z vs spec-z, both on the uniform delta_z grid so they agree bin for bin
    'slim_photoz_unif': dict(tpl_tag='SLIM_100deg2_unif_cib', fid_tag='SLIM_100deg2_unif',
                             independent_gal_bins=True),
    'slim_specz': dict(data_tag='SLIM_100deg2_specz_cib', ideal_tag='SLIM_100deg2_specz',
                       fid_tag='SLIM_100deg2_specz', independent_gal_bins=True),

    # single-realization wideband forecast, with no crossshot measurement
    'mmlim_wideband': dict(dataset='mmLIM-Wideband', sim_idx=0,
                           J_range=[2, 3, 4, 5, 6, 7, 8, 'CI10', 'CII'],
                           fit_shot_cross=False, fit_shot_cross_pairs=None,
                           zmin=0.0, zmax=8.0, min_lim_channels=1,
                           line_zmax={'CII': 8.0}),
}


def build(name):
    kw = {**base, **runs[name]}
    dataset = kw.pop('dataset')
    data_tag = kw.pop('data_tag', f'{dataset}_cib')
    tpl_tag = kw.pop('tpl_tag', data_tag)
    ideal_tag = kw.pop('ideal_tag', dataset)
    fid_tag = kw.pop('fid_tag', ideal_tag)
    transfer = kw.pop('transfer')

    prefix = f'{roots.chains}/{name}'
    config, *_ = gen_config(
        data_file=f'{roots.spectra}/{data_tag}_noisy_data.npy',
        templates={
            'll':        f'{roots.templates}/{tpl_tag}_LL_datadriven.h5',
            'gal':       f'{roots.templates}/{tpl_tag}_GL_GG_datadriven.h5',
            'll_ideal':  f'{roots.templates}/{ideal_tag}_LL_ideal.h5',
            'gal_ideal': f'{roots.templates}/{ideal_tag}_GL_GG_ideal.h5',
        },
        fiducial_file=f'{roots.fiducials}/{fid_tag}_fiducials_binned.pkl',
        transfer_file=f'{roots.templates}/{data_tag}_transfer.npy' if transfer else None,
        output_prefix=prefix,
        covmat=f'{prefix}.fisher.covmat',
        **kw,
    )
    os.makedirs(roots.chains, exist_ok=True)
    save_config(config, f'{prefix}.yaml')
    return f'{prefix}.yaml'


if __name__ == '__main__':
    build(sys.argv[1])
