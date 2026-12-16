# LIMLike

Joint analysis of line intensity maps and galaxy surveys. LIMLike forward-models
the line-line, galaxy-line and galaxy-galaxy angular power spectra of a mm-wave
intensity mapping survey crossed with a galaxy catalog, and fits the amplitude of
every line in every redshift bin with a [Cobaya](https://cobaya.readthedocs.io)
likelihood. It was built for the SPT-SLIM x LSST forecast in Sierra et al. (in
prep).

It does three things:

1. **Make data** from mock cubes and galaxy catalogs: bandpowers, the continuum
   cleaning transfer function, fiducial amplitudes and data-driven templates
   (`limlike.pipe`).
2. **Build and sample the likelihood** (`limlike.likelihood`, `limlike.cobaya_config`,
   `limlike.fisher`).
3. **Infer parameters** from the chains or the Fisher matrix.

## Install

```bash
conda env create -f environment.yml && conda activate limlike
pip install -e .
```

## Where the data lives

Nothing in the repo hardcodes a path. Every input and output hangs off
`$LIMLIKE_DATA` (default `./data`):

```
data/cubes       mock intensity cubes, one directory per cube_name
data/halo_cats   halo catalogs the galaxy samples are drawn from
data/gal_cats    galaxy count maps, one directory per gal_name
data/spectra     measured bandpowers
data/templates   transfer functions and templates
data/fiducials   fiducial amplitudes
data/chains      cobaya yamls, chains, covariance caches
```

Any one of them can be moved on its own with `LIMLIKE_CUBES`, `LIMLIKE_CHAINS`
and so on (`limlike/roots.py`).

## Workflow

```bash
# 0. galaxy count maps on the same tiles as the cubes (the cubes come from SIDES)
python catalogs/photoz_cat.py

# 1. data: D, T, E, ideal templates, fiducials, data-driven templates
python -m limlike.pipe.run --dataset SLIM_100deg2 --check     # what exists, what's missing
python -m limlike.pipe.run --dataset SLIM_100deg2 --all --skip-existing

# 2. likelihood: write the yaml, build the Fisher proposal + covariance, sample
python configs/make_config.py slim_joint
python -m limlike.fisher data/chains/slim_joint.yaml
mpirun python -m cobaya run -r data/chains/slim_joint.yaml
```

The covariance build is expensive (about an hour for the joint SLIM run), so it
belongs in a batch job, as do the pipeline and the chain. It is cached next to the chain and fingerprinted against
its inputs, so restarts and the Fisher step share one build.

## Layout

```
limlike/
  likelihood.py      the Cobaya likelihood (LIMLike): data vector, model, logp
  covariance.py      Knox covariance at the fiducials, its cache and truncation
  templates.py       template and transfer-file readers
  fiducial.py        the fiducial model interpolated in z
  binning.py         the amplitude z-bins gen_config and LIMLike share
  cobaya_config.py   gen_config: priors, binning, masking -> cobaya input dict
  fisher.py          Jacobian, Fisher matrix, Newton fit; proposal covmat / forecast
  power_spectrum.py  flat-sky cross power
  mode_coupling.py   bandpower mode-coupling matrix
  cube_utils.py      helpers for the catalog scripts
  lines.py           rest frequencies of the lines
  roots.py           data directories
  pipe/              the data pipeline (see pipe/README.md for stages and contracts)
catalogs/            galaxy count maps: LSST-like photo-z, DESI-like spec-z
configs/             make_config.py: one entry per run
```

## Chains made before the cleanup

The git tag `paper-chains` is the code the paper's chains were run with. To
resume one of those chains, check out `paper-chains`; for a new run, write a
fresh yaml with `configs/make_config.py`.

## Using it on your own survey

- **A new dataset** is one entry in `limlike/pipe/datasets.py`: cube and
  catalog names, band, lines, instrument noise. `mmLIM-Wideband` (125 to 310 GHz,
  single realization) is a second worked example. A new line also needs its rest
  frequency in `line_freqs` in `lines.py`.
- **A new run** is one entry in `configs/make_config.py`.
- **Foregrounds** are yours to add. The pipeline cleans whatever smooth continuum
  is in the full cube with a per-voxel polynomial and measures the transfer
  function on the lines-only cube, so anything you add to the full cube before
  running is handled the same way the CIB is. A CMB hook is built in
  (`add_cmb=True`, you supply the maps); see `limlike/pipe/README.md`.

## License

MIT
