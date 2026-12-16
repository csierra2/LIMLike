# limlike.pipe: the data-driven template pipeline

Takes mock intensity cubes and galaxy count maps and writes everything the
likelihood reads: the data vector, the cleaning transfer function, the fiducial
amplitudes and the data-driven templates. Datasets are entries in `datasets.py`.

## Usage

```bash
python -m limlike.pipe.run --dataset SLIM_100deg2 --check        # dry run
python -m limlike.pipe.run --dataset SLIM_100deg2 --all          # every stage
python -m limlike.pipe.run --dataset SLIM_100deg2 --stage comps crossline
python -m limlike.pipe.run --dataset SLIM_100deg2 --stage templates --set ell_min=200
```

Any config key can be overridden with `--set key=value`, for instance
`n_tiles=2` or `limit_tiles=True tile_idx=3` for a quick run on part of the
tiles. Input and output directories come from `limlike/roots.py`.

## Inputs on disk

```
<cubes>/<cube_name>/tile_<i>_<j>/<cube_name>_tile_<i>_<j>_<ext>    tiled, one realization per tile
<cubes>/<cube_name>/<cube_name>_<ext>                              or a single realization
<gal_cats>/<gal_name>/<gal_name>_tile_<i>_<j>.npy                  pickled dict: gal_counts, zbins, sigmaz
<gal_cats>/<gal_name>/<gal_name>_gal_maps.npz                      single realization
```

`<ext>` is the component: the full cube (`full_ext`), the lines-only cube
(`lines_ext`) and one cube per line (`{line}_nobeam_MJy_sr.fits` unless
`line_ext_overrides` says otherwise). The cubes in the paper come from SIDES;
`catalogs/photoz_cat.py` and `catalogs/specz_cat.py` make the galaxy count maps
from the SIDES halo catalogs.

## Layout

```
run.py          the CLI: stage order, input checks, --check
config.py       defaults and build_config(dataset, variant, **overrides)
datasets.py     one entry per survey
paths.py        every artifact name, and the stage graph
tile_io.py      tiles on disk: listing, the frequency grid, cubes in uK, galaxy maps
measure.py      what the measurement stages share: pairs, window, maps, bandpowers, shot
noise.py        photon noise and the optional CMB we add to the cube
cleaning.py     the masked polynomial continuum fit and its operator
lines.py        line helpers on top of limlike.lines
steps/          one module per stage, each with run(config)
```

## Stage graph

```
data       D (+T)   {run_tag}_noisy_data.npy, {run_tag}_transfer.npy        steps/data.py
  └─ ideal          {comps_tag}_LL[_ideal].h5, _GL_GG[_ideal].h5           steps/templates_ideal.py
comps      E        {comps_tag}_ideal_comps_ens_data.npy                     steps/comps.py
crossline  E        {comps_tag}_crossline_comps_ens_data.npy                 steps/crossline.py
  └─ crossshot      {comps_tag}_crossshot_fid.pkl  (crossshot=True only)     steps/crossshot.py
       └─ fiducials F    {comps_tag}_fiducials_*.pkl   (needs comps + ideal)  steps/fiducials.py
            └─ templates TPL  {run_tag}_LL_datadriven.h5, _GL_GG_datadriven.h5
                                                     (needs E + F + T)      steps/templates_dd.py
```

The cib variant measures the full cube, cleaned, and also writes T; the nocib
variant measures the lines-only cube with no cleaning and no T. `run_tag` names
the per-variant artifacts (D, T, TPL). `comps_tag` names the CIB-blind ones (E,
the cross-line shot, ideal, F), which the `cib` and `nocib` variants share. They
are not shared across changes to the ell binning, the frequency grid or the
window: rebuild E and F then.

Hand-off: `configs/make_config.py` points `cobaya_config.gen_config` at the TPL,
ideal, F, D and T paths by tag. The covariance build that follows is expensive,
so run it in a batch job.

## The two contracts (do not break)

**Renormalization** (`steps/templates_dd.py`): model(truth) == data.

| sector | template |
|---|---|
| LL auto-ν | `T = (<C> − S_fid) / A²` |
| LL cross-line | `T = (<C> − S_cross) / (A1·A2·r_ll)` |
| GL | `T = <C> / (b·A·r_GL)` |
| GG auto | `T = (<C> − S_gal) / (b1·b2)` |
| GG cross | `T = <C> / (b1·b2)` |

then × empirical T(ℓ). `S_cross = r_shot_cross·sqrt(S_a·S_b)` when F carries
`r_shot_cross` (crossshot on), and 0 otherwise, so the cross templates keep their
shot. **M_mc is never applied** to the data-driven templates: the measured
pseudo-Cl already carry the window's coupling, and applying it couples twice.
`r_GL` is divided out at build time and put back by the likelihood in **both** the
model and the covariance; never strip one side (that was the CO21 low bias).
`r_ll_values` are deliberately absent from F, so it's 1.0 on both sides: the
measured templates already carry the true cross-line decorrelation and an
empirical r would count it twice.

**Likelihood file formats** (`likelihood.py`): HDF5
`/ll_pairs/{L1}x{L2}/{nu1:.2f}_{nu2:.2f}` (L1 = lower rest frequency),
`/gl_pairs/{L}/zgal_{z:.6f}_{z:.6f}_nu_{nu:.2f}`, `/gg_pairs/z1_..._z2_...`;
frequencies rounded to 2 dp, redshifts to 6 dp; the D, T and F pickle keys as
`steps/data.py` and `steps/fiducials.py` write them. Same-line cross-ν LL entries
are never written, since their presence admits unmodeled pairs into the data
vector.

## Dataset notes

**SLIM_100deg2**: 16 full-survey realization tiles, 125 to 175 GHz, crossed with
an LSST-like photo-z sample. The dataset of the paper.

- `--variant nocib` is the no-continuum twin on the lines-only cube. It shares
  `comps_tag` with the cib variant, so only `data` and `templates` rebuild. Use it
  to separate cleaning-induced error from template misspecification.
- `crossshot=True` runs the crossshot stage after `crossline`. It measures the
  cross-line shot coherence on the line cubes, `fiducials` attaches it to F as
  `r_shot_cross`, and `templates` strips that shot from the cross templates so
  `fit_shot_cross` can free it. A run under another `comps_tag` that reuses the
  SLIM E points `crossshot_fid_file` at the existing measurement.
- `add_cmb=True` adds a CMB to the full cube before the noise draws and before
  cleaning. You supply one map per tile at `cmb_ref_freq` in uK_RJ under
  `<cmb_maps>` and the pipeline
  scales it to the other channels by f(nu) = x^2 e^x / (e^x - 1)^2. Only the full
  cube gets it, so T and every comps and fiducial artifact are untouched. Any
  other foreground you want in the mocks goes into the full cube the same way,
  before the pipeline sees it.

**mmLIM-Wideband**: single realization, 125 to 310 GHz, **forecast mode**.

- E, F, TPL and D all come from the one density field, so cosmic variance cancels
  between model and data. Recovery tests are circular by construction (they
  validate plumbing, not template robustness). The sigma forecasts stay honest
  because the covariance is the analytic Knox one.
- The N_sim axis is `n_noise_real` seeded noise draws on the one signal cube.
- T is measured on the one realization, so its scatter is undefined.
  `transfer_sigma_floor` substitutes per-sector fractional floors calibrated on
  SLIM (`{'ll': 0.03, 'gl': 0.5}`). The GL transfer scatter really is about 50%,
  so don't flatten it to the LL value or GL becomes over-informative.
- CI21 (809.342 GHz) is a same-channel blend with CO76 (ratio 1.0033), so it is in
  the cleaning mask only and has no analysis params (`lines.check_no_blends`).
- CII is analyzed to z = 8 (`line_zmax`). 125 to 211 GHz is cleaning mask only.
- The noise parameters are SLIM placeholders, marked `TODO` in `datasets.py`.
- No crossshot, so the cross templates keep their shot.

Stage outputs are guarded: a stage whose output is set with a `*_file` key
refuses to run, so pointing an input at an existing artifact can't overwrite it.
