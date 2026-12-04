# Changelog

## v2.0.0 (unreleased)

ehtim 2.0 is the first release since 1.3.2. It adds imaging with JAX on CPUs and GPUs, new
optimizers, parameter surveys on the GPU, and finufft in place of pyNFFT. It also fixes many
bugs, several of which gave wrong results without an error. It needs Python 3.11 or newer.
Version 1.4.0 was prepared but never published, so everything in it is part of 2.0.

The public 2017 M87 and Sgr A* imaging scripts run on 2.0 without changes. Their images match
1.3.2, except where one of the fixes below changes them.

Support for mixed polarization (arrays with both linear and circular feeds) is planned for 2.1.
2.0 contains only groundwork for it.

### Highlights

- **Imaging with JAX, on the CPU or a GPU.** Call `eh.set_backend('jax')`, which turns on JAX's
  64-bit mode, then pass `use_jax=True` to `make_image`. The objective and its gradient then run
  in JAX and give the same images as NumPy. This works for Stokes I, polarimetric and
  multi-frequency imaging, with `ttype='direct'` or `'nfft'`. Install with
  `pip install "ehtim[jax]"` (CPU) or `pip install "ehtim[gpu]"` (CUDA 12). The GPU pays off on
  large data sets. For a single EHT-sized image the default NumPy path is faster. (#291, #295)
- **More optimizers.** `make_image(optimizer=...)` takes the scipy methods `'lbfgs'` (the
  default), `'cg'`, `'newton-cg'` and `'tnc'`; the optax optimizers `'optax-lbfgs'`,
  `'optax-lbfgs-bt'`, `'adam'`, `'adamw'`, `'sgd'` and `'rmsprop'`; or your own function. The
  optax optimizers run the whole loop in JAX on `jax_device`. Add new names with
  `ehtim.imaging.optimizers.register_optimizer`. (#304, #326)
- **One image on several GPUs.** `make_image(shard=True)` splits the data terms across the local
  GPUs, by baseline or by frequency channel (`shard_axis`). It needs an optax optimizer;
  `'optax-lbfgs-bt'` is recommended. (#304, #329)
- **Parameter surveys on the GPU.** `ehtim.imaging.survey_gpu.run_survey_gpu` reconstructs a
  whole grid of data-term weights, regularizer weights, prior sizes and systematic noise levels in
  one run. It runs in float32 when JAX's 64-bit mode is off, which is many times faster on GPUs
  that are slow at float64. (#304, #328, #349)
- **finufft replaces pyNFFT.** `ttype='nfft'`, the default, now uses finufft, which pip installs
  for you. The new `Imager` arguments `nfft_eps` (default 1e-6) and `nfft_nthreads` set its
  accuracy and threads. By default the thread count follows the size of the transform, which
  makes EHT-sized imaging much faster on machines with many cores. The README lists two
  environment variables that speed up imaging further. (#253, #334, #343)
- **Multi-frequency uvfits loading.** `load_uvfits(..., average_if=False)` or
  `average_channel=False` keeps IFs or channels apart and returns a list of `Obsdata`, one per
  frequency, ready for multi-frequency imaging. The faster reader is now the default
  (`speedups=True`). (#314)
- **Interactive plots.** `ehtim.plotting.interactive` makes Plotly figures: `plot_bl`, `plotall`,
  `plot_gains`, and a `dashboard` that shows an image with its data fit, gains and D-terms. It
  needs plotly. (#269)
- **Averaging without pandas.** `Obsdata.avg_coherent` and `avg_incoherent` now use NumPy code
  in the new `ehtim.statistics.averaging`, with inverse-variance weights by default (see below).
  (#252)
- **New regularizer `ptv2`,** the squared total variation of the linear polarization image: a
  smooth version of `ptv`. (#316)
- **Less memory with `ttype='direct'`.** Gradients no longer copy the Fourier matrix. A
  `DirectMatrixSizeWarning` tells you when the matrices pass 1 GB; change the limit with
  `ehtim.const_def.DIRECT_MATRIX_WARN_GB`. (#327)
- **Imaging math as plain functions.** The objective, its gradient and the data products are
  functions in `ehtim.imaging.imager_backend`, such as `compute_objective` and
  `compute_objective_grad`, which you can call without an `Imager`. (#226, #227, #231, #232, #239)
- **Gains and D-terms in separate tables.** A `Caltable` keeps per-site gains in `ct.gains` and
  D-terms in `ct.dterms`, each with its own times. `ct.data` still gives the gains, and caltables
  saved by 1.3.2 load as before. (#331)
- **Current Python and packages.** ehtim runs on Python 3.11 to 3.14, with NumPy 2 and current
  SciPy, Astropy and matplotlib. (#271, #344)
- Smaller additions: `eh.__version__` gives the version. `Movie` frame accessors such as
  `iframes` and `rrframes` now work in any polrep, as they do on `Image`. `Image` and `Movie`
  accept `polrep='lin'`, and `docs/polarization_conventions.md` sets out the polarization
  conventions. (#218, #270)

### Breaking changes and upgrade notes

#### Installing

- Python 3.11 or newer is required. 1.3.2 declared no Python version. (#271, #344)
- NumPy 2.0 or newer is required, with SciPy 1.13, Astropy 6.0, h5py 3.0 and NetworkX 3.0 or
  newer. (#271)
- finufft is now a required dependency. pyNFFT is no longer used. (#253)
- pandas, paramsurvey and future are no longer installed with ehtim. Install pandas for
  `ehtim.statistics.dataframes`, `Obsdata.flags_from_file` and
  `Obsdata.filter_subscan_dropouts`, paramsurvey for `ehtim.survey`, and plotly for
  `ehtim.plotting.interactive`. (#252, #271, #289, #344)
- For JAX, use Python 3.12 or newer if you can. On Python 3.11 you stay on jax 0.10 and
  jax-finufft 1.3, and ehtim runs a short warm-up before its first JAX transform to avoid a crash
  in jax-finufft 1.3.1. The jax-finufft on PyPI runs only on the CPU. For `ttype='nfft'` on a
  GPU, install jax-finufft with CUDA support by hand, as `tutorials/ehtim_tutorial_jax.ipynb`
  describes. (#339, #344, #349, #351)

#### Results that change

- `debias` now defaults to `False` in the `Imager` and in the chi-squared functions
  (`chisqdata`, `Obsdata.chisq`). Amplitude and closure-amplitude chi-squared values change;
  images change little. Pass `debias=True` for the 1.3.2 behavior. (#227)
- `avg_coherent` and `avg_incoherent` now weight by inverse variance (`invvar_avg=True`) and warn
  once that this changed. Averaged sigmas get smaller. `invvar_avg=False` gives the 1.3.2 result,
  except with `moving=True`, whose window is now centered on each time. (#252, #289)
- The polarimetric data terms `pvis`, `m` and `vvis` now apply `snrcut` and `systematic_noise`
  as the Stokes I terms do (`m` gets no systematic noise), and drop rows with missing data. A
  single float `snrcut` applies to every term, so polarimetric scripts that set either option
  get different results. The `Imager` warns with `PolWeightingAppliedWarning`. The polarimetric
  terms still ignore `weighting`, and warn with `PolWeightingIgnoredWarning` when it isn't
  `'natural'`. `Obsdata.polchisq` applies `snrcut` and `systematic_noise` too. (#325, #345)
- `ttype='nfft'` runs finufft at `nfft_eps=1e-6`, which is more accurate than 1.3.2's pyNFFT
  setup, so images differ slightly from 1.3.2. (#253, #334)
- `make_image()` without `mf` keeps the `Imager`'s multi-frequency setting. 1.3.2 switched
  multi-frequency imaging off. (#324)
- The `Imager` rebuilds its data products whenever a setting that built them changes, including
  `clipfloor`, `maxset`, `ttype` and settings changed before the first run. 1.3.2 could image
  with stale data products in these cases. (#324)
- Polarimetric imaging that starts from an image without polarization now uses a seeded random
  start, so runs repeat exactly. The start differs from 1.3.2's. (#304)
- Simulated noise and gain errors for a given `seed` are now the same in every Python process,
  but differ from what 1.3.2 drew. (#284, #315)
- `load_uvfits` raises `NotImplementedError` for files whose antenna table lists linear or mixed
  feeds. 1.3.2 loaded them as if the feeds were circular. (#283)

#### Code changes

- The `Imager` no longer has the attributes `pol_next`, `transform_next`, `mf_next`,
  `mf_order`, `mf_order_pol`, `mf_rm` and `mf_cm`. Setting them does nothing and raises no error.
  Pass `pol`, `transform`, `mf` and the `mf_*` orders to `Imager(...)`, or `pol`, `mf` and the
  `mf_*` orders to `make_image`. (#239)
- `ttype='fast'` raises a `ValueError` everywhere; use `ttype='nfft'` (recommended) or
  `'direct'`. The `Imager` arguments `fft_conv_func`, `fft_interp_order`, `fft_pad_factor` and
  `fft_gridder_prad` raise too; set the nfft accuracy with `nfft_eps`. Lower-level functions such
  as `chisqdata` and `Obsdata.chisq` still accept `fft_pad_factor` and `p_rad`, but ignore them.
  (#350)
- An unknown `ttype` in `Image.sample_uv` or `obs_simulate.sample_vis` now raises. 1.3.2
  silently used the direct transform. In `dynamical_imaging` it raises instead of imaging without
  the data terms. (#350)
- `Image.sample_uv`, `Image.observe_same_nonoise` and `obs_simulate.sample_vis` drop the `cache`
  argument, and the arguments after `ttype` are now keyword-only. Calls that pass them by position
  raise `TypeError`. (#350)
- `save_caltable` and `Caltable.save_txt` raise if caltable files already exist in the folder.
  Pass `overwrite=True` to replace them. (#331)
- `save_dtype_txt(obs, fname, data, dtype)` now takes the table to save, and
  `load_dtype_txt(filename, dtype)` returns it instead of storing it on an `Obsdata`. (#246)
- `load_uvfits` renames `trial_speedups` to `speedups` (default `True`). `Obsdata(...)` and
  `Obsdata.reorder_baselines` no longer take `trial_speedups`. (#267, #314)
- `eh.version` is gone; use `eh.__version__`. (#218)
- The telescope table type `ehtim.const_def.DTARR` has a new `feed_type` field, and its SEFD and
  D-term fields have new main names (`sefd_p1`, `sefd_p2`, `d_p1`, `d_p2`). The old names still
  work. Code that fills a tarr from 11-element tuples must add a feed type such as `'rl'`. Old
  tarrs passed to `Array`, `Obsdata` or `Caltable` are upgraded automatically. (#254)
- Array, observation and caltable text files written by 2.0 have an extra `feed_type` column.
  2.0 reads files from 1.3.2, but 1.3.2 can't read files from 2.0. (#254, #260)
- The site table that `Vex` reads moved from `arrays/SITES.txt` to `ehtim/SITES.txt`, so it is
  installed with the package. (#344)
- `Movie.rlvec` and `Movie.lrvec` are now `rlframes` and `lrframes`. The old names raise an error
  that says so. (#270)
- `regularizer`, `polregularizer` and `regularizer_mf`, and their `*grad*` versions, raise on an
  unknown regularizer name. 1.3.2 returned 0. (#238)
- The averaging functions no longer return pandas DataFrames; `return_type='df'` raises. (#252)
- Deprecated: `leakage_cal` (use `leakage_cal_new`) and `Image.resample_square` (use
  `Image.regrid_image`). (#273, #276)

### Bug fixes

#### Imaging

- `tvlog` and `tv2log` treated the sky outside the image as 1 Jy, which pushed flux toward the
  image edge at high weights. They now leave out differences across the image edge and masked
  pixels. They also returned NaN when part of the image was masked, which happens by default when
  the prior has pixels equal to zero. (#258, #323)
- The spectral-index TV regularizers treated the spectral index outside the image as 0, which
  pulled the fitted index toward 0. (#323)
- Multi-frequency polarimetric imaging had wrong gradients. With `pol='P'` the Stokes I spectral
  index never moved from its start, and the gradients of the polarization-fraction spectral terms
  were too small. `flux_mf` now works in this mode too. (#318)
- The `rgauss` regularizer had a wrong gradient, and failed on rectangular images. (#225)
- Polarimetric imaging gave NaN at the first step when some rows had no cross-hand data, as in
  the CASA-calibrated 2017 M87 polarization release. Those rows are now dropped. (#345)
- `multifreq_dynamical_imaging` had a wrong gradient, because four of its terms shared one array.
  (#339)
- StarWarps silently left out the bispectrum term, because `Obsdata.bispectra` failed on
  single-time frames (see `tlist` below). StarWarps movies change as a result. (#266)

#### Data, simulation and calibration

- `Obsdata.polchisq` always failed with a `NameError`. It now works, and treats circular
  polarization the same way the imager does. (#251)
- `Obsdata.deblur` overwrote the second polarization product (Q or LL) with the third, and left
  the third (U or RL) unscaled. (#249)
- `gmst_to_utc`, used by `Obsdata.switch_timetype`, was off by up to about 4 minutes over a day.
  `switch_timetype` now also warns when UTC data span more than one sidereal day, which GMST
  can't represent. (#251)
- `Obsdata.tlist` and `bllist` returned a 2-D array when all groups had the same length, which
  broke `bispectra` and the other closure functions on such data. (#266)
- `Obsdata.reorder_baselines`, which runs whenever an `Obsdata` is made, silently dropped rows
  that shared a time and baseline, such as separate channels. It still keeps only one, but now
  warns. Conjugate pairs are merged silently, as before. (#267)
- `load_uvfits` ignored `force_singlepol='LL'` and `'RR'`. (#339)
- `observe` with `jones=False` (the default) computed the LL thermal noise from the first
  station's right-hand SEFD. (49ef1e1)
- Calibration tables: `Caltable.copy` shared data with the original, `make_caltable` mixed up
  gains when the numbers of sites and times differ, `scan_avg` always raised `TypeError`,
  single-row gain files failed to load, `merge` shared arrays with its inputs, and `plot_gains`
  mixed times and gains in its default axis ranges. (#276, #331, #339)
- `self_cal` and `network_cal` with `processes > 0` could fail when returning the calibrated
  data. (#276)

#### Images, plots and other modules

- `Image.evpa()` was off by a factor of 2 for circular-basis images, and
  `Image.grad(gradtype='x')` returned the gradient magnitude. (#263)
- `Image.contour()` failed on matplotlib 3.10. Polarization ticks in `Image.display` didn't show
  correctly in some PDF readers. (#277, f95fa8f)
- The summary sheets: `imgsum_pol` showed the `m` chi-squared in place of the `pvis` one, and
  `imgsum` and `imgsum_pol` wrote the PDF to the working folder instead of `outdir`. (#345)
- `eh.vex.Vex` failed after `pip install ehtim`, because the site table it reads wasn't
  installed. (#344)
- `Array.add_satellite_tle` always raised `NameError`, and a space site without an ephemeris now
  gives a clear error. (#280, #284)
- `Scatter_Movie` failed on a list of images. (#339)
- Rectangular images (`xdim != ydim`) now work in `dynamical_imaging`, the scattering module
  `stochastic_optics` and `starwarps`. (#255, #256, #257)
- With NumPy 2, or SciPy 1.14 or newer, 1.3.2 failed in model images and visibilities
  (`Model.make_image`, `Model.sample_uv`), `Model.add_mring` and its variants, saving a `Movie`
  to HDF5, REX ring profiles, `patchPrior`, and `stochastic_optics.MakeEpsilonScreenFromList`.
  These all work now. (#256, #271, #344)

### Removed

- The `fast` transform: the 26 `*_fft` chi-squared functions in `ehtim.imaging.imager_utils`,
  `Image.cached_fft`, the gridding helpers in `ehtim.observing.obs_helpers` (`GridderInfo`,
  `SamplerInfo`, `ImInfo`, `gridder`, `sampler`, `conv_func_*`, `fft_imvec`,
  `make_gridder_and_sampler_info`, `power_of_two`), and `const_def.GRIDDER_CONV_FUNC_DEFAULT`
  and `FFT_INTERP_DEFAULT`. (#350)
- pyNFFT support. (#253)
- The closure tables cached on `Obsdata` (`obs.amp`, `bispec`, `cphase`, `cphase_diag`, `camp`,
  `logcamp`, `logcamp_diag`), the methods that filled them (`add_amp`, `add_bispec`,
  `add_cphase`, `add_cphase_diag`, `add_camp`, `add_logcamp`, `add_logcamp_diag`, `add_all`),
  the `force_recompute` arguments, and `copy_closure_tables` in `self_cal` and
  `Caltable.applycal`. Use `obs.bispectra()`, `obs.c_phases()`, `obs.c_amplitudes()` or
  `obs.unpack()` instead. (#246)
- The `s*` regularizer functions, such as `sgs`, `stv`, `ssimple`, `stv_pol` and `tv_spec`. Use
  the `reg_*` and `reggrad_*` functions, which return the penalty with the opposite sign. (#258)
- `Imager.set_embed`, `Imager.chisq_transform` and `Imager.chisq_offset_gradient`. The helpers
  `make_initarr`, `pack_imarr`, `transform_gradients`, `transform_imarr_inverse` and
  `physical_grad_slots` moved from `ehtim.imager` to `ehtim.imaging.imager_backend`. (#224, #231,
  #232)
- `Obsdata.reorder_baselines_trial_speedups`. (#267, #314)
- Names that leaked into the top-level `ehtim` namespace, such as `eh.np`, `eh.plt`, `eh.MAXIT`
  and `eh.STOP`. (#291)

### Known issues

- Loading circular-feed data, or switching an observation between Stokes and circular, prints a
  `MixedPolConventionWarning` once per session. It is harmless for circular feeds.
- Mixed polarization isn't supported yet. Linear-feed uvfits files raise `NotImplementedError`,
  and `Caltable.applycal` corrects gains only, not the D-terms in a caltable's D-term table (it
  warns when there are any).
- The JAX path doesn't support the `cphase_diag`, `logcamp_diag` and `logamp` data terms.
  Frequency sharding supports only `ttype='direct'` with `vis` and `amp` terms and the same number
  of visibilities in every channel. `run_survey_gpu` takes a single observation.
- Sharded runs with `ttype='nfft'` can hang in the CUDA driver while it creates cuFFT plans.
  `'optax-lbfgs-bt'` makes this much less likely, and `make_image` warns
  (`ShardedLineSearchWarning`) if you use `'optax-lbfgs'`.
- On a CPU, `run_survey_gpu` with `ttype='nfft'` can run slower than it should, because finufft
  gets one thread count for the whole batch. Set `nfft_nthreads` to the number of cores.
- `naturalPrior.mat`, the default patch model for `patchPrior`, isn't in the wheel; after
  `pip install ehtim`, `patchPrior` raises an error with a download link. 1.3.2 didn't ship it
  either.
- `leakage_cal_new` didn't recover D-terms added with `observe(jones=True)` in our tests. 1.3.2
  behaves the same.
- Some older scripts in `examples/`, and two of the installed scripts, were already broken in
  1.3.2 and still are.

## v1.3 (2026-05-13)

### Bug fixes

- `stv_pol_grad` factor-of-2 + neighbour-roll (#240). Urgent fix to the polarimetric total-variation (`ptv`) gradient; released as v1.3.
