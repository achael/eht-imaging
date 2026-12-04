"""Tests for GPU parameter surveys (ehtim.imaging.survey_gpu).

The survey objective must equal the fixed-weight objective at matching weights, a vmapped batch
must equal running each grid point on its own, and the prior-FWHM / systematic-noise outer axes
must broadcast over the scalar sub-grid and restore the imager. Runnable on CPU (no GPU needed)
-- the vmap over the hyperparameter grid is the thing under test.
"""
import warnings

import numpy as np
import pytest

import ehtim as eh

pytestmark = pytest.mark.jax

jax = pytest.importorskip("jax")
pytest.importorskip("optax")


def _has_gpu():
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


requires_gpu = pytest.mark.skipif(not _has_gpu(), reason="no CUDA GPU available")


def _imager(obs, gauss_im, prior, ttype="direct"):
    return eh.imager.Imager(obs, prior, prior_im=prior, flux=gauss_im.total_flux(),
                            data_term={"vis": 1}, reg_term={"simple": 1, "tv": 1},
                            ttype=ttype, maxit=20, epsilon_tv=1e-10)


def test_survey_objective_matches_fixed_weights(obs_direct, gauss_im, gauss_prior):
    from ehtim.imaging.imager_backend import make_survey_value_and_grad, make_value_and_grad_jax
    imgr = _imager(obs_direct, gauss_im, gauss_prior)
    imgr.init_imager()
    head = (imgr._init_arr, imgr._config, imgr._which_solve, imgr._data_tuples,
            imgr._logfreqratio_list, len(imgr.obslist_next))
    tail = (imgr._prior_arr, imgr.norm_reg, imgr._regparams(), imgr._embed_mask)
    x = np.asarray(imgr._init_vec, float) + 0.05 * np.random.default_rng(0).standard_normal(
        imgr._init_vec.size)

    vgf, _, to = make_value_and_grad_jax(*head, imgr.dat_term_next, imgr.reg_term_next, *tail)
    v0, g0 = jax.jit(vgf)(to(x))

    vgs, _, put, _ = make_survey_value_and_grad(*head, *tail)
    hp = {"dat_term": dict(imgr.dat_term_next), "reg_term": dict(imgr.reg_term_next), "reg_params": {}}
    v1, g1 = jax.jit(lambda z: vgs(z, hp))(put(x))

    assert np.allclose(float(v0), float(v1), rtol=1e-9)
    assert np.allclose(np.asarray(g0), np.asarray(g1), rtol=1e-9)


@pytest.mark.gpu
@requires_gpu
def test_survey_device_cpu_runs_on_the_cpu(obs_direct, gauss_im, gauss_prior):
    """With a GPU present, device=cpu gives exactly the run made with the CPU as jax's default device."""
    from ehtim.imaging.survey_gpu import run_survey_gpu
    cpu = jax.devices("cpu")[0]
    grid = {"tv": np.array([10.0, 30.0])}
    on_cpu = run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior), weight_grid=grid,
                            maxit=20, device=cpu)[0]
    with jax.default_device(cpu):
        reference = run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior), weight_grid=grid,
                                   maxit=20)[0]
    np.testing.assert_array_equal(on_cpu, reference)


def test_survey_list_x0_with_device(obs_direct, gauss_im, gauss_prior):
    """A start vector given as a list, with a device set, gives the same images as an array."""
    from ehtim.imaging.survey_gpu import run_survey_gpu
    cpu = jax.devices("cpu")[0]
    imgr = _imager(obs_direct, gauss_im, gauss_prior)
    imgr.init_imager()
    x0 = np.asarray(imgr._init_vec, float)
    grid = {"tv": np.array([1.0, 10.0])}
    from_list = run_survey_gpu(imgr, weight_grid=grid, maxit=5, x0=x0.tolist(), device=cpu)[0]
    from_array = run_survey_gpu(imgr, weight_grid=grid, maxit=5, x0=x0, device=cpu)[0]
    np.testing.assert_array_equal(from_list, from_array)


def test_survey_runs_and_shapes(obs_direct, gauss_im, gauss_prior):
    from ehtim.imaging.survey_gpu import run_survey_gpu
    grid = {"tv": np.array([1.0, 10.0]), "simple": np.array([1.0, 5.0])}
    images, objval, rec, chis = run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior),
                                               weight_grid=grid, maxit=10)
    assert images.shape[0] == 4 and objval.shape == (4,)
    assert np.all(np.isfinite(images)) and np.all(np.isfinite(objval))
    assert rec["tv"].shape == (4,) and rec["simple"].shape == (4,)
    assert chis["vis"].shape == (4,) and np.all(chis["vis"] > 0)


def test_survey_grid_changes_the_reconstruction(obs_direct, gauss_im, gauss_prior):
    """Each swept weight must change the reconstruction."""
    from ehtim.imaging.survey_gpu import run_survey_gpu
    tvs, simples = np.array([1.0, 100.0]), np.array([1.0, 50.0])
    images, _, rec, _ = run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior),
                                       weight_grid={"tv": tvs, "simple": simples}, maxit=20)
    np.testing.assert_allclose(np.sort(np.unique(rec["tv"])), tvs)
    np.testing.assert_allclose(np.sort(np.unique(rec["simple"])), simples)

    # Rows 0 and 1 differ only in simple; rows 0 and 2 differ only in tv
    for a, b, label in ((0, 1, "simple"), (0, 2, "tv")):
        spread = np.max(np.abs(images[a] - images[b])) / np.max(np.abs(images[0]))
        assert spread > 1e-3, f"{label} did not change the image (max rel diff {spread:.2e})"


def test_survey_batch_matches_single(obs_direct, gauss_im, gauss_prior):
    from ehtim.imaging.survey_gpu import run_survey_gpu
    tvs = np.array([1.0, 50.0])
    imgs, objs, _, _ = run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior),
                            weight_grid={"tv": tvs}, maxit=15)
    for b, tv in enumerate(tvs):
        i1, o1, _, _ = run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior),
                            weight_grid={"tv": np.array([tv])}, maxit=15)
        assert np.allclose(imgs[b], i1[0], rtol=1e-6, atol=1e-8)
        assert np.allclose(objs[b], o1[0], rtol=1e-6)


def _survey_in_both_precisions(obs, gauss_im, gauss_prior, ttype, device=None):
    """Survey images in float64 and float32, their relative difference, and the float32 run's warnings."""
    from ehtim.imaging.survey_gpu import run_survey_gpu
    grid = {"tv": np.array([10.0, 30.0])}   # well regularized, so both precisions should agree closely

    def run():
        return run_survey_gpu(_imager(obs, gauss_im, gauss_prior, ttype), weight_grid=grid,
                              maxit=20, device=device)[0]

    im64 = run()
    jax.config.update("jax_enable_x64", False)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            im32 = run()
    finally:
        jax.config.update("jax_enable_x64", True)
    rel = np.linalg.norm(im32 - im64, axis=1) / np.linalg.norm(im64, axis=1)
    return im32, rel, caught


@pytest.mark.parametrize("ttype", ["direct", "nfft"])
def test_survey_float32(ttype, obs_direct, obs_nfft, gauss_im, gauss_prior):
    """With jax's 64-bit mode off, the survey runs in float32 without x64 warnings and matches float64."""
    obs = obs_direct if ttype == "direct" else obs_nfft
    im32, rel, caught = _survey_in_both_precisions(obs, gauss_im, gauss_prior, ttype)
    assert not [str(w.message) for w in caught if "x64" in str(w.message)]
    assert im32.dtype == np.float32
    assert np.all(rel < 1e-2), f"float32 and float64 images differ by {rel}"


@pytest.mark.gpu
@requires_gpu
def test_survey_float32_on_gpu_is_not_tf32(obs_direct, gauss_im, gauss_prior):
    """A float32 direct survey on the GPU stays close to float64, which TF32 matrix products would not."""
    _, rel, _ = _survey_in_both_precisions(obs_direct, gauss_im, gauss_prior, "direct",
                                           device=jax.devices("gpu")[0])
    assert np.all(rel < 2e-3), f"float32 and float64 images differ by {rel}"


@pytest.mark.parametrize("ttype", ["direct", "nfft"])
def test_survey_float32_x0_in_64bit_mode(ttype, obs_direct, obs_nfft, gauss_im, gauss_prior):
    """In 64-bit mode a float32 x0 gives the same float64 images as its float64 copy."""
    from ehtim.imaging.survey_gpu import run_survey_gpu
    obs = obs_direct if ttype == "direct" else obs_nfft
    imgr = _imager(obs, gauss_im, gauss_prior, ttype)
    imgr.init_imager()
    x32 = np.asarray(imgr._init_vec, np.float32)
    grid = {"tv": np.array([10.0, 30.0])}
    from_32 = run_survey_gpu(imgr, weight_grid=grid, maxit=5, x0=x32)[0]
    from_64 = run_survey_gpu(imgr, weight_grid=grid, maxit=5, x0=x32.astype(np.float64))[0]
    assert from_32.dtype == np.float64
    # jax-finufft 1.4's adjoint can change the last bits between runs; float32 would be off by ~1e-7
    np.testing.assert_allclose(from_32, from_64, rtol=1e-10, atol=1e-12 * np.abs(from_64).max())


def test_survey_rejects_terms_the_imager_does_not_use(obs_direct, gauss_im, gauss_prior):
    """A weight_grid key that isn't one of the Imager's terms raises instead of being ignored."""
    from ehtim.imaging.survey_gpu import run_survey_gpu
    with pytest.raises(ValueError, match=r"got \['l1'\]"):
        run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior), weight_grid={"l1": [1.0, 10.0]})


def test_survey_prior_fwhm_outer_axis(obs_direct, gauss_im, gauss_prior):
    from ehtim.imaging.survey_gpu import run_survey_gpu
    imgr = _imager(obs_direct, gauss_im, gauss_prior)
    imgr.init_imager()
    # Use the same start for every row, since prior_fwhm also changes init_next
    x0 = np.asarray(imgr._init_vec, float)
    images, objval, rec, chis = run_survey_gpu(imgr, weight_grid={"tv": np.array([1.0, 10.0])},
                                               prior_fwhm=[40.0, 60.0], maxit=8, x0=x0)
    assert images.shape[0] == 4 and objval.shape == (4,)
    assert rec["tv"].shape == (4,) and set(np.unique(rec["prior_fwhm"])) == {40.0, 60.0}
    assert chis["vis"].shape == (4,) and np.all(np.isfinite(images))

    # Rows 0 and 2 have the same tv weight and prior fwhm 40 and 60
    spread = np.max(np.abs(images[0] - images[2])) / np.max(np.abs(images[0]))
    assert spread > 1e-6, f"prior_fwhm 40 and 60 gave the same image (max rel diff {spread:.2e})"


def test_survey_sys_noise_outer_axis_and_restore(obs_direct, gauss_im, gauss_prior):
    from ehtim.imaging.survey_gpu import run_survey_gpu
    imgr = _imager(obs_direct, gauss_im, gauss_prior)
    base_prior, base_init = imgr.prior_next, imgr.init_next
    base_obs = list(imgr.obslist_next)
    imgr.init_imager()
    base_sigma = np.array(imgr._data_tuples["vis"][1], copy=True)
    images, objval, rec, _ = run_survey_gpu(imgr, weight_grid={"tv": np.array([1.0])},
                                            sys_noise=[0.0, 0.05], maxit=8)
    assert images.shape[0] == 2 and set(np.unique(rec["sys_noise"])) == {0.0, 0.05}
    # The survey must restore all three settings
    assert imgr.prior_next is base_prior
    assert imgr.init_next is base_init
    assert imgr.obslist_next == base_obs

    # The cached sigmas must be restored too, not just the settings
    imgr.init_imager()
    np.testing.assert_allclose(imgr._data_tuples["vis"][1], base_sigma, rtol=1e-12)

    # sys_noise inflates the errors, so the two rows must differ
    spread = np.max(np.abs(images[0] - images[1])) / np.max(np.abs(images[0]))
    assert spread > 1e-6, f"sys_noise made no difference (max rel diff {spread:.2e})"


# ---------------------------------------------------------------------------
# L-BFGS history size (maxcor_lbfgs)
# ---------------------------------------------------------------------------


def _spy_on_optdict(monkeypatch):
    """Record the options that survey_gpu passes to resolve_optax."""
    from ehtim.imaging import survey_gpu
    seen = {}
    real = survey_gpu.resolve_optax

    def spy(optimizer, optdict):
        seen.update(optdict)
        return real(optimizer, optdict)

    monkeypatch.setattr(survey_gpu, "resolve_optax", spy)
    return seen


def test_survey_lbfgs_history_defaults_to_the_module_constant(
        obs_direct, gauss_im, gauss_prior, monkeypatch):
    from ehtim.imaging.survey_gpu import NHIST, run_survey_gpu
    seen = _spy_on_optdict(monkeypatch)
    run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior),
                   weight_grid={"tv": np.array([1.0])}, maxit=3)
    assert seen["maxcor"] == NHIST


def test_survey_lbfgs_history_is_tunable(obs_direct, gauss_im, gauss_prior, monkeypatch):
    # A smaller history uses less memory per grid point
    from ehtim.imaging.survey_gpu import run_survey_gpu
    seen = _spy_on_optdict(monkeypatch)
    run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior),
                   weight_grid={"tv": np.array([1.0])}, maxit=3, maxcor_lbfgs=7)
    assert seen["maxcor"] == 7


def test_survey_passes_maxcor_lbfgs_to_the_optimizer(obs_direct, gauss_im, gauss_prior, monkeypatch):
    # maxcor_lbfgs must reach resolve_optax through _inner_survey
    import ehtim.imaging.survey_gpu as sg
    seen, real = [], sg.resolve_optax

    def spy(optimizer, optdict):
        seen.append(optdict["maxcor"])
        return real(optimizer, optdict)

    monkeypatch.setattr(sg, "resolve_optax", spy)
    sg.run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior),
                      weight_grid={"tv": np.array([1.0])}, maxit=2, maxcor_lbfgs=7)
    assert seen == [7]


@pytest.mark.parametrize("name", ["optax-lbfgs", "optax-lbfgs-bt"])
def test_survey_maxcor_sizes_the_optimizer_state(name):
    # Go through resolve_optax, which maps maxcor to optax's memory_size
    pytest.importorskip("optax")
    import jax.numpy as jnp

    from ehtim.imaging.optimizers import resolve_optax
    from ehtim.imaging.survey_gpu import MAXLS

    def state_bytes(m):
        gt, _ = resolve_optax(name, {"maxiter": 1, "maxcor": m, "maxls": MAXLS})
        st = gt.init(jnp.zeros(4096, dtype=jnp.float64))
        return sum(np.asarray(x).nbytes for x in jax.tree_util.tree_leaves(st))

    # The L-BFGS state holds about 2m+3 vectors, so m=50 must use over 4 times the memory of m=5
    small, large = state_bytes(5), state_bytes(50)
    assert large > 4 * small, (
        f"maxcor should size the state through resolve_optax: "
        f"5 -> {small} B, 50 -> {large} B")


def test_survey_smaller_history_still_reconstructs(obs_direct, gauss_im, flat_prior,
                                                   recovery_floors):
    # A short history converges more slowly, but from a flat start it must still find the source
    from ehtim.imaging.survey_gpu import run_survey_gpu
    imgs, objs, _, chis = run_survey_gpu(_imager(obs_direct, gauss_im, flat_prior),
                                         weight_grid={"tv": np.array([1.0, 10.0])},
                                         maxit=200, maxcor_lbfgs=5)
    assert imgs.shape[0] == 2
    assert np.all(np.isfinite(imgs)) and np.all(np.isfinite(objs))
    assert np.all(chis["vis"] > 0)
    truth = gauss_im.imvec
    for b in range(imgs.shape[0]):
        a, t = imgs[b] - imgs[b].mean(), truth - truth.mean()
        nx = float(np.sum(a * t) / np.sqrt(np.sum(a * a) * np.sum(t * t)))
        assert nx > recovery_floors.floor, f"grid point {b}: nxcorr {nx:.3f} against the source"


@pytest.mark.parametrize("bad", [0, -1, 7.9, None])
def test_survey_rejects_a_nonsense_maxcor_lbfgs(obs_direct, gauss_im, gauss_prior, bad):
    # Bad values must raise before the survey changes any imager settings
    from ehtim.imaging.survey_gpu import run_survey_gpu
    with pytest.raises((ValueError, TypeError)):
        run_survey_gpu(_imager(obs_direct, gauss_im, gauss_prior),
                       weight_grid={"tv": np.array([1.0])}, maxit=3, maxcor_lbfgs=bad)
