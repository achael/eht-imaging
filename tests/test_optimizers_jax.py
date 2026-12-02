"""Tests for the modular optimizer layer (ehtim.imaging.optimizers).

Covers: classify_optimizer routing; the scipy default is unchanged (the dispatcher's
scipy path reproduces a direct scipy.optimize.minimize call bit-for-bit); the on-device
value_and_grad matches the host make_objective_jax; optax-lbfgs and a custom optax
GradientTransformation recover the source; and a user callable plugs in via the escape
hatch. optax-running tests are marked slow.
"""
import numpy as np
import pytest
import scipy.optimize

import ehtim as eh
from ehtim.imager import MAXLS, NHIST
from ehtim.imaging.imager_backend import make_objective_jax, make_value_and_grad_jax
from ehtim.imaging.optimizers import classify_optimizer, run_optimizer

pytestmark = pytest.mark.jax

optax = pytest.importorskip("optax")

VALUE_RTOL = 1e-9
GRAD_RTOL = 1e-9
EPSILON_TV = 1e-10
RNG_SEED = 4
PERTURB = 0.10


def _nxcorr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / d) if d > 0 else 0.0


@pytest.fixture(scope="module")
def make_opt_imager(obs_direct, gauss_im, flat_prior):
    """Factory: a fresh Stokes-I imager per call (make_image mutates the imager).

    Both the start and the prior are flat, so the image has to come from the data.
    """
    def build(maxit=100):
        return eh.imager.Imager(
            obs_direct, flat_prior, prior_im=flat_prior, flux=gauss_im.total_flux(),
            data_term={"vis": 1}, reg_term={"simple": 1, "tv": 1},
            ttype="direct", pol="I", maxit=maxit, epsilon_tv=EPSILON_TV)
    return build


def _perturbed_x0(imgr):
    rng = np.random.default_rng(RNG_SEED)
    base = np.asarray(imgr._init_vec, dtype=np.float64)
    return base + PERTURB * rng.standard_normal(base.size)


def _backend_args(imgr):
    return (imgr._init_arr, imgr._config, imgr._which_solve, imgr._data_tuples,
            imgr._logfreqratio_list, len(imgr.obslist_next), imgr.dat_term_next,
            imgr.reg_term_next, imgr._prior_arr, imgr.norm_reg, imgr._regparams(),
            imgr._embed_mask)


# ============================== dispatch ==============================
def test_classify_optimizer():
    assert classify_optimizer(None) == "scipy"
    assert classify_optimizer("lbfgs") == "scipy"
    assert classify_optimizer("scipy-lbfgs") == "scipy"
    assert classify_optimizer("adam") == "optax"
    assert classify_optimizer("optax-lbfgs") == "optax"
    assert classify_optimizer(optax.adam(1e-2)) == "optax"
    assert classify_optimizer(lambda *a, **k: None) == "callable"
    with pytest.raises(ValueError):
        classify_optimizer("not-an-optimizer")


def test_device_vg_matches_host(make_opt_imager):
    # The device and host jax objectives must agree, and match the numpy objfunc and objgrad
    imgr = make_opt_imager()
    imgr.check_params()
    imgr.check_limits()
    imgr.init_imager()
    fun = make_objective_jax(*_backend_args(imgr))
    vg, _loss, to_device = make_value_and_grad_jax(*_backend_args(imgr))
    x = _perturbed_x0(imgr)
    v_host, g_host = fun(x)
    val, grad = vg(to_device(x))
    assert np.allclose(float(val), v_host, rtol=VALUE_RTOL)
    assert np.allclose(np.asarray(grad), g_host, rtol=GRAD_RTOL)

    assert np.allclose(v_host, float(imgr.objfunc(x)), rtol=VALUE_RTOL)
    assert np.allclose(g_host, np.asarray(imgr.objgrad(x)), rtol=GRAD_RTOL)


# ============================== scipy path (default unchanged) ==============================
@pytest.mark.slow
def test_scipy_lane_matches_direct_scipy(make_opt_imager):
    # the dispatcher's default path is a bit-for-bit pass-through to scipy L-BFGS-B
    imgr = make_opt_imager()
    imgr.check_params()
    imgr.check_limits()
    imgr.init_imager()
    optdict = {"maxiter": imgr.maxit_next, "ftol": imgr.stop_next, "gtol": imgr.stop_next,
               "maxcor": NHIST, "maxls": MAXLS}
    x0 = imgr._init_vec
    res_dispatch = run_optimizer(None, lambda: (imgr.objfunc, imgr.objgrad),
                                 x0=x0, optdict=optdict, callback=None)
    res_direct = scipy.optimize.minimize(imgr.objfunc, x0, method="L-BFGS-B",
                                         jac=imgr.objgrad, options=optdict)
    np.testing.assert_array_equal(res_dispatch.x, res_direct.x)


@pytest.mark.slow
def test_default_recovers(make_opt_imager, gauss_im, recovery_floors):
    out = make_opt_imager().make_image(show_updates=False)
    assert _nxcorr(out.imvec, gauss_im.imvec) > recovery_floors.floor


# ============================== optax + custom optimizers ==============================
@pytest.mark.slow
def test_optax_lbfgs_recovers(make_opt_imager, gauss_im, recovery_floors):
    out = make_opt_imager().make_image(optimizer="optax-lbfgs", show_updates=False)
    assert _nxcorr(out.imvec, gauss_im.imvec) > recovery_floors.floor


@pytest.mark.slow
def test_custom_gradient_transformation_recovers(make_opt_imager, gauss_im, recovery_floors):
    # any optax GradientTransformation works through the optax path; adam is first-order, so
    # it gets a lower floor
    out = make_opt_imager().make_image(optimizer=optax.adam(3e-2), show_updates=False)
    assert _nxcorr(out.imvec, gauss_im.imvec) > recovery_floors.first_order


@pytest.mark.slow
def test_custom_callable_recovers(make_opt_imager, gauss_im, recovery_floors):
    # the escape hatch: a user callable receives a host value_and_grad and returns
    # anything with .x / .fun. Here it plugs scipy CG.
    def my_optimizer(value_and_grad, x0, *, maxiter, tol, callback=None):
        return scipy.optimize.minimize(value_and_grad, x0, method="CG", jac=True,
                                       options={"maxiter": maxiter}, callback=callback)

    out = make_opt_imager().make_image(optimizer=my_optimizer, show_updates=False)
    assert _nxcorr(out.imvec, gauss_im.imvec) > recovery_floors.floor


def test_recovery_tests_start_from_an_uninformative_image(flat_prior, gauss_im, recovery_floors):
    """The recovery tests must start from an image with none of the source's structure.

    Checked on the fixture, since scipy takes a step even with maxit=0.
    """
    # A flat image has zero variance, so _nxcorr returns 0
    start = _nxcorr(flat_prior.imvec, gauss_im.imvec)
    assert start < recovery_floors.no_op_ceiling, (
        f"the starting image scores {start:.3f} against the truth, so the recovery floors "
        "above no longer measure the reconstruction")


def test_unknown_optimizer_raises(make_opt_imager):
    with pytest.raises(ValueError):
        make_opt_imager().make_image(optimizer="not-an-optimizer", show_updates=False)


# ============================== what the optax path reports ==============================
# Check the OptimizeResult returned by the optax driver, using small toy objectives.
OPTDICT = {"maxiter": 1, "ftol": 1e-12, "gtol": 1e-12, "maxcor": NHIST, "maxls": MAXLS}


def _toy_builder(loss_fn):
    """Return a `build_loss` callable for the optax path from a jax scalar function."""
    import jax
    import jax.numpy as jnp

    def build(device):
        return jax.value_and_grad(loss_fn), loss_fn, jnp.asarray, None
    return build


def test_result_fun_is_the_objective_at_the_returned_x():
    # `res.fun` must be the objective at `res.x`, not at the previous iterate
    import jax.numpy as jnp

    def loss(x):
        return jnp.sum((x - 3.0) ** 2)

    x0 = np.array([0.0, 0.0, 0.0])
    res = run_optimizer("adam", _toy_builder(loss), x0=x0, optdict=OPTDICT)
    assert res.fun == pytest.approx(float(loss(jnp.asarray(res.x))), rel=1e-9)


def _quadratic():
    import jax.numpy as jnp

    def loss(x):
        return jnp.sum((x - 3.0) ** 2)
    return loss


def _single_where():
    """Return a loss whose value is finite but whose gradient is NaN for negative x."""
    import jax.numpy as jnp

    def loss(x):
        return jnp.sum(jnp.where(x > 0, jnp.sqrt(x), 0.0))
    return loss


def test_maxiter_truncation_is_not_reported_as_success():
    # Running out of iterations gives success=False and status=1, as in scipy
    x0 = np.array([0.0, 0.0, 0.0])
    res = run_optimizer("adam", _toy_builder(_quadratic()), x0=x0, optdict=OPTDICT)
    assert res.nit == 1
    assert res.success is False
    assert res.status == 1


def test_converged_run_reports_success():
    # SGD with lr=0.5 reaches the optimum in one step, so the run counts as converged
    res = run_optimizer(optax.sgd(0.5), _toy_builder(_quadratic()),
                        x0=np.array([0.0, 0.0]), optdict=OPTDICT)
    assert res.success is True
    assert res.status == 0
    assert res.fun == pytest.approx(0.0, abs=1e-12)


def test_gradient_stop_before_the_last_step_is_reported_as_convergence():
    # Momentum can pass the gradient test and then step away from the optimum; the run
    # still stopped on gtol
    import jax.numpy as jnp

    def loss(x):
        return jnp.sum(jnp.array([1.0, 25.0]) * (x - 3.0) ** 2)

    optdict = {**OPTDICT, "maxiter": 5000, "gtol": 1e-4}
    res = run_optimizer(optax.sgd(0.01, momentum=0.9), _toy_builder(loss), x0=np.zeros(2),
                        optdict=optdict)
    assert res.nit < optdict["maxiter"]
    assert res.success is True
    assert res.status == 0


def test_restart_does_not_stop_on_its_first_small_steps():
    # After a restart L-BFGS can take a few very short steps; with a large constant in the
    # objective, one short step must not end the run
    import jax.numpy as jnp

    rng = np.random.default_rng(0)
    a = rng.normal(size=2000)
    lam = jnp.asarray(np.logspace(-4, 2, 2000))

    def loss(x):
        return 517.0 + 0.5 * jnp.sum(lam * (x - a) ** 2)

    optdict = {"maxiter": 500, "ftol": 1e-8, "gtol": 1e-8, "maxcor": NHIST, "maxls": MAXLS}
    x = np.zeros(2000)
    for _ in range(2):
        x = run_optimizer("optax-lbfgs", _toy_builder(loss), x0=x, optdict=optdict).x
    gap = float(loss(jnp.asarray(x))) - 517.0
    res = run_optimizer("optax-lbfgs", _toy_builder(loss), x0=x, optdict=optdict)
    assert res.fun - 517.0 < 0.8 * gap


def test_zero_iterations_is_not_reported_as_success():
    res = run_optimizer("adam", _toy_builder(_quadratic()), x0=np.array([0.0, 0.0]),
                        optdict={**OPTDICT, "maxiter": 0})
    assert res.nit == 0
    assert res.success is False
    assert res.status == 1


def test_nonfinite_gradient_is_reported_as_failure():
    # sqrt of a negative number gives NaN in both the value and the gradient
    import jax.numpy as jnp

    def loss(x):
        return jnp.sum(jnp.sqrt(x))

    res = run_optimizer("adam", _toy_builder(loss), x0=np.array([-1.0, -1.0]), optdict=OPTDICT)
    assert res.success is False
    assert res.status == 2
    assert not np.isfinite(res.fun)


def test_nonfinite_gradient_behind_a_finite_value_is_reported_as_failure():
    # Finite value with a NaN gradient, as produced by a single `jnp.where`
    res = run_optimizer("adam", _toy_builder(_single_where()), x0=np.array([-1.0, -1.0]),
                        optdict={**OPTDICT, "maxiter": 0})
    assert res.success is False
    assert res.status == 2
    assert np.isfinite(res.fun)


def test_make_image_warns_when_the_optimizer_returns_a_non_finite_image(make_opt_imager,
                                                                       monkeypatch):
    # make_image must warn on a NaN image, since it otherwise only prints the result
    import ehtim.imager as imager_mod

    def nan_result(*a, **kw):
        n = np.asarray(kw["x0"]).size
        return scipy.optimize.OptimizeResult(
            x=np.full(n, np.nan), fun=np.nan, nit=1, njev=1, success=False, status=2,
            message="ABNORMAL: NON-FINITE OBJECTIVE OR GRADIENT")

    monkeypatch.setattr(imager_mod, "run_optimizer", nan_result)
    with pytest.warns(RuntimeWarning, match="non-finite"):
        make_opt_imager().make_image(show_updates=False)


def test_nonfinite_value_behind_a_finite_gradient_is_reported_as_failure():
    # NaN value with a finite gradient
    import jax.numpy as jnp

    def loss(x):
        return jnp.sum(x ** 2) + jnp.asarray(jnp.nan)

    res = run_optimizer("adam", _toy_builder(loss), x0=np.array([1.0, 1.0]),
                        optdict={**OPTDICT, "maxiter": 0})
    assert res.success is False
    assert res.status == 2
    assert not np.isfinite(res.fun)
