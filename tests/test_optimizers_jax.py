"""Tests for ehtim.imaging.optimizers.

Covers the optimizer names and the backend each one picks; the scipy methods, and that
the default gives exactly the result of calling scipy's L-BFGS-B directly; the jax
objectives, which must match the numpy one; image recovery with optax-lbfgs, a registered
optax optimizer and a user function; and how the optax loop reports why it stopped.
Tests that use jax or optax are marked jax, and the slowest are marked slow.
"""
import warnings

import numpy as np
import pytest
import scipy.optimize

import ehtim as eh
from ehtim.imager import MAXLS, NHIST
from ehtim.imaging.imager_backend import make_objective_jax, make_value_and_grad_jax
from ehtim.imaging.optimizers import (
    _SCIPY_METHOD_OPTS,
    classify_optimizer,
    run_optimizer,
)

# Most tests here need only scipy, so the jax mark goes on each test that uses jax or optax
# and -m "not jax" still runs the rest. The file as a whole still needs optax installed.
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


@pytest.fixture
def register_for_test():
    """Register optimizers for one test and remove them afterwards."""
    from ehtim.imaging.optimizers import _BACKENDS, register_optimizer
    added = []

    def register(name, backend):
        register_optimizer(name, backend)
        added.append(name.lower())
        return name

    yield register
    for name in added:
        _BACKENDS.pop(name, None)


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
@pytest.mark.jax
def test_classify_optimizer():
    """Names, None and a user function map to their backend kind; an unknown name is refused."""
    assert classify_optimizer(None) == "scipy"
    assert classify_optimizer("lbfgs") == "scipy"
    assert classify_optimizer("scipy-lbfgs") == "scipy"
    assert classify_optimizer("adam") == "optax"
    assert classify_optimizer("optax-lbfgs") == "optax"
    assert classify_optimizer(lambda *a, **k: None) == "callable"
    with pytest.raises(ValueError):
        classify_optimizer("not-an-optimizer")


@pytest.mark.jax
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
# Each scipy optimizer name and the scipy method it runs
SCIPY_METHOD_CASES = [
    ("lbfgs", "L-BFGS-B"), ("l-bfgs-b", "L-BFGS-B"), ("scipy", "L-BFGS-B"),
    ("scipy-lbfgs", "L-BFGS-B"), ("cg", "CG"), ("newton-cg", "Newton-CG"), ("tnc", "TNC"),
]
SCIPY_METHOD_IDS = [c[0] for c in SCIPY_METHOD_CASES]


@pytest.mark.parametrize("name,method", SCIPY_METHOD_CASES, ids=SCIPY_METHOD_IDS)
def test_every_scipy_alias_maps_to_its_method(name, method):
    """Each scipy optimizer name selects its scipy method."""
    from ehtim.imaging.optimizers import resolve_backend
    assert classify_optimizer(name) == "scipy"
    assert resolve_backend(name).method == method


def test_a_new_optimizer_can_be_registered_without_editing_the_module():
    """A backend defined outside the module can be registered, then run by name."""
    from ehtim.imaging.optimizers import (
        _BACKENDS,
        OptimizerBackend,
        register_optimizer,
        resolve_backend,
    )

    class CountingBackend(OptimizerBackend):
        """Counts its calls and returns the starting point unchanged."""
        kind = "scipy"

        def __init__(self):
            self.calls = 0

        def run(self, build_loss, x0, optdict, callback, device):
            self.calls += 1
            return scipy.optimize.OptimizeResult(x=np.asarray(x0), fun=0.0, nit=0,
                                                 success=True, message="counted")

    backend = CountingBackend()
    register_optimizer("counting", backend)
    try:
        assert classify_optimizer("counting") == "scipy"
        assert resolve_backend("counting") is backend
        res = run_optimizer("counting", lambda: (None, None), x0=np.zeros(3),
                            optdict={"maxiter": 1, "gtol": 1e-6}, callback=None)
        assert backend.calls == 1 and res.message == "counted"
    finally:
        del _BACKENDS["counting"]


@pytest.mark.parametrize("name", ["LBFGS", "CG", "Newton-CG", "TNC"])
def test_optimizer_names_are_case_insensitive(name):
    """Built-in names resolve the same in any case."""
    from ehtim.imaging.optimizers import resolve_backend
    assert resolve_backend(name) is resolve_backend(name.lower())


def test_a_registered_name_is_also_case_insensitive():
    """A registered name resolves in any case."""
    from ehtim.imaging.optimizers import _BACKENDS, ScipyBackend, register_optimizer

    register_optimizer("MyCG", ScipyBackend("CG"))
    try:
        assert classify_optimizer("mycg") == "scipy"
        assert classify_optimizer("MYCG") == "scipy"
    finally:
        del _BACKENDS["mycg"]


def test_replacing_a_builtin_optimizer_warns():
    """Registering a name that is already taken warns."""
    from ehtim.imaging.optimizers import _BACKENDS, ScipyBackend, register_optimizer

    original = _BACKENDS["tnc"]
    try:
        with pytest.warns(UserWarning, match="replacing the registered"):
            register_optimizer("tnc", ScipyBackend("CG"))
    finally:
        _BACKENDS["tnc"] = original


def test_registering_a_non_backend_is_refused():
    """register_optimizer refuses anything that is not an OptimizerBackend."""
    from ehtim.imaging.optimizers import register_optimizer
    with pytest.raises(TypeError, match="OptimizerBackend"):
        register_optimizer("nonsense", lambda *a, **k: None)


def test_a_scipy_backend_refuses_an_unsupported_method():
    """ScipyBackend refuses a scipy method that is not offered, such as Powell."""
    from ehtim.imaging.optimizers import ScipyBackend
    with pytest.raises(ValueError, match="is not supported"):
        ScipyBackend("Powell")


def test_the_callback_is_forwarded_to_scipy(make_opt_imager):
    """scipy calls the callback each iteration; make_image uses it for its progress display."""
    imgr = make_opt_imager()
    imgr.check_params()
    imgr.check_limits()
    imgr.init_imager()
    seen = []
    optdict = {"maxiter": 3, "ftol": 1e-12, "gtol": 1e-12, "maxcor": NHIST, "maxls": MAXLS}
    run_optimizer("lbfgs", lambda: (imgr.objfunc, imgr.objgrad), x0=imgr._init_vec,
                  optdict=optdict, callback=lambda xk: seen.append(np.asarray(xk).copy()))
    assert seen and all(s.shape == np.shape(imgr._init_vec) for s in seen)


@pytest.mark.parametrize("name,method", [("bfgs", "BFGS"), ("slsqp", "SLSQP")])
def test_the_dense_scipy_methods_are_not_offered(name, method):
    """BFGS and SLSQP are refused: their N x N matrix grows with the square of the number of pixels."""
    from ehtim.imaging.optimizers import ScipyBackend
    with pytest.raises(ValueError, match="registered names are"):
        classify_optimizer(name)
    with pytest.raises(ValueError, match="is not supported"):
        ScipyBackend(method)


def test_an_unknown_name_lists_the_registered_ones():
    """The error for an unknown name lists the registered names."""
    with pytest.raises(ValueError, match="registered names are"):
        classify_optimizer("no-such-optimizer")


@pytest.mark.parametrize("optimizer,kind", [
    (None, "scipy"), ("cg", "scipy"), ("adam", "optax"),
    (lambda *a, **k: None, "callable"),
], ids=["default", "scipy-name", "optax-name", "user-callable"])
def test_each_kind_of_optimizer_resolves_to_its_backend(optimizer, kind):
    """None, a scipy name, an optax name and a user function each get a backend of the right kind."""
    from ehtim.imaging.optimizers import resolve_backend
    assert classify_optimizer(optimizer) == kind
    assert resolve_backend(optimizer).kind == kind


@pytest.mark.parametrize("name,method", SCIPY_METHOD_CASES, ids=SCIPY_METHOD_IDS)
def test_each_method_gets_only_options_it_reads(make_opt_imager, name, method):
    """No scipy method warns about an unknown option, so each gets only the options it reads."""
    from ehtim.imaging.optimizers import _scipy_options
    optdict = {"maxiter": 2, "ftol": 1e-6, "gtol": 1e-6, "maxcor": NHIST, "maxls": MAXLS}
    imgr = make_opt_imager()
    imgr.check_params()
    imgr.check_limits()
    imgr.init_imager()
    # Use "always": Python shows a warning once per location, so later methods would be missed
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scipy.optimize.minimize(imgr.objfunc, imgr._init_vec, method=method,
                                jac=imgr.objgrad,
                                options=_scipy_options(method, optdict))
    dropped = [str(w.message) for w in caught if "Unknown solver options" in str(w.message)]
    assert not dropped, f"{method} was given options it does not read: {dropped}"


def _toy_quadratic(x):
    """Sum of (x - 1)**2, smallest at x = 1."""
    return float(np.sum((x - 1.0) ** 2))


def _toy_quadratic_grad(x):
    """Gradient of `_toy_quadratic`."""
    return 2.0 * (np.asarray(x) - 1.0)


@pytest.mark.parametrize("method", sorted(_SCIPY_METHOD_OPTS))
def test_every_omitted_option_really_is_unknown_to_the_method(method):
    """Every option _SCIPY_METHOD_OPTS leaves out for a method is one that scipy warns about."""
    optdict = {"maxiter": 2, "ftol": 1e-6, "gtol": 1e-6, "maxcor": NHIST, "maxls": MAXLS}
    for key, value in optdict.items():
        if key in _SCIPY_METHOD_OPTS[method] or key in {"maxfun", "xtol"}:
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scipy.optimize.minimize(_toy_quadratic, np.ones(4), method=method,
                                    jac=_toy_quadratic_grad, options={key: value})
        assert any("Unknown solver options" in str(w.message) for w in caught), \
            f"{method} reads {key!r}, but _SCIPY_METHOD_OPTS drops it"


def test_tnc_gets_an_evaluation_cap_and_newton_cg_a_tolerance():
    """TNC gets maxiter as its evaluation limit, maxfun, and Newton-CG gets ftol as xtol."""
    from ehtim.imaging.optimizers import _scipy_options
    optdict = {"maxiter": 7, "ftol": 1e-5, "gtol": 1e-6, "maxcor": 50, "maxls": 40}
    assert _scipy_options("TNC", optdict)["maxfun"] == 7
    assert "maxiter" not in _scipy_options("TNC", optdict)
    assert _scipy_options("Newton-CG", optdict)["xtol"] == 1e-5
    assert _scipy_options("L-BFGS-B", optdict) == optdict


@pytest.mark.parametrize("name,method", SCIPY_METHOD_CASES, ids=SCIPY_METHOD_IDS)
def test_the_requested_method_reaches_scipy(monkeypatch, name, method):
    """Each name reaches scipy as the right method; a lower objective alone would not show which ran."""
    import ehtim.imaging.optimizers as opt_mod
    seen = {}

    def spy(fun, x0, **kwargs):
        seen.update(kwargs)
        return scipy.optimize.OptimizeResult(x=np.asarray(x0), fun=0.0, nit=0,
                                             success=True, message="stub")

    monkeypatch.setattr(opt_mod.scipy.optimize, "minimize", spy)
    optdict = {"maxiter": 1, "ftol": 1e-6, "gtol": 1e-6, "maxcor": NHIST, "maxls": MAXLS}
    run_optimizer(name, lambda: ((lambda x: 0.0), (lambda x: np.zeros_like(x))),
                  x0=np.zeros(4), optdict=optdict, callback=None)
    assert seen["method"] == method


@pytest.mark.slow
@pytest.mark.parametrize("name", ["cg", "newton-cg", "tnc"])
def test_the_other_methods_reduce_the_objective(make_opt_imager, name):
    """CG, Newton-CG and TNC each lower the imaging objective."""
    imgr = make_opt_imager()
    imgr.check_params()
    imgr.check_limits()
    imgr.init_imager()
    x0 = imgr._init_vec
    f0 = float(imgr.objfunc(x0))
    optdict = {"maxiter": 20, "ftol": 1e-6, "gtol": 1e-6, "maxcor": NHIST, "maxls": MAXLS}
    res = run_optimizer(name, lambda: (imgr.objfunc, imgr.objgrad),
                        x0=x0, optdict=optdict, callback=None)
    assert float(imgr.objfunc(res.x)) < f0


@pytest.mark.jax
@pytest.mark.parametrize("name", ["adam", "adamw", "sgd", "rmsprop", "optax-lbfgs",
                                  "optax-lbfgs-bt"])
def test_each_optax_name_reaches_the_transformation_builder(monkeypatch, name):
    """Each optax name is passed unchanged to the function that builds its optimizer."""
    import ehtim.imaging.optimizers as opt_mod
    seen = {}

    def spy(spec, optdict):
        seen["spec"] = spec
        return object(), False

    monkeypatch.setattr(opt_mod, "_optax_transformation", spy)
    monkeypatch.setattr(opt_mod, "_run_optax",
                        lambda *a, **k: scipy.optimize.OptimizeResult(x=a[4], fun=0.0))
    optdict = {"maxiter": 1, "ftol": 1e-6, "gtol": 1e-6, "maxcor": NHIST, "maxls": MAXLS}
    run_optimizer(name, lambda dev: (None, None, np.asarray, None), x0=np.zeros(3),
                  optdict=optdict, callback=None)
    assert seen["spec"] == name


@pytest.mark.jax
def test_resolve_optax_refuses_a_non_optax_name():
    """resolve_optax refuses a scipy name itself, since run_survey_gpu calls it directly."""
    from ehtim.imaging.optimizers import resolve_optax
    with pytest.raises(ValueError, match="unknown optax optimizer"):
        resolve_optax("lbfgs", {"maxcor": 50, "maxls": 40})


@pytest.mark.jax
def test_resolve_optax_finds_a_registered_name(register_for_test):
    """A registered optax optimizer resolves by name, as run_survey_gpu needs; the bare transformation does not."""
    from ehtim.imaging.optimizers import OptaxBackend, resolve_optax
    gt = optax.adam(3e-2)
    register_for_test("test-adam", OptaxBackend(gt))
    got, _ = resolve_optax("TEST-ADAM", {"maxcor": 50, "maxls": 40})
    assert got is gt
    with pytest.raises(ValueError, match="unknown optax optimizer"):
        resolve_optax(gt, {"maxcor": 50, "maxls": 40})


@pytest.mark.jax
def test_an_optax_transformation_has_to_be_registered_by_name():
    """Passing an optax transformation directly fails with an error that says how to register it."""
    with pytest.raises(TypeError, match="register_optimizer"):
        classify_optimizer(optax.adam(1e-2))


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
@pytest.mark.jax
def test_optax_lbfgs_recovers(make_opt_imager, gauss_im, recovery_floors):
    out = make_opt_imager().make_image(optimizer="optax-lbfgs", show_updates=False)
    assert _nxcorr(out.imvec, gauss_im.imvec) > recovery_floors.floor


@pytest.mark.slow
@pytest.mark.jax
def test_registered_optax_optimizer_recovers(make_opt_imager, gauss_im, recovery_floors,
                                             register_for_test):
    """A custom optax optimizer, used by name, recovers the source; adam gets the first-order floor."""
    from ehtim.imaging.optimizers import OptaxBackend
    name = register_for_test("test-adam-3e-2", OptaxBackend(optax.adam(3e-2)))
    out = make_opt_imager().make_image(optimizer=name, show_updates=False)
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


@pytest.mark.jax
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


@pytest.mark.jax
def test_maxiter_truncation_is_not_reported_as_success():
    # Running out of iterations gives success=False and status=1, as in scipy
    x0 = np.array([0.0, 0.0, 0.0])
    res = run_optimizer("adam", _toy_builder(_quadratic()), x0=x0, optdict=OPTDICT)
    assert res.nit == 1
    assert res.success is False
    assert res.status == 1


@pytest.mark.jax
def test_converged_run_reports_success(register_for_test):
    """SGD with lr=0.5 reaches the optimum in one step, so the run is reported as converged."""
    from ehtim.imaging.optimizers import OptaxBackend
    sgd = register_for_test("test-sgd-0.5", OptaxBackend(optax.sgd(0.5)))
    res = run_optimizer(sgd, _toy_builder(_quadratic()),
                        x0=np.array([0.0, 0.0]), optdict=OPTDICT)
    assert res.success is True
    assert res.status == 0
    assert res.fun == pytest.approx(0.0, abs=1e-12)


@pytest.mark.jax
def test_gradient_stop_before_the_last_step_is_reported_as_convergence(register_for_test):
    """Momentum can pass the gradient test and then step away from the optimum; that still counts as converged."""
    import jax.numpy as jnp

    def loss(x):
        return jnp.sum(jnp.array([1.0, 25.0]) * (x - 3.0) ** 2)

    from ehtim.imaging.optimizers import OptaxBackend
    momentum = register_for_test("test-momentum",
                                 OptaxBackend(optax.sgd(0.01, momentum=0.9)))
    optdict = {**OPTDICT, "maxiter": 5000, "gtol": 1e-4}
    res = run_optimizer(momentum, _toy_builder(loss), x0=np.zeros(2), optdict=optdict)
    assert res.nit < optdict["maxiter"]
    assert res.success is True
    assert res.status == 0


@pytest.mark.jax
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


@pytest.mark.jax
def test_zero_iterations_is_not_reported_as_success():
    res = run_optimizer("adam", _toy_builder(_quadratic()), x0=np.array([0.0, 0.0]),
                        optdict={**OPTDICT, "maxiter": 0})
    assert res.nit == 0
    assert res.success is False
    assert res.status == 1


@pytest.mark.jax
def test_nonfinite_gradient_is_reported_as_failure():
    # sqrt of a negative number gives NaN in both the value and the gradient
    import jax.numpy as jnp

    def loss(x):
        return jnp.sum(jnp.sqrt(x))

    res = run_optimizer("adam", _toy_builder(loss), x0=np.array([-1.0, -1.0]), optdict=OPTDICT)
    assert res.success is False
    assert res.status == 2
    assert not np.isfinite(res.fun)


@pytest.mark.jax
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


@pytest.mark.jax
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
