"""Optimizers for the imaging objective.

You pick the optimizer with ``Imager.make_image(optimizer=...)``, usually by name. There are
three kinds, and they differ in where the optimization loop runs:

- **scipy** (``'lbfgs'``, the default, plus ``'cg'``, ``'newton-cg'`` and ``'tnc'``). scipy's
  loop runs in Python on the CPU and calls the objective and its gradient at every step.
- **optax** (``'optax-lbfgs'``, ``'optax-lbfgs-bt'``, ``'adam'``, ``'adamw'``, ``'sgd'``,
  ``'rmsprop'``). These always use jax, whatever ``use_jax`` says. jax compiles the loop
  together with the objective and runs both on one device, so the image stays there until
  the end: the GPU if jax finds one, otherwise the CPU, or the device named by
  ``jax_device``. Use one of these to image on several GPUs with ``shard=True``.
- **your own function**, passed as ``optimizer=my_function``. Like scipy, it is plain
  Python, so its loop runs on the CPU: jax cannot compile an arbitrary function. ehtim
  gives it a function that takes a numpy vector and returns the objective and its gradient.
  See `CallableBackend` for what it is called with and what it must return.

With scipy or your own function, the objective runs with numpy on the CPU by default. With
``use_jax=True`` it runs with jax on the GPU instead, and the image and its gradient are
copied between the CPU and the GPU at every step. That copy is small next to the objective
itself; the optax optimizers avoid it altogether.

The GPU, with either kind of optimizer, pays off only for large data sets. For EHT-sized
data the default (scipy with numpy on the CPU) is the fastest.

To add an optimizer under a new name, use `register_optimizer`. For example, the built-in
``'adam'`` uses a fixed step size of 1e-2; to use adam with another step size on the GPU:

>>> import optax
>>> from ehtim.imaging.optimizers import OptaxBackend, register_optimizer
>>> register_optimizer("adam-3e-2", OptaxBackend(optax.adam(3e-2)))
>>> out = imgr.make_image(optimizer="adam-3e-2")

scipy's BFGS and SLSQP are not offered. Both store dense N x N matrices, which do not fit
in memory for images of a useful size; ``'lbfgs'`` keeps only a short history instead.
"""
import warnings
from functools import partial

import numpy as np
import scipy.optimize

# Built-in optimizer names, resolved in their respective paths. Listed here so
# classify_optimizer can route the names without importing optax.
_OPTAX_NAMES = frozenset({"optax-lbfgs", "optax-lbfgs-bt", "adam", "adamw", "sgd", "rmsprop"})

# Optimizer names and the scipy method each selects. The problem is unconstrained (the log
# and mcv transforms keep values in range), so the unconstrained scipy methods work directly.
_SCIPY_METHODS = {
    "lbfgs": "L-BFGS-B", "l-bfgs-b": "L-BFGS-B", "scipy": "L-BFGS-B",
    "scipy-lbfgs": "L-BFGS-B", "cg": "CG", "newton-cg": "Newton-CG", "tnc": "TNC",
}

# BFGS and SLSQP are left out: they store dense N x N matrices, which do not fit in memory
# for images of a useful size.

# Options each scipy method reads. scipy warns about any other option and ignores it, so each
# method gets only its own (`_scipy_options` renames the TNC and Newton-CG ones).
_SCIPY_METHOD_OPTS = {
    "L-BFGS-B": {"maxiter", "ftol", "gtol", "maxcor", "maxls"},
    "CG": {"maxiter", "gtol"},
    "Newton-CG": {"maxiter", "xtol"},
    "TNC": {"maxfun", "ftol", "gtol"},
}

_DEFAULT_LR = 1e-2  # step size for the first-order optax builtins (adam/sgd/...)
_FTOL_STEPS = 10  # consecutive steps below ftol needed to stop on the ftol test


def _scipy_options(method, optdict):
    """Return the options that `method` reads, renamed where the method uses another name.

    Parameters
    ----------
    method : str
        A scipy.optimize.minimize method name.
    optdict : dict
        The imager's options: maxiter, ftol, gtol, maxcor, maxls.

    Returns
    -------
    dict
        Options for this method.
    """
    opts = {k: v for k, v in optdict.items() if k in _SCIPY_METHOD_OPTS[method]}
    if method == "TNC" and "maxiter" in optdict:
        opts["maxfun"] = optdict["maxiter"]     # TNC caps evaluations, not iterations
    if method == "Newton-CG" and "ftol" in optdict:
        opts["xtol"] = optdict["ftol"]          # Newton-CG's only tolerance
    return opts


# -----------------------------------------------------------------------------
# Optimizer backends
# -----------------------------------------------------------------------------
# Optimizer backends and the name -> backend registry; `register_optimizer` adds new names
# without editing this module.


class OptimizerBackend:
    """Base class for the ways of minimizing the imaging objective.

    Subclasses implement `run`. `kind` tells `Imager.make_image` which objective to build:
    'optax' backends use the on-device objective, the others use host functions.
    """

    kind = "callable"

    def run(self, build_loss, x0, optdict, callback, device):
        """Minimize and return a scipy OptimizeResult.

        Parameters
        ----------
        build_loss : callable
            Builds the objective. Host backends call it with no arguments and get
            `(fun, jac)`; device backends call it with a device and get
            `(value_and_grad, loss, to_device, aux)`.
        x0 : numpy.ndarray
            Initial solver vector.
        optdict : dict
            Stopping and memory options: maxiter, ftol, gtol, maxcor, maxls.
        callback : callable or None
            Called with the current x each iteration, host backends only.
        device : jax.Device or None, optional
            Device for the on-device backends.

        Returns
        -------
        scipy.optimize.OptimizeResult
        """
        raise NotImplementedError


class ScipyBackend(OptimizerBackend):
    """A `scipy.optimize.minimize` method. Its loop runs on the CPU.

    The method gets only the imager options it reads, so scipy never ignores a stopping
    rule without saying so.

    Parameters
    ----------
    method : str
        One of 'L-BFGS-B', 'CG', 'Newton-CG' or 'TNC'.

    Raises
    ------
    ValueError
        If `method` is not one of those.
    """

    kind = "scipy"

    def __init__(self, method):
        if method not in _SCIPY_METHOD_OPTS:
            raise ValueError(f"scipy method {method!r} is not supported; supported methods "
                             f"are {sorted(_SCIPY_METHOD_OPTS)}")
        self.method = method

    def run(self, build_loss, x0, optdict, callback, device):
        fun, jac = build_loss()
        return scipy.optimize.minimize(fun, x0, method=self.method, jac=jac,
                                       options=_scipy_options(self.method, optdict),
                                       callback=callback)


class OptaxBackend(OptimizerBackend):
    """An optax optimizer that runs the whole optimization with jax, on the GPU if there is one.

    The loop is compiled with jax, so the image and the optimizer state stay on the device
    from the first step to the last. This is the only kind of optimizer that works with
    ``shard=True``.

    Parameters
    ----------
    spec : str or optax.GradientTransformation
        A built-in name ('optax-lbfgs', 'optax-lbfgs-bt', 'adam', 'adamw', 'sgd',
        'rmsprop'), or your own optax transformation. Your own transformation is used as
        given, so the imager's L-BFGS memory and line-search settings do not apply to it.

    Examples
    --------
    Register adam with a larger step size, then use it by name:

    >>> import optax
    >>> register_optimizer("adam-3e-2", OptaxBackend(optax.adam(3e-2)))
    >>> out = imgr.make_image(optimizer="adam-3e-2")
    """

    kind = "optax"

    def __init__(self, spec):
        self.spec = spec

    def run(self, build_loss, x0, optdict, callback, device):
        gt, needs_ls = _optax_transformation(self.spec, optdict)
        value_and_grad, loss, to_device, aux = build_loss(device)
        return _run_optax(gt, needs_ls, value_and_grad, loss, to_device(x0), optdict,
                          aux=aux)


class CallableBackend(OptimizerBackend):
    """Your own optimizer, written as a plain Python function.

    ehtim calls it as ``fn(value_and_grad, x0, maxiter=maxiter, tol=tol, callback=callback)``:

    - ``value_and_grad(x)`` takes the solver vector as a numpy array and returns the
      objective and its gradient. The gradient is None when the imager runs with
      ``grads=False``, unless ``use_jax=True``, which always gives it.
    - ``x0`` is the starting vector, ``maxiter`` and ``tol`` are the imager's ``maxit``
      and ``stop`` settings, and ``callback(x)`` updates the progress display.

    The function runs the loop itself and must return a `scipy.optimize.OptimizeResult`, or
    any object with the final vector in ``.x`` and its objective value in ``.fun``.

    The loop in your function runs on the CPU, because jax cannot compile an arbitrary
    Python function. ``value_and_grad`` evaluates the numpy objective on the CPU, or with
    ``use_jax=True`` the jax objective on the GPU, in which case x and the gradient are
    copied between the CPU and the GPU on every call. An optax optimizer avoids that copy,
    and only optax optimizers work with ``shard=True``. To run your own optax optimizer on
    the GPU, register it with `OptaxBackend` instead.

    Parameters
    ----------
    fn : callable
        The optimizer function described above.

    Examples
    --------
    Wrap scipy's conjugate gradient method:

    >>> def my_cg(value_and_grad, x0, *, maxiter, tol, callback=None):
    ...     return scipy.optimize.minimize(value_and_grad, x0, method="CG", jac=True,
    ...                                    options={"maxiter": maxiter, "gtol": tol},
    ...                                    callback=callback)
    >>> out = imgr.make_image(optimizer=my_cg)
    """

    kind = "callable"

    def __init__(self, fn):
        self.fn = fn

    def run(self, build_loss, x0, optdict, callback, device):
        fun, jac = build_loss()
        if jac is True:
            value_and_grad = fun               # fun already returns (value, grad)
        elif jac is None:
            # No analytic gradient (grads=False): pass None and let the optimizer decide
            def value_and_grad(x):
                return fun(x), None
        else:
            def value_and_grad(x):
                return fun(x), jac(x)
        return self.fn(value_and_grad, x0, maxiter=optdict["maxiter"],
                       tol=optdict["gtol"], callback=callback)


_BACKENDS = {}


def register_optimizer(name, backend):
    """Add an optimizer under a new name, so it can be used as ``make_image(optimizer=name)``.

    Parameters
    ----------
    name : str
        The name to use it by. Names are not case sensitive. Registering a name that is
        already taken replaces the old optimizer and warns.
    backend : OptimizerBackend
        What runs the optimization: a `ScipyBackend`, an `OptaxBackend`, a
        `CallableBackend`, or your own subclass of `OptimizerBackend`.

    Raises
    ------
    TypeError
        If `backend` is not an `OptimizerBackend`.

    Examples
    --------
    >>> import optax
    >>> register_optimizer("adam-3e-2", OptaxBackend(optax.adam(3e-2)))
    >>> register_optimizer("my-cg", CallableBackend(my_cg))
    >>> out = imgr.make_image(optimizer="adam-3e-2")
    """
    key = name.lower()
    if key in _BACKENDS:
        warnings.warn(f"replacing the registered optimizer {key!r}", UserWarning, stacklevel=2)
    if not isinstance(backend, OptimizerBackend):
        raise TypeError(f"backend must be an OptimizerBackend, got {type(backend).__name__}")
    _BACKENDS[key] = backend


for _alias, _method in _SCIPY_METHODS.items():
    register_optimizer(_alias, ScipyBackend(_method))
for _name in sorted(_OPTAX_NAMES):
    register_optimizer(_name, OptaxBackend(_name))


def resolve_backend(optimizer):
    """Return the backend that will run `optimizer`.

    Parameters
    ----------
    optimizer : None, str or callable
        An optimizer name, or your own function (see `CallableBackend`). None keeps the
        scipy L-BFGS-B default.

    Returns
    -------
    OptimizerBackend
        The backend that runs this optimizer.

    Raises
    ------
    ValueError
        If `optimizer` is a name that is not registered.
    TypeError
        If `optimizer` is an optax transformation, which has to be registered under a name
        first, or anything else that is not a name or a function.
    """
    if optimizer is None:
        return _BACKENDS["scipy"]
    if isinstance(optimizer, str):
        try:
            return _BACKENDS[optimizer.lower()]
        except KeyError:
            raise ValueError(f"unknown optimizer name {optimizer!r}; registered names are "
                             f"{sorted(_BACKENDS)}") from None
    # optax transformations are NamedTuples with init and update
    if hasattr(optimizer, "init") and hasattr(optimizer, "update"):
        raise TypeError(
            "pass optax optimizers by name. To use your own optax transformation, register "
            "it first, e.g. register_optimizer('my-adam', OptaxBackend(optax.adam(3e-2))), "
            "then pass optimizer='my-adam'.")
    if callable(optimizer):
        return CallableBackend(optimizer)
    raise TypeError(f"unsupported optimizer {optimizer!r}")


def classify_optimizer(optimizer):
    """Return the path that handles `optimizer`: 'scipy', 'optax', or 'callable'.

    ``Imager.make_image`` uses this to choose between the on-device and host objectives.
    """
    return resolve_backend(optimizer).kind


def run_optimizer(optimizer, build_loss, *, x0, optdict, callback=None, device=None):
    """Minimize the imaging objective with whichever optimizer the caller picked.

    The objective is passed as a builder because backends need it in different forms: host
    backends want numpy functions, on-device backends want device arrays and a jax
    value_and_grad. Pass the builder that matches `classify_optimizer`; a mismatch fails
    immediately.

    Parameters
    ----------
    optimizer : None, str or callable
        Picks the backend (see `resolve_backend`). None keeps scipy L-BFGS-B.
    build_loss : callable
        Host backends: `() -> (fun, jac)`, where `jac` is a gradient function, True if
        `fun` already returns (value, grad), or None if there is no gradient.
        Device backends: `(device) -> (value_and_grad, loss, to_device, aux)`.
    x0 : numpy.ndarray
        Initial solver vector.
    optdict : dict
        maxiter, ftol, gtol, maxcor, maxls. Each scipy method is handed only the subset
        it reads; the optax path stops on maxiter/ftol/gtol and configures itself from
        maxcor/maxls.
    callback : callable, optional
        Called with the current x each iteration (host backends only).
    device : optional
        Device for the on-device backends.

    Returns
    -------
    scipy.optimize.OptimizeResult
        Same type for every backend, so callers read ``.x`` and ``.fun`` the same way.
    """
    return resolve_backend(optimizer).run(build_loss, x0, optdict, callback, device)


def resolve_optax(optimizer, optdict):
    """Return the optax transformation for an optax optimizer name.

    Parameters
    ----------
    optimizer : str
        A built-in optax name, or a name registered with an `OptaxBackend`.
    optdict : dict
        The built-in L-BFGS optimizers read 'maxcor' (how many past steps they remember)
        and 'maxls' (the most line-search steps per iteration).

    Returns
    -------
    gt : optax.GradientTransformation
        The update rule.
    needs_linesearch : bool
        True if each update also needs the current value and a way to re-evaluate the
        loss, as line searches do.

    Raises
    ------
    ValueError
        If `optimizer` is not the name of an optax optimizer.
    """
    backend = _BACKENDS.get(optimizer.lower()) if isinstance(optimizer, str) else None
    if not isinstance(backend, OptaxBackend):
        optax_names = sorted(k for k, b in _BACKENDS.items() if isinstance(b, OptaxBackend))
        raise ValueError(
            f"unknown optax optimizer {optimizer!r}; expected one of {optax_names}, or a "
            f"name registered with OptaxBackend.")
    return _optax_transformation(backend.spec, optdict)


def _optax_transformation(spec, optdict):
    """Build the transformation for an `OptaxBackend` spec; see `resolve_optax`.

    A built-in name is built here, with the L-BFGS settings from `optdict` and step size
    `_DEFAULT_LR` for the first-order rules. A transformation is returned as given.
    """
    import optax

    if not isinstance(spec, str):
        return spec, isinstance(spec, optax.GradientTransformationExtraArgs)

    name = spec.lower()
    if name == "optax-lbfgs":
        linesearch = optax.scale_by_zoom_linesearch(
            max_linesearch_steps=int(optdict["maxls"]))
        return optax.lbfgs(memory_size=int(optdict["maxcor"]),
                           linesearch=linesearch), True
    if name == "optax-lbfgs-bt":
        # Backtracking (Armijo) line search: a few value evals per step instead of zoom's
        # bracket+zoom, so a vmapped survey doesn't pay the batch worst-case trip count.
        linesearch = optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=int(optdict["maxls"]), store_grad=True)
        return optax.lbfgs(memory_size=int(optdict["maxcor"]),
                           linesearch=linesearch), True
    builders = {"adam": optax.adam, "adamw": optax.adamw,
                "sgd": optax.sgd, "rmsprop": optax.rmsprop}
    if name not in builders:
        raise ValueError(f"unknown built-in optax optimizer {spec!r}; expected one of "
                         f"{sorted(_OPTAX_NAMES)}, or give OptaxBackend the transformation "
                         f"itself.")
    return builders[name](_DEFAULT_LR), False


def _optax_step(gt, needs_ls, value_and_grad, loss, x, state):
    """Take one optax step. Returns (x, state, value, gradient).

    Both drivers below share this, so the update rule is written once and they
    differ only in when they stop.
    """
    import optax

    val, grad = value_and_grad(x)
    if needs_ls:
        # a line search also needs the current value and a way to re-evaluate the loss
        updates, state = gt.update(grad, state, x, value=val, grad=grad, value_fn=loss)
    else:
        updates, state = gt.update(grad, state, x)
    return optax.apply_updates(x, updates), state, val, grad


def _run_optax(gt, needs_ls, value_and_grad, loss, x0, optdict, aux=None):
    """Minimize on device, stopping on gradient norm, value change, or maxiter.

    This is the single-image driver. The whole loop is one jitted while_loop, so x
    and the optimizer state stay on the GPU from start to finish with no host sync
    per step. `maxiter` caps the iteration count just like the same-named scipy
    option, and the tolerances stop it earlier once it has converged. The relative-change
    test must hold for `_FTOL_STEPS` consecutive steps, because L-BFGS often takes very
    short steps at the start of a run, before it has a curvature estimate.

    `aux` carries the sharded data (None on a single device). It has to be a jit
    argument rather than a closure, because closing over sharded arrays makes jax
    re-partition them.

    Parameters
    ----------
    gt : optax.GradientTransformation
        The update rule, already resolved by `resolve_optax`.
    needs_ls : bool
        Whether `gt` uses a line search, which needs the current value and the loss.
    value_and_grad, loss : callable
        On-device objective. Both take `(x, aux)` when `aux` is given, otherwise `(x)`.
    x0 : jax.Array
        Starting point, already placed on the device.
    optdict : dict
        Reads 'maxiter', 'gtol' and 'ftol'.
    aux : pytree or None, optional
        Sharded data, passed to the jitted loop as an argument.

    Returns
    -------
    scipy.optimize.OptimizeResult
        Result with `x`, `fun` (the objective at `x`), `nit`, `success`, `status` and
        `message`, following the conventions of `scipy.optimize.minimize`.
    """
    import jax
    import jax.numpy as jnp

    maxiter = int(optdict["maxiter"])
    gtol = float(optdict["gtol"])
    ftol = float(optdict["ftol"])

    @partial(jax.jit, donate_argnums=(0,))
    def run(x_init, aux):
        if aux is not None:
            def vg(x):
                return value_and_grad(x, aux)

            def lossfn(x):
                return loss(x, aux)
        else:
            vg, lossfn = value_and_grad, loss

        # Stop condition: keep going until maxiter, gtol or ftol is met
        def cond(carry):
            i, _, _, gnorm, _, _, nsmall = carry
            return (i < maxiter) & (gnorm > gtol) & (nsmall < _FTOL_STEPS)

        # One optax step, plus the gradient norm and value change the stop condition reads
        def body(carry):
            i, x, st, _, prev, _, nsmall = carry
            x, st, val, grad = _optax_step(gt, needs_ls, vg, lossfn, x, st)
            rel = jnp.abs(prev - val) / jnp.maximum(jnp.abs(val), 1.0)
            nsmall = jnp.where(rel <= ftol, nsmall + 1, 0)
            return (i + 1, x, st, jnp.linalg.norm(grad), val, rel, nsmall)

        # Main optimizer loop, run on device with jax.lax.while_loop
        init = (0, x_init, gt.init(x_init), jnp.inf, jnp.inf, jnp.inf, 0)
        i, x, _, gnorm_loop, _, dval, nsmall = jax.lax.while_loop(cond, body, init)
        # Re-evaluate at the returned point; the loop's value and gradient predate its last step
        val, grad = vg(x)
        return x, val, i, jnp.linalg.norm(grad), dval, gnorm_loop, nsmall

    # Run the optimizer, then package the result like scipy.optimize.minimize does
    x, val, nit, gnorm, dval, gnorm_loop, nsmall = run(x0, aux)
    val, nit, gnorm, dval, gnorm_loop = float(val), int(nit), float(gnorm), float(dval), float(gnorm_loop)

    # A NaN fails every comparison in `cond`, so check for non-finite values first.
    # `dval` is inf until the loop has run twice.
    if not np.isfinite(val) or not np.isfinite(gnorm) or (nit > 1 and not np.isfinite(dval)):
        # Status 2 matches scipy's L-BFGS-B for an abnormal stop
        success, status = False, 2
        message = "ABNORMAL: NON-FINITE OBJECTIVE OR GRADIENT"
    elif gnorm <= gtol or gnorm_loop <= gtol:
        # The loop tests the gradient from before its last step; a pass there also counts
        success, status = True, 0
        message = "CONVERGENCE: GRADIENT NORM <= GTOL"
    elif int(nsmall) >= _FTOL_STEPS:
        # The value changed by less than ftol for _FTOL_STEPS steps in a row
        success, status = True, 0
        message = "CONVERGENCE: RELATIVE REDUCTION OF F <= FTOL"
    else:
        success, status = False, 1
        message = "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"

    return scipy.optimize.OptimizeResult(
        x=np.asarray(x, dtype=np.float64), fun=val, nit=nit,
        njev=nit, success=success, status=status, message=message)


def optimize_fixed(value_and_grad, loss, x0, gt, needs_ls, maxiter):
    """Run exactly `maxiter` optax steps, with no convergence check.

    Same update as `_run_optax`, different stopping rule. A parameter survey solves
    a whole grid of hyperparameters at once under `vmap`, and there "stop when this
    one has converged" has no meaning for a batch, so this driver always runs the
    full count. It is also left un-jitted for the caller to jit around the vmap.
    Use `_run_optax` for a single image, where stopping early is worth having.

    Returns (x, final_value).
    """
    import jax

    def body(_, carry):
        x, st = carry
        x, st, _, _ = _optax_step(gt, needs_ls, value_and_grad, loss, x, st)
        return x, st

    x, _ = jax.lax.fori_loop(0, maxiter, body, (x0, gt.init(x0)))
    return x, loss(x)
