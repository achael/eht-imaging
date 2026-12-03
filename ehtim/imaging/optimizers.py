"""Optimizers for the imaging objective.

You choose the optimizer with ``Imager.make_image(optimizer=...)``, usually by name. There
are three kinds, and they differ in where the optimization loop runs:

- **scipy** (``'lbfgs'``, the default, and ``'cg'``, ``'newton-cg'`` and ``'tnc'``). The
  loop runs in Python on the CPU and evaluates the objective and its gradient at each step.
  See `ScipyBackend` for how each method uses the imager's ``maxit`` and ``stop``.
- **optax** (``'optax-lbfgs'``, ``'optax-lbfgs-bt'``, ``'adam'``, ``'adamw'``, ``'sgd'``
  and ``'rmsprop'``). jax compiles the loop together with the objective, so the image
  stays on the device from the first step to the last. The device is ``jax_device`` if
  you give one, and otherwise jax's default device: the GPU if there is one, else the
  CPU. These optimizers always use jax, so ``use_jax`` makes no difference to them. They
  are also the only ones that work with ``shard=True``, which splits the data over
  several GPUs.
- **your own function**, passed as ``optimizer=my_function``. It is plain Python, so its
  loop runs on the CPU, as scipy's does. See `CallableBackend` for how it is called and
  what it must return.

With scipy or your own function, the objective is evaluated with numpy on the CPU by
default. With ``use_jax=True`` it is evaluated with jax instead, on the same device the
optax optimizers use, and the image is copied there and its gradient back at every step.
The copy takes little time compared with evaluating the objective.

For a single EHT-sized image the default, scipy with numpy on the CPU, is faster than the
GPU. The GPU pays off for large data sets. For many images at once, such as a parameter
survey, see `ehtim.imaging.survey_gpu.run_survey_gpu`, which solves the whole grid together
on the GPU.

To add an optimizer under a new name, use `register_optimizer`. For example, the built-in
``'adam'`` has a fixed step size of 1e-2. To use adam with a larger step size, given an
``Imager`` called ``imgr``:

>>> import optax
>>> from ehtim.imaging.optimizers import OptaxBackend, register_optimizer
>>> register_optimizer("adam-3e-2", OptaxBackend(optax.adam(3e-2)))
>>> out = imgr.make_image(optimizer="adam-3e-2")

scipy's BFGS and SLSQP are not offered. Both store a dense N x N matrix for N unknowns, so
their memory grows with the square of the number of pixels; ``'lbfgs'`` keeps only a short
history of steps instead.
"""
import warnings
from functools import partial

import numpy as np
import scipy.optimize

# The built-in optax optimizers, registered by name below. Naming them here means optax
# itself is only imported when one of them runs.
_OPTAX_NAMES = frozenset({"optax-lbfgs", "optax-lbfgs-bt", "adam", "adamw", "sgd", "rmsprop"})

# Optimizer names and the scipy method each one runs. No bounds are passed, since the
# default log and mcv transforms keep the image in range. BFGS and SLSQP are left out
# because they store an N x N matrix, which grows with the square of the number of pixels.
_SCIPY_METHODS = {
    "lbfgs": "L-BFGS-B", "l-bfgs-b": "L-BFGS-B", "scipy": "L-BFGS-B",
    "scipy-lbfgs": "L-BFGS-B", "cg": "CG", "newton-cg": "Newton-CG", "tnc": "TNC",
}

# The options passed to each scipy method. scipy warns about and ignores options a method
# does not read, so each gets only these (TNC gets maxiter as maxfun, Newton-CG ftol as xtol).
_SCIPY_METHOD_OPTS = {
    "L-BFGS-B": {"maxiter", "ftol", "gtol", "maxcor", "maxls"},
    "CG": {"maxiter", "gtol"},
    "Newton-CG": {"maxiter", "xtol"},
    "TNC": {"maxfun", "ftol", "gtol"},
}

_DEFAULT_LR = 1e-2  # step size of the built-in adam, adamw, sgd and rmsprop
_FTOL_STEPS = 10  # steps in a row with a relative change below ftol before the optax loop stops


def _scipy_options(method, optdict):
    """Return the options that `method` reads, renamed where the method uses another name.

    Parameters
    ----------
    method : str
        A `scipy.optimize.minimize` method: 'L-BFGS-B', 'CG', 'Newton-CG' or 'TNC'.
    optdict : dict
        The imager's options: 'maxiter', 'ftol', 'gtol', 'maxcor' and 'maxls'.

    Returns
    -------
    dict
        The ``options`` to pass to `scipy.optimize.minimize` for this method.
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
# Each optimizer name maps to a backend that runs it; `register_optimizer` adds new names.


class OptimizerBackend:
    """Base class for the optimizers that ``Imager.make_image`` can run.

    A subclass implements `run` and may set `kind`. When `kind` is 'optax', ``make_image``
    builds the objective as jax functions; for 'scipy' and 'callable' it builds functions
    of numpy arrays. `kind` is 'callable' unless a subclass sets it.
    """

    kind = "callable"

    def run(self, build_loss, x0, optdict, callback, device):
        """Minimize the objective, starting from `x0`.

        Parameters
        ----------
        build_loss : callable
            Builds the objective; see `run_optimizer` for what it returns. Call it with
            no arguments, or with `device` when `kind` is 'optax'.
        x0 : numpy.ndarray
            The starting solver vector.
        optdict : dict
            The imager's optimizer options: 'maxiter', 'ftol', 'gtol', 'maxcor' and
            'maxls'.
        callback : callable or None
            Function to call with the current vector after each iteration; ``make_image``
            uses it for its progress display. The optax loop is compiled, so it does not
            call it.
        device : jax.Device or None
            The device for an 'optax' backend. None uses jax's default device.

        Returns
        -------
        scipy.optimize.OptimizeResult
            The result, with the final vector in ``x`` and its objective value in
            ``fun``.
        """
        raise NotImplementedError


class ScipyBackend(OptimizerBackend):
    """A `scipy.optimize.minimize` method, run on the CPU.

    Each method is given only the imager options it reads. TNC has no iteration limit, so
    the imager's ``maxit`` caps its objective evaluations instead. Newton-CG takes ``stop``
    as its tolerance on the solution and needs the gradient, so it fails with
    ``grads=False`` unless ``use_jax=True``.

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
    """An optax optimizer, run with its whole loop compiled by jax.

    The image and the optimizer state stay on the device from the first step to the last.
    The device is the ``jax_device`` given to ``make_image``, or else jax's default device,
    the GPU if there is one. These are the only optimizers that work with ``shard=True``.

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

    - ``value_and_grad(x)`` takes the solver vector, the image values being solved for
      after the imager's transforms (for example, log pixel values), as a numpy array. It
      returns the objective and its gradient. The gradient is None if ``make_image`` was
      called with ``grads=False`` and ``use_jax=False``.
    - ``x0`` is the starting vector, ``maxiter`` and ``tol`` are the imager's ``maxit``
      and ``stop`` settings, and ``callback(x)`` updates the progress display.

    The function runs the loop itself and must return a `scipy.optimize.OptimizeResult`, or
    any object with the final vector in ``.x`` and its objective value in ``.fun``.

    Your function runs in Python, on the CPU, because jax cannot compile an arbitrary
    Python function. By default ``value_and_grad`` evaluates the objective with numpy on
    the CPU. With ``use_jax=True`` it uses jax instead, on ``jax_device`` or the GPU if
    there is one, copying ``x`` there and the gradient back on each call. If your
    optimizer is an optax one, register it with `OptaxBackend` instead: then the whole
    loop runs on the device with no copies, and it works with ``shard=True``.

    Parameters
    ----------
    fn : callable
        The optimizer function described above.

    Examples
    --------
    Run scipy's L-BFGS-B with a longer history than the built-in ``'lbfgs'`` keeps, given
    an ``Imager`` called ``imgr``:

    >>> import scipy.optimize
    >>> def my_lbfgs(value_and_grad, x0, *, maxiter, tol, callback=None):
    ...     return scipy.optimize.minimize(
    ...         value_and_grad, x0, method="L-BFGS-B", jac=True, callback=callback,
    ...         options={"maxiter": maxiter, "gtol": tol, "maxcor": 200})
    >>> out = imgr.make_image(optimizer=my_lbfgs)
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
    Register adam with a larger step size, and ``my_lbfgs`` from the `CallableBackend`
    example, then use one of them by name:

    >>> import optax
    >>> register_optimizer("adam-3e-2", OptaxBackend(optax.adam(3e-2)))
    >>> register_optimizer("lbfgs-200", CallableBackend(my_lbfgs))
    >>> out = imgr.make_image(optimizer="lbfgs-200")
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
        An optimizer name, or your own function (see `CallableBackend`). None means the
        default, scipy's L-BFGS-B.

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
    """Return the kind of backend that runs `optimizer`: 'scipy', 'optax' or 'callable'.

    ``Imager.make_image`` uses this to decide which form of the objective to build.

    Parameters
    ----------
    optimizer : None, str or callable
        An optimizer name, or your own function. None means scipy's L-BFGS-B.

    Returns
    -------
    str
        The backend's `kind`.
    """
    return resolve_backend(optimizer).kind


def run_optimizer(optimizer, build_loss, *, x0, optdict, callback=None, device=None):
    """Minimize the imaging objective with the given optimizer.

    The objective is passed as a function that builds it, because the kinds of backend
    need it in different forms: 'scipy' and 'callable' backends take functions of numpy
    arrays, and 'optax' backends take jax functions. Use `classify_optimizer` to pick the
    matching builder; the wrong one fails at once.

    Parameters
    ----------
    optimizer : None, str or callable
        An optimizer name, or your own function (see `CallableBackend`). None means
        scipy's L-BFGS-B.
    build_loss : callable
        Builds the objective. For 'scipy' and 'callable' backends, ``build_loss()``
        returns ``(fun, jac)``: ``fun(x)`` is the objective, and ``jac`` is its gradient
        function, True if ``fun`` returns ``(value, grad)``, or None if there is no
        gradient. For 'optax' backends, ``build_loss(device)`` returns
        ``(value_and_grad, loss, to_device, aux)``: jax functions for the objective with
        and without its gradient, a function that puts the starting vector on the
        device, and the sharded data, or None on a single device.
    x0 : numpy.ndarray
        The starting solver vector.
    optdict : dict
        'maxiter', 'ftol', 'gtol', 'maxcor' and 'maxls'. Each scipy method is given only
        the ones it reads. The optax loop stops on 'maxiter', 'ftol' and 'gtol', and the
        built-in optax L-BFGS optimizers also read 'maxcor' and 'maxls'.
    callback : callable, optional
        Function to call with the current vector after each iteration. The optax loop
        is compiled, so it does not call it.
    device : jax.Device, optional
        The device for 'optax' backends. None uses jax's default device.

    Returns
    -------
    scipy.optimize.OptimizeResult
        The result, with the final vector in ``x`` and its objective value in ``fun``.
        The result of your own optimizer function is returned as it is.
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
    """Return the optax transformation for an `OptaxBackend` spec.

    Parameters
    ----------
    spec : str or optax.GradientTransformation
        A built-in optax name, or a transformation, which is returned as given.
    optdict : dict
        The built-in L-BFGS optimizers read 'maxcor' and 'maxls'. The built-in adam,
        adamw, sgd and rmsprop use the step size `_DEFAULT_LR`.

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
        If `spec` is a string that is not a built-in optax name.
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
