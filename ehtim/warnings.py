"""Custom warning classes for ehtim.

Centralized home for ehtim-specific warning categories. New warning classes
should be added here so users can suppress categories via the standard
warnings machinery:

    import warnings
    import ehtim.warnings as ehw
    warnings.filterwarnings('ignore', category=ehw.MixedPolConventionWarning)
"""


class MixedPolConventionWarning(UserWarning):
    """Emitted on first non-trivial polrep conversion or Jones application
    each session.

    Notes the polarization-basis convention currently in use (defined in
    ``ehtim/observing/pol_conventions.py``) and the ideal-feed (D = 0)
    assumption underlying most basis transforms. Suppressible:

        warnings.filterwarnings(
            'ignore', category=ehtim.warnings.MixedPolConventionWarning
        )
    """


class MixedPolClosureSkipWarning(UserWarning):
    """Emitted when closure quantities skip triangles or quadrangles whose
    feed-type combination makes the closure unphysical.

    A bispectrum requires three visibilities of the same correlation around
    a triangle, and a closure amplitude requires four visibilities of the
    same correlation around a quadrangle. RR closure phases on a triangle
    that includes a non-circular-feed station, or RR closure amplitudes on
    a quadrangle that includes one, do not physically exist without
    Jones-level conversion. The warning summarizes, per call, how many
    triangles or quadrangles were skipped and why.
    """


class DirectMatrixSizeWarning(UserWarning):
    """A direct data term holds more dense operators than its size threshold.

    The threshold applies to the completed term, so allocation can fail before
    this warning. Set ``ehtim.const_def.DIRECT_MATRIX_WARN_GB`` to change it.
    Setting ``ehtim.DIRECT_MATRIX_WARN_GB`` has no effect because it is a
    separate binding from the star import in ``ehtim/__init__.py``.
    """


class MixedPolUnpackNaNWarning(UserWarning):
    """Emitted when ``Obsdata.unpack`` of a physical correlation (e.g. 'rrvis')
    on a mixed-feed observation returns NaN for rows whose feed basis does not
    measure that correlation (e.g. RR on a circular x linear baseline).

    The warning reports, per field, how many rows were NaN-filled. It is
    deliberately verbose; suppress with the standard machinery if needed.
    """


class SefdSigmaWarning(UserWarning):
    """Emitted when ``ehtim/observing/obs_simulate.py`` sets sigmas from the
    tarr SEFDs in a way that is easy to miss.

    With ``recompute_sigmas=True`` (the default) and every SEFD > 0,
    ``add_noise``, ``add_jones_and_noise`` and ``apply_jones_inverse`` replace
    the sigmas already in the data (for example a template's sigmas in
    ``Image.observe_same``) with sigmas recomputed from the SEFDs. The warning
    fires when the two differ. Pass ``recompute_sigmas=False`` to keep the data
    sigmas instead. It also fires when ``make_uvpoints`` computes sigmas from
    an SEFD <= 0, which makes them wrong.
    """


class ShardedLineSearchWarning(UserWarning):
    """Emitted when a sharded nfft run uses the zoom line search (optimizer='optax-lbfgs').

    Creating cuFFT plans can hang inside the CUDA driver on some GPUs, and each sharded nfft
    evaluation creates plans. The zoom line search evaluates the objective more often than
    backtracking (optimizer='optax-lbfgs-bt'), so it is more likely to hang. Suppressible:

        warnings.filterwarnings(
            'ignore', category=ehtim.warnings.ShardedLineSearchWarning
        )
    """


class PolWeightingIgnoredWarning(UserWarning):
    """Emitted when data weighting is set but the polarimetric terms ignore it.

    The polarimetric data terms (pvis, m, vvis) do not use snrcut, systematic noise or
    uv weighting, so these settings only affect the Stokes-I terms. Suppressible:

        warnings.filterwarnings(
            'ignore', category=ehtim.warnings.PolWeightingIgnoredWarning
        )
    """
