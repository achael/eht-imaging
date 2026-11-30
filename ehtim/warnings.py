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


class ShardedLineSearchWarning(UserWarning):
    """Emitted when a multi-GPU sharded run uses the zoom line search.

    Sharded nfft objectives execute the jax-finufft FFI, which creates cuFFT
    plans per invocation; on some driver/hardware pairings (observed on sm_120
    Blackwell) plan creation can enter an unbounded CUDA driver spin inside
    ``cuModuleLoadData`` -- a native-stack-verified livelock (100% of one core,
    58 minutes without completing), not an ehtim or XLA defect. Triggering is
    probabilistic per plan creation, so a run's hang probability scales with
    how many times the objective is evaluated.

    ``optax-lbfgs`` (zoom line search) evaluates many more times per step than
    ``optax-lbfgs-bt`` (backtracking): measured on 2 GPUs, a three-term nfft
    objective hung 14/16 runs under zoom against 2/16 under backtracking, at
    every line-search cap tried (5/10/20/40), and a single closure term hung
    5/5 under zoom against 0/5 under backtracking. Backtracking is therefore
    the recommended optimizer for ``shard=True`` -- an exposure reduction, not
    a guarantee, since the livelock lives in the driver. Suppressible:

        warnings.filterwarnings(
            'ignore', category=ehtim.warnings.ShardedLineSearchWarning
        )
    """
