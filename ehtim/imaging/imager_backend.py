# imager_backend.py
# Pure functional backend for imager.py

import warnings
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

import ehtim.const_def as ehc
import ehtim.imaging.imager_utils as imutils
import ehtim.imaging.multifreq_imager_utils as mfutils
import ehtim.imaging.pol_imager_utils as polutils
import ehtim.observing.obs_helpers as obsh
import ehtim.warnings as ehw
from ehtim.backends import array_namespace

# -----------------------------------------------------------------------------
# Naming convention for image arguments throughout this module
# -----------------------------------------------------------------------------
# Functions here distinguish between the *initial* image and the *prior* image:
#   initvec / init_arr : the initial-value image used to fill not-solved-for
#                        slots in unpack_imarr (the L-BFGS-B start point).
#   priorvec           : the regularizer prior image, referenced by terms like
#                        'simple', 'l1', 'rgauss'. Can differ from the initial
#                        image entirely.
# Suffix conventions:
#   *_arr / init_arr   : multi-D unwrapped array (one row per Stokes/freq term).
#   *_vec / initvec    : same content as *_arr but conceptually a vector
#                        in the function signature (kept for Imager-side
#                        readability; shape is identical).
#   imvec              : the 1D packed solver vector (just the solved-for slots).
# Imager-side equivalents: self._init_arr, self._prior_arr, self._init_vec.
# -----------------------------------------------------------------------------

# Data term and polarization-mode names recognized by the chi^2 dispatchers.
# Imported by ehtim.imager for backward compatibility.
DATATERMS = ['vis', 'bs', 'amp', 'cphase', 'cphase_diag', 'camp', 'logcamp', 'logcamp_diag']
DATATERMS_POL = ['pvis', 'm', 'vvis']
POLARIZATION_MODES = ['P', 'QU', 'IP', 'IQU', 'V', 'IV', 'IQUV', 'IPV']  # TODO: treatment of V may be inconsistent

# Regularizer term names recognized by the regularizer dispatchers.
# Imported by ehtim.imager for backward compatibility.
REGULARIZERS = ['gs', 'tv', 'tvlog', 'tv2', 'tv2log', 'l1', 'l1w', 'lA', 'patch',
                'flux', 'cm', 'simple', 'compact', 'compact2', 'rgauss']
REGULARIZERS_POL = ['msimple', 'hw', 'ptv', 'ptv2', 'l1v', 'l2v', 'vtv', 'vtv2', 'vflux']

REGULARIZERS_ALLFREQS_I = ['flux_mf']
REGULARIZERS += REGULARIZERS_ALLFREQS_I

REGULARIZERS_SPECIND = ['l2_alpha', 'tv_alpha']
REGULARIZERS_CURV = ['l2_beta', 'tv_beta']
REGULARIZERS_SPECIND_P = ['l2_alphap', 'tv_alphap']
REGULARIZERS_CURV_P = ['l2_betap', 'tv_betap']
REGULARIZERS_RM = ['l2_rm', 'tv_rm']
REGULARIZERS_CM = ['l2_cm', 'tv_cm']
REGULARIZERS_ISPECTRAL = REGULARIZERS_SPECIND + REGULARIZERS_CURV
REGULARIZERS_POLSPECTRAL = REGULARIZERS_SPECIND_P + REGULARIZERS_CURV_P + REGULARIZERS_RM + REGULARIZERS_CM
REGULARIZERS_SPECTRAL = REGULARIZERS_ISPECTRAL + REGULARIZERS_POLSPECTRAL

# What the jax backend covers. 'fast' has no jaxified kernels, so it dies once a value is
# traced; the _diag closures never reach a kernel at all, since their ragged dtype=object
# data is rejected by device_put. 'logamp' is numpy-only but is a valid dispatch key.
JAX_TTYPES = ['direct', 'nfft']
JAX_UNSUPPORTED_DATATERMS = ['cphase_diag', 'logamp', 'logcamp_diag']

# Default initial-polarization parameters used when init image has no Q/U/V.
MEANPOL_INIT = 0.2     # mean polarization fraction
SIGMAPOL_INIT = 1.e-2  # perturbation scale

# Random floor used when embedding masked images for the chi^2 terms (fast/nfft only); it has
# no effect because these calls leave clipfloor at 0
EMBED_RANDOMFLOOR = True

# `logamp` aliases `amp` (same data product). Pol dtypes have no `fast`.
_CHISQDATA_DISPATCH = {
    'vis':          {'direct': imutils.chisqdata_vis,
                     'fast':   imutils.chisqdata_vis_fft,
                     'nfft':   imutils.chisqdata_vis_nfft},
    'amp':          {'direct': imutils.chisqdata_amp,
                     'fast':   imutils.chisqdata_amp_fft,
                     'nfft':   imutils.chisqdata_amp_nfft},
    'logamp':       {'direct': imutils.chisqdata_amp,
                     'fast':   imutils.chisqdata_amp_fft,
                     'nfft':   imutils.chisqdata_amp_nfft},
    'bs':           {'direct': imutils.chisqdata_bs,
                     'fast':   imutils.chisqdata_bs_fft,
                     'nfft':   imutils.chisqdata_bs_nfft},
    'cphase':       {'direct': imutils.chisqdata_cphase,
                     'fast':   imutils.chisqdata_cphase_fft,
                     'nfft':   imutils.chisqdata_cphase_nfft},
    'cphase_diag':  {'direct': imutils.chisqdata_cphase_diag,
                     'fast':   imutils.chisqdata_cphase_diag_fft,
                     'nfft':   imutils.chisqdata_cphase_diag_nfft},
    'camp':         {'direct': imutils.chisqdata_camp,
                     'fast':   imutils.chisqdata_camp_fft,
                     'nfft':   imutils.chisqdata_camp_nfft},
    'logcamp':      {'direct': imutils.chisqdata_logcamp,
                     'fast':   imutils.chisqdata_logcamp_fft,
                     'nfft':   imutils.chisqdata_logcamp_nfft},
    'logcamp_diag': {'direct': imutils.chisqdata_logcamp_diag,
                     'fast':   imutils.chisqdata_logcamp_diag_fft,
                     'nfft':   imutils.chisqdata_logcamp_diag_nfft},
    'pvis':         {'direct': polutils.chisqdata_pvis,
                     'nfft':   polutils.chisqdata_pvis_nfft},
    'm':            {'direct': polutils.chisqdata_m,
                     'nfft':   polutils.chisqdata_m_nfft},
    'vvis':         {'direct': polutils.chisqdata_vvis,
                     'nfft':   polutils.chisqdata_vvis_nfft},
}

# _diag leaves index the gridded image directly per-baseline; their `fast`
# variants take imvec rather than the pre-FFT'd vis_arr.
_DIAG_DTYPES = frozenset({'cphase_diag', 'logcamp_diag'})

# Pol dtypes have no `fast`; entries are (chisq_fn, chisqgrad_fn).
_CHISQ_DISPATCH = {
    'vis':          {'is_pol': False,
                     'direct': (imutils.chisq_vis,          imutils.chisqgrad_vis),
                     'fast':   (imutils.chisq_vis_fft,      imutils.chisqgrad_vis_fft),
                     'nfft':   (imutils.chisq_vis_nfft,     imutils.chisqgrad_vis_nfft)},
    'amp':          {'is_pol': False,
                     'direct': (imutils.chisq_amp,          imutils.chisqgrad_amp),
                     'fast':   (imutils.chisq_amp_fft,      imutils.chisqgrad_amp_fft),
                     'nfft':   (imutils.chisq_amp_nfft,     imutils.chisqgrad_amp_nfft)},
    'logamp':       {'is_pol': False,
                     'direct': (imutils.chisq_logamp,       imutils.chisqgrad_logamp),
                     'fast':   (imutils.chisq_logamp_fft,   imutils.chisqgrad_logamp_fft),
                     'nfft':   (imutils.chisq_logamp_nfft,  imutils.chisqgrad_logamp_nfft)},
    'bs':           {'is_pol': False,
                     'direct': (imutils.chisq_bs,           imutils.chisqgrad_bs),
                     'fast':   (imutils.chisq_bs_fft,       imutils.chisqgrad_bs_fft),
                     'nfft':   (imutils.chisq_bs_nfft,      imutils.chisqgrad_bs_nfft)},
    'cphase':       {'is_pol': False,
                     'direct': (imutils.chisq_cphase,       imutils.chisqgrad_cphase),
                     'fast':   (imutils.chisq_cphase_fft,   imutils.chisqgrad_cphase_fft),
                     'nfft':   (imutils.chisq_cphase_nfft,  imutils.chisqgrad_cphase_nfft)},
    'cphase_diag':  {'is_pol': False,
                     'direct': (imutils.chisq_cphase_diag,      imutils.chisqgrad_cphase_diag),
                     'fast':   (imutils.chisq_cphase_diag_fft,  imutils.chisqgrad_cphase_diag_fft),
                     'nfft':   (imutils.chisq_cphase_diag_nfft, imutils.chisqgrad_cphase_diag_nfft)},
    'camp':         {'is_pol': False,
                     'direct': (imutils.chisq_camp,         imutils.chisqgrad_camp),
                     'fast':   (imutils.chisq_camp_fft,     imutils.chisqgrad_camp_fft),
                     'nfft':   (imutils.chisq_camp_nfft,    imutils.chisqgrad_camp_nfft)},
    'logcamp':      {'is_pol': False,
                     'direct': (imutils.chisq_logcamp,      imutils.chisqgrad_logcamp),
                     'fast':   (imutils.chisq_logcamp_fft,  imutils.chisqgrad_logcamp_fft),
                     'nfft':   (imutils.chisq_logcamp_nfft, imutils.chisqgrad_logcamp_nfft)},
    'logcamp_diag': {'is_pol': False,
                     'direct': (imutils.chisq_logcamp_diag,      imutils.chisqgrad_logcamp_diag),
                     'fast':   (imutils.chisq_logcamp_diag_fft,  imutils.chisqgrad_logcamp_diag_fft),
                     'nfft':   (imutils.chisq_logcamp_diag_nfft, imutils.chisqgrad_logcamp_diag_nfft)},
    'pvis':         {'is_pol': True,
                     'direct': (polutils.chisq_p,           polutils.chisqgrad_p),
                     'nfft':   (polutils.chisq_p_nfft,      polutils.chisqgrad_p_nfft)},
    'm':            {'is_pol': True,
                     'direct': (polutils.chisq_m,           polutils.chisqgrad_m),
                     'nfft':   (polutils.chisq_m_nfft,      polutils.chisqgrad_m_nfft)},
    'vvis':         {'is_pol': True,
                     'direct': (polutils.chisq_vvis,        polutils.chisqgrad_vvis),
                     'nfft':   (polutils.chisq_vvis_nfft,   polutils.chisqgrad_vvis_nfft)},
}


# Dispatch table: regname -> (value_fn, grad_fn, family).
# Each entry points at a `reg_X` / `reggrad_X` wrapper in the regularizer's home
# file (imager_utils / pol_imager_utils / multifreq_imager_utils). The wrappers
# share a uniform (imvec_or_imarr, mask, **kwargs) signature and own their
# embed-pre / mask-post-slice logic. family is informational for compute_reg_dict
# to decide how to slice the imcur input and how to bundle the gradient back
# into a multi-Stokes shape when the imager runs in polarization mode.
_REGULARIZER_DISPATCH = {
    # Stokes-I (REGULARIZERS)
    'flux':     (imutils.reg_flux,     imutils.reggrad_flux,     'stokes_i'),
    # flux_mf shares the flux machinery; compute_reg_dict strips '_mf' and
    # loops over frequencies, but direct callers still need to resolve the name.
    'flux_mf':  (imutils.reg_flux,     imutils.reggrad_flux,     'stokes_i'),
    'simple':   (imutils.reg_simple,   imutils.reggrad_simple,   'stokes_i'),
    'l1':       (imutils.reg_l1,       imutils.reggrad_l1,       'stokes_i'),
    'l1w':      (imutils.reg_l1w,      imutils.reggrad_l1w,      'stokes_i'),
    'lA':       (imutils.reg_lA,       imutils.reggrad_lA,       'stokes_i'),
    'gs':       (imutils.reg_gs,       imutils.reggrad_gs,       'stokes_i'),
    'patch':    (imutils.reg_patch,    imutils.reggrad_patch,    'stokes_i'),
    'cm':       (imutils.reg_cm,       imutils.reggrad_cm,       'stokes_i'),
    'tv':       (imutils.reg_tv,       imutils.reggrad_tv,       'stokes_i'),
    'tvlog':    (imutils.reg_tvlog,    imutils.reggrad_tvlog,    'stokes_i'),
    'tv2':      (imutils.reg_tv2,      imutils.reggrad_tv2,      'stokes_i'),
    'tv2log':   (imutils.reg_tv2log,   imutils.reggrad_tv2log,   'stokes_i'),
    'compact':  (imutils.reg_compact,  imutils.reggrad_compact,  'stokes_i'),
    'compact2': (imutils.reg_compact2, imutils.reggrad_compact2, 'stokes_i'),
    'rgauss':   (imutils.reg_rgauss,   imutils.reggrad_rgauss,   'stokes_i'),
    # Pol (REGULARIZERS_POL): operate on a (4, nimage) imarr.
    'msimple':  (polutils.reg_msimple, polutils.reggrad_msimple, 'pol'),
    'hw':       (polutils.reg_hw,      polutils.reggrad_hw,      'pol'),
    'ptv':      (polutils.reg_ptv,     polutils.reggrad_ptv,     'pol'),
    'ptv2':     (polutils.reg_ptv2,    polutils.reggrad_ptv2,    'pol'),
    'vflux':    (polutils.reg_vflux,   polutils.reggrad_vflux,   'pol'),
    'l1v':      (polutils.reg_l1v,     polutils.reggrad_l1v,     'pol'),
    'l2v':      (polutils.reg_l2v,     polutils.reggrad_l2v,     'pol'),
    'vtv':      (polutils.reg_vtv,     polutils.reggrad_vtv,     'pol'),
    'vtv2':     (polutils.reg_vtv2,    polutils.reggrad_vtv2,    'pol'),
    # Multifrequency (REGULARIZERS_SPECTRAL): all `l2_*` names share one wrapper,
    # all `tv_*` names share another. compute_reg_dict pulls the right slot from
    # imcur via mfutils.spectral_slot before passing the 1D vector through.
    **{name: (mfutils.reg_l2_spec, mfutils.reggrad_l2_spec, 'mf')
       for name in REGULARIZERS_SPECIND + REGULARIZERS_CURV + REGULARIZERS_SPECIND_P
                   + REGULARIZERS_CURV_P + REGULARIZERS_RM + REGULARIZERS_CM
       if name.startswith('l2_')},
    **{name: (mfutils.reg_tv_spec, mfutils.reggrad_tv_spec, 'mf')
       for name in REGULARIZERS_SPECIND + REGULARIZERS_CURV + REGULARIZERS_SPECIND_P
                   + REGULARIZERS_CURV_P + REGULARIZERS_RM + REGULARIZERS_CM
       if name.startswith('tv_')},
}


class ImagerInitState(NamedTuple):
    """Solver-ready state produced by compute_init_state.

    Each field corresponds to an Imager._* attribute consumed by
    compute_objective / compute_objective_grad.
    """
    init_arr: np.ndarray         # multi-D, solver space
    init_vec: np.ndarray         # 1D packed solver vector
    prior_arr: np.ndarray        # multi-D, physical space
    data_tuples: dict            # keyed by dname or f"{dname}_{i}"
    embed_mask: np.ndarray       # boolean
    coord_matrix: np.ndarray     # pixel-coord companion to embed_mask
    logfreqratio_list: np.ndarray  # log(nu_i / reffreq)
    nimage: int                  # number of active pixels = sum(embed_mask)
    which_solve: np.ndarray      # int 0/1 flags
    reffreq: float               # may be re-bound to init.rf when mf=True


class RegParams(NamedTuple):
    """Bundle of regularizer parameters passed to compute_reg_dict / compute_reggrad_dict.

    Built once per imager run by Imager._regparams() and forwarded into each
    regularizer function via ``**reg_params._asdict()``. Regularizer functions
    take what they need from this bundle; extra fields are ignored via their
    trailing ``**kwargs``.

    Field groups:
      Image scale          : flux, pflux, vflux
      Image geometry       : xdim, ydim, psize, beam_size
      Multifrequency       : mf_flux
      Term-specific kwargs : major, minor, PA, alpha_A, epsilon_tv
    """
    flux: float
    pflux: float | None
    vflux: float | None
    xdim: int
    ydim: int
    psize: float
    beam_size: float
    mf_flux: list | None         # length n_obs when REGULARIZERS_ALLFREQS_I active
    major: float
    minor: float
    PA: float
    alpha_A: float
    epsilon_tv: float


class DataWeighting(NamedTuple):
    """Bundle of data-weighting parameters passed to compute_data_tuples.

    Built once per imager run by Imager._data_weighting_params() and forwarded
    into compute_data_tuples, which reads its fields directly.

    Field groups:
      Closure-set selection   : maxset
      Noise corrections       : debias, systematic_noise, systematic_cphase_noise
      SNR filtering           : snrcut
      Weighting scheme        : weighting
      UV closure-phase filter : cp_uv_min
    """
    maxset: bool                    # use the maximal independent set of closure quantities
    debias: bool                    # apply noise-bias correction to visibility amplitudes
    snrcut: dict                    # per-data-term SNR threshold (dname -> float)
    weighting: str                  # baseline weighting scheme ('natural', 'uniform')
    systematic_noise: float | dict  # fractional sys-noise added in quadrature, or a per-site dict
    systematic_cphase_noise: float  # absolute sys-noise added in quadrature to closure phases (deg)
    cp_uv_min: float | bool         # minimum UV-separation cut on closure phases (False = no cut)


class FourierGridParams(NamedTuple):
    """Bundle of Fourier-grid parameters used by ttype='fast' and ttype='nfft'.

    These configure the gridding kernel + grid padding + interpolation order
    shared between the FFT and NFFT transform paths. Built once per imager
    run by Imager._fft_params() and passed into compute_data_tuples.

    Field groups:
      Grid           : fft_pad_factor
      Gridding kernel: fft_conv_func, fft_gridder_prad
      Interpolation  : fft_interp_order
      NFFT accuracy  : nfft_eps
      NFFT threading : nfft_nthreads
    """
    fft_pad_factor: float    # zero-padding factor for the Fourier grid (typical: 2)
    fft_conv_func: str       # gridding convolution kernel ('gaussian', 'pillbox', ...)
    fft_gridder_prad: float  # gridding kernel half-support in pixels
    fft_interp_order: int    # interpolation order for grid-sample lookups
    nfft_eps: float          # requested NFFT relative accuracy (finufft eps)
    nfft_nthreads: int       # threads finufft may use per transform (0 = its own choice)


class MfConfig(NamedTuple):
    """Multifrequency solver configuration bundled inside ImagerConfig.

    Carries the spectral-expansion orders read by compute_which_solve and
    related multifrequency dispatch code paths. Unused when ImagerConfig.mf
    is False, but always populated with defaults.

    Field groups:
      Spectral expansion : mf_order, mf_order_pol
      RM / CM solves     : mf_rm, mf_cm
    """
    mf_order: int      # spectral-index expansion order for Stokes I (0=off, 1=alpha, 2=alpha+beta)
    mf_order_pol: int  # spectral-index expansion order for polarization (0 / 1 / 2)
    mf_rm: int         # solve for Faraday rotation measure (0=off, 1=on)
    mf_cm: int         # solve for Faraday conversion measure (0=off, 1=on)


class ImagerConfig(NamedTuple):
    """Static imaging configuration bundled at Imager construction.

    Replaces the flat self.pol_next / self.transform_next / self._ttype /
    self.mf_next / self.mf_* attrs on the Imager class. Crosses into every
    backend function that previously took these as individual args.

    Field groups:
      Polarization   : pol, transforms
      Transform type : ttype
      Multifrequency : mf, mf_config (nested MfConfig)

    JAX note: the config holds strings, which jax cannot trace, so pass it as a static
    argument when jitting (``static_argnames=('config',)``). Static arguments must be
    hashable, so convert ``transforms`` (an array) first:
    ``config._replace(transforms=tuple(config.transforms))``.
    """
    pol: str                       # imager polarization mode ('I', 'IP', 'IV', 'IPV', 'QU', ...)
    transforms: Sequence[str]      # bounded-value transform stack applied to imcur (e.g. ['log', 'mcv'])
    ttype: str                     # Fourier transform type ('direct', 'fast', 'nfft')
    mf: bool                       # multifrequency-imaging master flag
    mf_config: MfConfig            # nested multifrequency expansion config


def pack_imarr(imarr, which_solve):
    """pack image array imarr into 1D array vec for minimizaiton
       ignore quantities not solved for
    """
    imarrdim = len(imarr.shape)
    if imarrdim==2:
        nsolve = imarr.shape[0]
        nimage = imarr.shape[1]
    elif imarrdim==1:
        nsolve = 1
        nimage = imarr.shape[0]
        imarr = imarr.reshape((nsolve,nimage))
    else:
        raise Exception("in pack_imarr, imarr should have one or two dimensions!")

    if nsolve != len(which_solve):
        raise Exception("in pack_imarr, imarr has inconsistent shape with which_solve!")

    blocks = [imarr[kk] for kk in range(nsolve) if which_solve[kk] != 0]
    vec = np.concatenate(blocks) if blocks else np.array([])

    return vec


def unpack_imarr(vec, init_arr, which_solve):
    """Unpack minimized 1D vector `vec` into a multi-D array.

    For each Stokes / spectral slot k:
      - if which_solve[k] == 1, take the next nimage values from `vec`;
      - if which_solve[k] == 0, fall back to `init_arr[k]` (the *initial*
        image, NOT a regularizer prior).
    """
    xp = array_namespace(vec)

    imarrdim = len(init_arr.shape)
    if imarrdim==2:
        nsolve = init_arr.shape[0]
        nimage = init_arr.shape[1]
    elif imarrdim==1:
        nsolve = 1
        nimage = init_arr.shape[0]
        init_arr = init_arr.reshape((nsolve, nimage))
    else:
        raise Exception("in unpack_imarr, init_arr should have one or two dimensions !")

    if nsolve != len(which_solve):
        raise Exception("in unpack_imarr, init_arr has inconsistent shape with which_solve!")

    # Build the rows then stack, rather than np.empty + in-place assignment, so
    # jax.grad/jit can trace through: solved slots take the next nimage values of
    # `vec`, not-solved slots fall back to the initial image. On numpy this is
    # identical to the old buffer-fill; on jax the host init_arr rows promote to
    # constants alongside the traced vec slices.
    imct = 0
    rows = []
    for kk in range(nsolve):
        if which_solve[kk]==0:
            rows.append(init_arr[kk])
        else:
            rows.append(vec[imct*nimage:(imct+1)*nimage])
            imct += 1
    imarr = xp.stack(rows)

    if imarrdim==1:
        imarr = imarr[0]
    return imarr


def transform_imarr(imarr, transforms, which_solve):
    """Apply transformation from solver to physical values for all polarizations"""
    if ('polcv' in transforms):
        if ('vcv' in transforms) or ('mcv' in transforms):
            raise Exception("'mcv' and 'vcv' are not compatible with 'polcv' image transforms!")
    elif ('vcv' in transforms) and ('mcv' in transforms):
        raise Exception("'mcv' and 'vcv' are not compatible with each other in image transforms!")

    imarrdim = len(imarr.shape)
    if imarrdim==2:
        nimage = imarr.shape[0]
    elif imarrdim==1:
        nimage = 1

    if nimage==1 or nimage==3:
        pol_which_solve = np.array((1,0,0,0)) # single polarization imaging
    elif nimage==4:
        pol_which_solve = which_solve         # single-frequency, multi-polarization imaging
    elif nimage==10:
        pol_which_solve = which_solve[0:4]    # multi-frequency, multi-polarization imaging
    else:
        raise Exception("transform_imarr requires imarr.shape[0] be either 1, 3, 4, or 10!")

    xp = array_namespace(imarr)
    if nimage==1:  # single-pol Stokes I: functional so jax.grad/jit can trace it
        return xp.exp(imarr) if ('log' in transforms) else imarr.copy()

    # pol / mf (nimage 3, 4, 10): functional (stack/concatenate) so jax can trace.
    if nimage==3:  # multifrequency Stokes I: log on I only
        if 'log' in transforms:
            return xp.stack([xp.exp(imarr[0]), imarr[1], imarr[2]])
        return imarr.copy()

    # Build the 4 Stokes rows (log on I, then polcv/mcv/vcv), keeping any trailing
    # multifrequency rows (4:nimage) unchanged.
    row0 = xp.exp(imarr[0]) if (pol_which_solve[0]==1 and ('log' in transforms)) else imarr[0]
    pol_in = xp.stack([row0, imarr[1], imarr[2], imarr[3]])
    if (pol_which_solve[1]==1 and pol_which_solve[3]==1 and ('polcv' in transforms)):
        pol_out = polutils.polcv(pol_in)
    elif (pol_which_solve[1]==1) and ('mcv' in transforms):
        pol_out = polutils.mcv(pol_in)
    elif (pol_which_solve[3]==1) and ('vcv' in transforms):
        pol_out = polutils.vcv(pol_in)
    else:
        pol_out = pol_in

    if nimage==4:
        return pol_out
    return xp.concatenate([pol_out, imarr[4:nimage]])

def transform_imarr_inverse(imarr, transforms, which_solve):
    """Apply inverse transformation from physical to solver values for all polarizations"""
    if ('polcv' in transforms):
        if ('vcv' in transforms) or ('mcv' in transforms):
            raise Exception("'mcv' and 'vcv' are not compatible with 'polcv' image transforms!")
    elif ('vcv' in transforms) and ('mcv' in transforms):
        raise Exception("'mcv' and 'vcv' are not compatible with each other in image transforms!")

    imarrdim = len(imarr.shape)
    if imarrdim==2:
        nimage = imarr.shape[0]
    elif imarrdim==1:
        nimage = 1

    if nimage==1 or nimage==3:
        pol_which_solve = np.array((1,0,0,0)) # single polarization imaging
    elif nimage==4:
        pol_which_solve = which_solve         # single-frequency, multi-polarization imaging
    elif nimage==10:
        pol_which_solve = which_solve[0:4]    # multi-frequency, multi-polarization imaging
    else:
        raise Exception("transform_imarr requires imarr.shape[0] be either 1, 3, 4, or 10!")

    outarr = imarr.copy()
    if nimage==1 and ('log' in transforms):
        outarr = np.log(imarr)
    elif nimage==3 and ('log' in transforms):
        outarr[0] = np.log(outarr[0])
    else:

        if pol_which_solve[0]==1 and ('log' in transforms):  # full polarization, including stokes I imaging
            outarr[0] = np.log(outarr[0])

        if (pol_which_solve[1]==1 and pol_which_solve[3]==1 and ('polcv' in transforms)):
            outarr[0:4] = polutils.polcv_r(outarr[0:4])
        elif pol_which_solve[1]==1 and ('mcv' in transforms):
            outarr[0:4] = polutils.mcv_r(outarr[0:4])
        elif pol_which_solve[3]==1 and ('vcv' in transforms):
            outarr[0:4] = polutils.vcv_r(outarr[0:4])

    return outarr

def transform_gradients(gradarr, imarr, transforms, which_solve):
    """Apply chain rule gradients for solver values for all polarizations.

    gradarr is objective func gradients w/r/t physical variables.
    imarr is the current image in solver variables.
    transforms lists the active solver transforms: 'log' applies the
    imvec = exp(x) chain rule, 'mcv'/'vcv'/'polcv' the polarization ones.
    which_solve is the per-Stokes solve mask, used only for multi-polarization
    imarr (nimage 4 or 10); for single-Stokes / single-pol (nimage 1 or 3) it is
    ignored (treated as (1,0,0,0)).
    """

    if ('polcv' in transforms):
        if ('vcv' in transforms) or ('mcv' in transforms):
            raise Exception("'mcv' and 'vcv' are not compatible with 'polcv' image transforms!")
    elif ('vcv' in transforms) and ('mcv' in transforms):
        raise Exception("'mcv' and 'vcv' are not compatible with each other in image transforms!")

    imarrdim = len(imarr.shape)
    if imarrdim==2:
        nimage = imarr.shape[0]
    elif imarrdim==1:
        nimage = 1

    if nimage==1 or nimage==3:
        pol_which_solve = np.array((1,0,0,0)) # single polarization imaging
    elif nimage==4:
        pol_which_solve = which_solve         # single-frequency, multi-polarization imaging
    elif nimage==10:
        pol_which_solve = which_solve[0:4]    # multi-frequency, multi-polarization imaging
    else:
        raise Exception("transform_imarr requires imarr.shape[0] be either 1, 3, 4, or 10!")

    outarr = gradarr.copy()
    if nimage==1 and ('log' in transforms):
        outarr = np.exp(imarr) * gradarr
    elif nimage==3 and ('log' in transforms):
        outarr[0] = np.exp(imarr[0]) * gradarr[0]
    else:

        if pol_which_solve[0]==1 and ('log' in transforms):  # full polarization, including stokes I imaging
            outarr[0] = np.exp(imarr[0]) * gradarr[0]

        # Polarimetric chain rule. mcv (m-only) and vcv (V-only) are legacy
        # single-axis parametrizations of the polarization sphere; polcv
        # parametrizes (rho, psi) jointly and is the preferred form for full
        # multi-Stokes imaging going forward. See polutils.{polcv,mcv,vcv}_grad
        # docstrings for the per-transform Jacobian.
        # Each *_grad returns shape (3, ...) so outarr[0] (the log term above) survives.
        if (pol_which_solve[1]==1 and pol_which_solve[3]==1 and ('polcv' in transforms)):
            outarr[1:4] = polutils.polcv_grad(imarr[0:4], gradarr[0:4])
        elif (pol_which_solve[1]==1) and ('mcv' in transforms):
            outarr[1:4] = polutils.mcv_grad(imarr[0:4], gradarr[0:4])
        elif (pol_which_solve[3]==1) and ('vcv' in transforms):
            outarr[1:4] = polutils.vcv_grad(imarr[0:4], gradarr[0:4])

    return outarr


# Multifrequency pol imarr layout: 4 physical rows then 6 spectral ones. Each spectral row
# reaches the objective only through the physical slot listed here.
MF_POL_ROWS = 10
MF_SPECTRAL_ROWS = {0: slice(4, 6),   # alpha, beta   -> I
                    1: slice(6, 8),   # alpha_pol, beta_pol -> rho
                    2: slice(8, 9)}   # rm            -> phi


def physical_grad_slots(which_solve, transforms):
    """Physical gradout slots the gradient kernels must fill, given the DOF mask.

    Polarimetric kernels return four physical gradients (I, rho, chi, psi), even
    when which_solve also contains multifrequency spectral rows. Spectral rows
    need the physical slot they depend on, and mcv/vcv couple rho and psi.
    Keep this mask in sync with transform_gradients and mf_all_grads_chain.

    The transform <-> pol-mode pairing this branches on (mcv for P/QU/IP/IQU,
    vcv for V/IV, polcv for IPV/IQUV) is enforced in validate_params, so the
    mcv/vcv checks here are unambiguous and mutually exclusive.

    Parameters
    ----------
    which_solve : sequence of int
        Full solved-DOF mask: 1 or 3 rows for Stokes I, 4 for single-frequency
        polarization, and 10 for multifrequency polarization.
    transforms : sequence of str
        Active change-of-variables names; only 'mcv' and 'vcv' widen the mask.

    Returns
    -------
    mask : np.ndarray of int
        Physical slots the gradient kernel must populate; length 4 for a
        polarization mode.
    """
    solve = np.asarray(which_solve)
    mask = np.array(solve[:4] if len(solve) == MF_POL_ROWS else solve, dtype=int)
    # Cross-coupling only exists for the full 4-wide Stokes block. Single-pol
    # (Stokes-I, possibly mf with [I, alpha, beta]) has no rho/psi DOFs to
    # couple -- and may carry 'mcv' in transforms inertly, so the transform
    # check alone is not enough. Mirror transform_gradients' shape gating.
    if len(mask) < 4:
        return mask
    if len(solve) == MF_POL_ROWS:
        for slot, rows in MF_SPECTRAL_ROWS.items():
            if np.any(solve[rows]):
                mask[slot] = 1
    if 'mcv' in transforms and solve[1]:     # m' (slot 1) -> rho AND psi
        mask[1] = 1
        mask[3] = 1
    elif 'vcv' in transforms and solve[3]:   # v' (slot 3) -> rho AND psi
        mask[1] = 1
        mask[3] = 1
    return mask


def make_initarr(image, mask, norm_init=False, flux=1,
                 mf=False, pol=False,
                 randompol_lin=False, randompol_circ=False,
                 meanpol=0.2, sigmapol=1.e-2, seed=0):
    """Make initial image array from image object, or initialize with default values.

    `seed` seeds the random polarization initialization (used only when randompol_lin or
    randompol_circ is set), so a run can be made reproducible or deliberately varied.
    """
    # set initial and prior images
    init_I = image.imvec[mask]
    nimage = len(init_I)

    if norm_init:
        normfac = flux / (np.sum(init_I))
        init_I = normfac * init_I
    else:
        normfac = 1

    # TODO -- apply a floor to init_I?

    # single-frequency, single-polarization
    if not(pol) and not(mf):
        initarr = np.array(init_I)

    # polarization
    if pol:
        if len(image.qvec):
            init_q = normfac*image.qvec[mask]
        else:
            init_q = np.zeros(nimage)
        if len(image.uvec):
            init_u = normfac*image.uvec[mask]
        else:
            init_u = np.zeros(nimage)
        if len(image.vvec):
            init_v = normfac*image.vvec[mask]
        else:
            init_v = normfac*np.zeros(nimage)

        init_P = np.sqrt(init_q**2 + init_u**2)

        init_rho = np.sqrt(init_q**2 + init_u**2 + init_v**2) / init_I
        init_phi = np.arctan2(init_u, init_q)
        init_psi = np.arctan2(init_v, init_P)

        # Caller (compute_init_state) decides when random-pol init applies.
        # Here we just honor the flag: True means "use random pol initialization
        # regardless of init image content"; False means "use init image's pol".
        pol_rng = np.random.default_rng(seed)  # seeded so the random pol init is reproducible
        if randompol_lin:
            print("Initializing linear polarization with 20% pol and random orientation!")
            init_rho = meanpol * (np.ones(nimage) + sigmapol * pol_rng.random(nimage))
            init_phi = np.zeros(nimage) + sigmapol * pol_rng.random(nimage)

        if randompol_circ:
            print("Initializing circular polarization with random values!")
            init_rho = meanpol * (np.ones(nimage) + sigmapol * pol_rng.random(nimage))
            init_psi = np.zeros(nimage) + sigmapol * pol_rng.random(nimage)

        if not(mf):
            initarr = np.array((init_I, init_rho, init_phi, init_psi))

    # multi-frequency
    if mf:
        if len(image.specvec):
            init_a = image.specvec[mask]
        else:
            init_a = np.zeros(nimage)

        if len(image.curvvec):
            init_b = image.curvvec[mask]
        else:
            init_b = np.zeros(nimage)

        # multi-frequency, multi-polarization
        if pol:
            if len(image.specvec_pol):
                init_ap = image.specvec_pol[mask]
            else:
                init_ap = np.zeros(nimage)

            if len(image.curvvec_pol):
                init_bp = image.curvvec_pol[mask]
            else:
                init_bp = np.zeros(nimage)

            # TODO what do we want to initialize RM and CM to?
            if len(image.rmvec):
                init_rm = image.rmvec[mask]
            else:
                init_rm = np.zeros(nimage)

            if len(image.cmvec):
                init_cm = image.cmvec[mask]
            else:
                init_cm = np.zeros(nimage)

            initarr = np.array((init_I, init_rho, init_phi, init_psi,
                                init_a, init_b, init_ap, init_bp,
                                init_rm, init_cm))

        else:
            initarr = np.array((init_I, init_a, init_b))

    return initarr


def validate_params(prior, init, config, dat_term_keys, reg_term_keys, freq_list):
    """Validate imager configuration. Raises Exception on bad config.

    Pure validator extracted from Imager.check_params. Exception messages
    are preserved verbatim from the original implementation.

    Parameters
    ----------
    prior, init : ehtim.image.Image
        Prior (regularizer reference) and initial-value images. Must share
        psize / xdim / ydim / rf / polrep.
    config : ImagerConfig
        Imager configuration bundle. See the ImagerConfig docstring for the
        field list. Reads pol, transforms, ttype, mf, mf_config.mf_order,
        mf_config.mf_order_pol.
    dat_term_keys, reg_term_keys : iterable of str
        Data term and regularizer term keys actually requested.
    freq_list : list of float
        Per-observation reference frequencies. For mf=True, must contain
        at least two distinct values.
    """
    pol = config.pol
    transforms = config.transforms
    ttype = config.ttype
    mf = config.mf
    mf_order = config.mf_config.mf_order
    mf_order_pol = config.mf_config.mf_order_pol

    if ((prior.psize != init.psize) or
        (prior.xdim != init.xdim) or
        (prior.ydim != init.ydim)):
        raise Exception("Initial image does not match dimensions of the prior image!")

    if (prior.rf != init.rf):
        raise Exception("Initial image does not have same frequency as prior image!")

    if (prior.polrep != init.polrep):
        raise Exception(
            "Initial image polrep does not match prior polrep!")

    if (prior.polrep == 'circ' and pol not in ['RR', 'LL']):
        raise Exception("Initial image polrep is 'circ': pol_next must be 'RR' or 'LL'")

    if (prior.polrep == 'stokes'
        and pol not in ['I', 'Q', 'U', 'V', 'P','IP','IQU','IV','IQUV','IPV']):
        raise Exception(
            "Initial image polrep is 'stokes': pol_next must be in 'I', 'Q', 'U', 'V', 'P','IP','IQU','IV','IQUV','IPV'!")

    if ('log' in transforms and pol in ['Q', 'U', 'V']):
        raise Exception("Cannot image Stokes Q, U, V with log image transformation!")

    if(pol in ['Q', 'U', 'V'] and
       ('gs' in reg_term_keys or 'simple' in reg_term_keys)):
        raise Exception(
            "'simple' and 'gs' regularizers do not work with Stokes Q, U, or V images!")

    if ttype not in ['fast', 'direct', 'nfft']:
        raise Exception("Possible ttype values are 'fast', 'direct','nfft'!")

    # Catch errors in multifrequency imaging setup
    if mf:
        if len(set(freq_list)) < 2:
            raise Exception("Must have observations at at least two frequencies for multifrequency imaging!")
        if mf_order not in [0,1,2]:
            raise Exception("mf_order must be in [0,1,2]!")

        if (pol in POLARIZATION_MODES):
            if pol not in ['P','QU']:
                raise Exception("Currently we only support pol_next=P for polarization multifrequency imaging!")
            if mf_order_pol not in [0,1,2]:
                raise Exception("mf_order_pol must be in [0,1,2]!")

    # Catch errors for polarimetric imaging setup
    if pol in POLARIZATION_MODES:
        if (pol in ['P', 'QU','IP','IQU']):
            if 'mcv' not in transforms:
                raise Exception(f"{pol} imaging requires 'mcv' transform!")
            if 'vcv' in transforms:
                raise Exception(f"Cannot do {pol} imaging with 'vcv' transform!")
            if 'polcv' in transforms:
                raise Exception(f"Cannot do {pol} imaging only with 'polcv' transform!")

        if (pol in ['V','IV']):
            if 'vcv' not in transforms:
                raise Exception(f"{pol} imaging requires 'vcv' transform!")
            if 'mcv' in transforms:
                raise Exception(f"Cannot do {pol} imaging only with 'mcv' transform!")
            if 'polcv' in transforms:
                raise Exception(f"Cannot do {pol} imaging only with 'polcv' transform!")

        if pol in ['IPV','IQUV']:
            if 'polcv' not in transforms:
                raise Exception("Linear+Circular polarization imaging requires 'polcv' transform!")

        if (ttype not in ["direct", "nfft"]):
            raise Exception("FFT not yet implemented in polarimetric imaging -- use NFFT!")

    # catch errors in general imaging setup
    if mf:
        if pol in POLARIZATION_MODES:
            if 'I' in pol:
                rlist = REGULARIZERS + REGULARIZERS_POL + REGULARIZERS_SPECTRAL
                dlist = DATATERMS + DATATERMS_POL
            else:
                rlist = REGULARIZERS_POL + REGULARIZERS_POLSPECTRAL + REGULARIZERS_ALLFREQS_I
                dlist = DATATERMS_POL
        else:
            rlist = REGULARIZERS + REGULARIZERS_ISPECTRAL
            dlist = DATATERMS
    else:
        if pol in POLARIZATION_MODES:
            if 'I' in pol:
                rlist = REGULARIZERS + REGULARIZERS_POL
                dlist = DATATERMS + DATATERMS_POL
            else:
                rlist = REGULARIZERS_POL
                dlist = DATATERMS_POL
        else:
            rlist = REGULARIZERS
            dlist = DATATERMS

    dt_here = False
    dt_type = True
    for term in sorted(dat_term_keys):
        if (term is not None) and (term is not False):
            dt_here = True
        if not ((term in dlist) or (term is False)):
            dt_type = False

    st_here = False
    st_type = True
    for term in sorted(reg_term_keys):
        if (term is not None) and (term is not False):
            st_here = True
        if not ((term in rlist) or (term is False)):
            st_type = False

    if not dt_here:
        raise Exception("Must have at least one data term!")
    if not st_here:
        raise Exception("Must have at least one regularizer term!")
    if not dt_type:
        raise Exception("Invalid data term: valid data terms are: " + ','.join(dlist))
    if not st_type:
        raise Exception("Invalid regularizer: valid regularizers are: " + ','.join(rlist))


def validate_limits(prior, obslist, pol, flux, mf_flux):
    """Check image-grid vs observation uv-coverage and flux limits.

    Returns a list of warning strings (does not print). Caller is
    responsible for emitting the warnings. Pure function.

    Parameters
    ----------
    prior : ehtim.image.Image
        Image whose psize / xdim / ydim define the uv-resolution and FOV.
    obslist : iterable of ehtim.obsdata.Obsdata
        Observations whose uv-distances are compared against the grid.
    pol : str
        Polarization mode. Flux-vs-maxamp warnings only fire for total-flux
        pols ('I', 'RR', 'LL').
    flux : float
        Specified total flux used as a fallback when mf_flux does not match
        the number of observations.
    mf_flux : iterable of float
        Per-observation flux overrides for multifrequency imaging. Used
        instead of `flux` when len(mf_flux) == len(obslist).

    Returns
    -------
    list of str
        One warning string per offending (obs, condition) pair. Empty if
        the grid and flux are consistent with all observations.
    """
    warnings = []
    uvmax = 1.0 / prior.psize
    uvmin = 1.0 / (prior.psize * np.max((prior.xdim, prior.ydim)))
    obslist = list(obslist)
    use_mf_flux = len(mf_flux) == len(obslist)
    for i, obs in enumerate(obslist):
        uvdists = obs.unpack('uvdist')['uvdist']
        maxbl = np.max(uvdists)
        minbl = np.max(uvdists[uvdists > 0])

        if uvmax < maxbl:
            warnings.append(
                "Warning! Pixel size is larger than smallest spatial wavelength for freq %.1f GHz!"
                % (obs.rf / 1.e9)
            )
        if uvmin > minbl:
            warnings.append(
                "Warning! Field of View is smaller than largest nonzero spatial wavelength for freq %.1f GHz!"
                % (obs.rf / 1.e9)
            )

        if pol in ['I', 'RR', 'LL']:
            maxamp = np.max(np.abs(obs.unpack('amp')['amp']))
            obs_flux = mf_flux[i] if use_mf_flux else flux
            if obs_flux > 1.2 * maxamp:
                warnings.append(
                    f"Warning! Specified flux {obs_flux:.1f} is > 120% of "
                    f"maximum visibility amplitude for freq {obs.rf/1.e9:.1f} GHz!"
                )
            if obs_flux < .8 * maxamp:
                warnings.append(
                    f"Warning! Specified flux {obs_flux:.1f} is < 80% of "
                    f"maximum visibility amplitude for freq {obs.rf/1.e9:.1f} GHz!"
                )
    return warnings


def compute_logfreqratios(freq_list, reffreq):
    """Log-frequency ratios for multi-frequency imaging.

    Parameters
    ----------
    freq_list : list of float
        Reference frequencies (Hz) of each observation in the obslist.
    reffreq : float
        Reference frequency (Hz) of the multi-frequency image expansion.

    Returns
    -------
    np.ndarray
        log(nu_i / reffreq) for each nu_i in freq_list.
    """
    return np.array([np.log(nu / reffreq) for nu in freq_list])


def compute_which_solve(config):
    """Build the which-solve flag array indicating which Stokes / spectral
    parameter slots are optimized vs held fixed.

    Layout of the returned array:
        single-freq Stokes I:     [1]
        single-freq polarimetric: [I, rho, phi, psi]
        multi-freq Stokes I:      [1, alpha, beta]
        multi-freq polarimetric:  [I, rho, phi, psi, alpha, beta,
                                   alpha_p, beta_p, RM, CM]

    Parameters
    ----------
    config : ImagerConfig
        Bundled static imager config; reads pol, mf, and mf_config fields.

    Returns
    -------
    np.ndarray of int (0/1)
    """
    pol = config.pol
    mf = config.mf
    mf_order = config.mf_config.mf_order
    mf_order_pol = config.mf_config.mf_order_pol
    mf_rm = config.mf_config.mf_rm
    mf_cm = config.mf_config.mf_cm

    is_pol = pol in POLARIZATION_MODES

    if mf:
        # TODO: when we get to multifreq pol imaging, generalize this to
        # an arbitrary number of spectral terms (currently hard-coded to
        # alpha + beta). Likewise for the mf_order_pol branch below.
        if mf_order == 2:
            do_a, do_b = 1, 1
        elif mf_order == 1:
            do_a, do_b = 1, 0
        elif mf_order == 0:
            do_a, do_b = 0, 0
        else:
            raise Exception("Imager.mf_order must be 0, 1, or 2!")

        if is_pol:
            if mf_order_pol == 2:
                do_ap, do_bp = 1, 1
            elif mf_order_pol == 1:
                do_ap, do_bp = 1, 0
            elif mf_order_pol == 0:
                do_ap, do_bp = 0, 0
            else:
                raise Exception("Imager.mf_order_pol must be 0, 1, or 2!")

            do_rm = 1 if mf_rm else 0
            do_cm = 1 if mf_cm else 0
            do_i = 1 if 'I' in pol else 0

            # TODO: No Stokes V imaging for multifrequency yet
            do_rho = 1
            do_phi = 1
            do_psi = 0
            if not (('P' in pol) or ('QU' in pol)):
                raise Exception("Multifrequency polarization imaging currently requires pol_next=P!")
            if 'V' in pol:
                raise Exception("Stokes V not yet implemented in multifrequency polarization imaging!")

            return np.array([do_i, do_rho, do_phi, do_psi,
                             do_a, do_b, do_ap, do_bp,
                             do_rm, do_cm])

        return np.array([1, do_a, do_b])

    # single frequency
    if is_pol:
        do_i = 1 if 'I' in pol else 0
        if ('P' in pol) or ('QU' in pol):
            do_rho = 1
            do_phi = 1
        else:
            do_rho = 0
            do_phi = 0
        do_psi = 1 if 'V' in pol else 0
        return np.array([do_i, do_rho, do_phi, do_psi])

    return np.array([1])


def compute_chisqdata_term(obs, prior, mask, dtype, config, **kwargs):
    """Single chisqdata dispatcher unifying chisqdata + polchisqdata.

    Standard dtypes route to imutils.chisqdata_*; pol dtypes route to
    polutils.chisqdata_*. Mask handling is asymmetric across the legacy
    leaves (standard `fast`/`nfft` do not accept a mask param); this
    function hides that.

    Parameters
    ----------
    obs : ehtim.obsdata.Obsdata
    prior : ehtim.image.Image
    mask : np.ndarray of bool
        Embedding mask. Passed positionally to direct + pol-nfft helpers;
        ignored for standard fast/nfft (those helpers do not take mask).
    dtype : str
        Must be a key of _CHISQDATA_DISPATCH (12 dtypes).
    config : ImagerConfig
        Bundled imager config; reads ttype and pol fields.
    **kwargs
        Per-dtype tuning knobs forwarded to the leaf helper. See
        imager_utils.chisqdata for the standard kwarg list and
        pol_imager_utils.chisqdata_pvis_nfft for the FFT-related kwargs.

    Returns
    -------
    (data, sigma, A) tuple, same shape as the legacy chisqdata dispatchers.
    """
    ttype = config.ttype
    pol = config.pol

    if ttype not in ('direct', 'fast', 'nfft'):
        raise Exception("Possible ttype values are 'fast', 'direct', 'nfft'!")

    try:
        by_ttype = _CHISQDATA_DISPATCH[dtype]
    except KeyError:
        raise Exception(f"data term {dtype} not recognized!")

    if ttype not in by_ttype:
        raise Exception(f"ttype={ttype!r} not supported for dtype={dtype!r}")

    helper = by_ttype[ttype]
    is_pol = dtype in DATATERMS_POL

    # Standard data terms consume a single Stokes letter ('I'/'Q'/'U'/'V'). When
    # the imager is in a multi-Stokes mode (e.g. 'IP', 'IQUV'), the leaf needs
    # pol='I' to unpack Stokes-I visibilities; pol modes without 'I' (e.g. 'P')
    # are incompatible with standard data terms.
    if not is_pol and pol in POLARIZATION_MODES:
        if 'I' not in pol:
            raise Exception(f"cannot use dterm {dtype} with pol={pol}")
        pol = 'I'

    # Only `direct` leaves take mask positionally; fast/nfft leaves index uv
    # coords from obs directly and ignore the embed mask.
    if ttype == 'direct':
        out = helper(obs, prior, mask, pol=pol, **kwargs)
        _warn_if_operator_oversized(out[2], dtype)
        return out
    return helper(obs, prior, pol=pol, **kwargs)


def _warn_if_operator_oversized(A, dtype):
    """Warn if a direct term's completed operators exceed the size threshold.

    Parameters
    ----------
    A : np.ndarray or tuple of np.ndarray
        Operators built for one data term.
    dtype : str
        Data term name, used in the message.
    """

    mats = A if isinstance(A, tuple) else (A,)
    nbytes = sum(m.nbytes for m in mats if hasattr(m, 'nbytes'))
    if nbytes <= ehc.DIRECT_MATRIX_WARN_GB*1e9:
        return

    count = f"{len(mats)} operators" if len(mats) > 1 else "1 operator"
    warnings.warn(
        f"data term {dtype!r} holds {nbytes/1e9:.2f} GB across {count} "
        f"on the direct transform. For unsharded runs, use ttype='nfft' "
        f"to avoid dense operators, or raise "
        f"ehtim.const_def.DIRECT_MATRIX_WARN_GB.",
        ehw.DirectMatrixSizeWarning, stacklevel=3)


def _lookup_chisq_entry(dtype, ttype):
    """Look up (chisq_fn, chisqgrad_fn, is_pol) for (dtype, ttype). Raises on miss."""
    if ttype not in ('direct', 'fast', 'nfft'):
        raise Exception("Possible ttype values are 'fast', 'direct', 'nfft'!")
    try:
        entry = _CHISQ_DISPATCH[dtype]
    except KeyError:
        raise Exception(f"data term {dtype} not recognized!")
    if ttype not in entry:
        raise Exception(f"ttype={ttype!r} not supported for dtype={dtype!r}")
    chisq_fn, chisqgrad_fn = entry[ttype]
    return chisq_fn, chisqgrad_fn, entry['is_pol']


def compute_chisq_term(imcur, dtype, A, data, sigma, ttype='direct', mask=None):
    """Single chi^2 dispatcher unifying chisq + polchisq.

    Parameters
    ----------
    imcur : np.ndarray
        Solver-space image. Pol dtypes consume the full multi-row array
        (1D for non-pol mode, 2D (nsolve, npix) for pol/mf-pol with
        nsolve in {3, 4, 10}). Standard dtypes consume the Stokes-I row:
        `imcur[0]` when 2D, `imcur` itself when 1D.
    dtype : str
        One of the keys of _CHISQ_DISPATCH (12 dtypes).
    A, data, sigma
        Per-dtype Fourier matrix or matrix-tuple, observed values, and
        sigma values. Same shapes as the legacy leaf-helper signatures.
    ttype : {'direct', 'fast', 'nfft'}
        'fast' is not supported for pol dtypes.
    mask : np.ndarray of bool, optional
        Embedding mask used by fast / nfft leaves to expand the solver
        image back onto the full grid. None or empty => no embedding.

    Returns
    -------
    float
    """
    chisq_fn, _, is_pol = _lookup_chisq_entry(dtype, ttype)

    imvec = imcur if (is_pol or imcur.ndim == 1) else imcur[0]

    if (ttype != 'direct' and mask is not None
            and len(mask) > 0 and np.any(np.invert(mask))):
        if is_pol:
            imvec = imutils.embed_imarr(imvec, mask, randomfloor=EMBED_RANDOMFLOOR)
        else:
            imvec = imutils.embed(imvec, mask, randomfloor=EMBED_RANDOMFLOOR)

    if ttype == 'fast' and dtype not in _DIAG_DTYPES:
        imvec = obsh.fft_imvec(imvec, A[0])

    return chisq_fn(imvec, A, data, sigma)


def compute_chisqgrad_term(imcur, dtype, A, data, sigma, ttype='direct',
                           mask=None, pol_solve=None):
    """Single chi^2-gradient dispatcher. See compute_chisq_term.

    For pol dtypes, `pol_solve` (the Stokes block of which_solve) must be
    supplied explicitly -- there is no principled default since the right
    value depends on the imager's pol mode. Standard grad helpers ignore
    `pol_solve`. Returned gradient is sliced back through `mask` for
    fast / nfft to match the legacy chisqgrad / polchisqgrad return shapes:
    pol grads are (4, n_masked); standard grads are (n_masked,).
    """
    _, chisqgrad_fn, is_pol = _lookup_chisq_entry(dtype, ttype)

    imvec = imcur if (is_pol or imcur.ndim == 1) else imcur[0]
    has_partial_mask = (mask is not None and len(mask) > 0
                        and np.any(np.invert(mask)))

    if ttype != 'direct' and has_partial_mask:
        if is_pol:
            imvec = imutils.embed_imarr(imvec, mask, randomfloor=EMBED_RANDOMFLOOR)
        else:
            imvec = imutils.embed(imvec, mask, randomfloor=EMBED_RANDOMFLOOR)

    if ttype == 'fast' and dtype not in _DIAG_DTYPES:
        imvec = obsh.fft_imvec(imvec, A[0])

    if is_pol:
        if pol_solve is None:
            raise Exception(
                f"compute_chisqgrad_term requires explicit pol_solve for "
                f"polarimetric dtype {dtype!r}"
            )
        grad = chisqgrad_fn(imvec, A, data, sigma, pol_solve)
    else:
        grad = chisqgrad_fn(imvec, A, data, sigma)

    if ttype != 'direct' and has_partial_mask:
        grad = grad[:, mask] if is_pol else grad[mask]

    return grad


def compute_regularizer_term(imvec_or_imarr, regname, mask, **kwargs):
    """Single regularizer-value dispatcher.

    Parameters
    ----------
    imvec_or_imarr : np.ndarray
        1D image vector for Stokes-I and mf regularizers; (4, nimage) array for pol regularizers.
    regname : str
        Regularizer name. Must be a key of _REGULARIZER_DISPATCH.
    mask : np.ndarray of bool
        Pixel embedding mask. Spatial regularizers embed through this before computing.
    **kwargs
        Per-regularizer parameters (flux, xdim, ydim, psize, beam_size, alpha_A,
        epsilon_tv, major, minor, PA, nprior, priorarr, vflux, pflux, pol_solve).
        Each regularizer takes what it needs and ignores the rest.

    Returns
    -------
    float
        Penalty value; larger is worse. The objective adds ``weight * value``. Each
        regularizer sets its own sign (``reg_gs`` returns the negated Gull-Skilling entropy).
    """
    if regname not in _REGULARIZER_DISPATCH:
        raise Exception(f"regularizer term {regname} not recognized!")
    val_fn, _, _ = _REGULARIZER_DISPATCH[regname]
    return val_fn(imvec_or_imarr, mask=mask, **kwargs)


def compute_regularizergrad_term(imvec_or_imarr, regname, mask, **kwargs):
    """Single regularizer-gradient dispatcher.

    Parameters
    ----------
    imvec_or_imarr : np.ndarray
        1D image vector for Stokes-I and mf regularizers; (4, nimage) array for pol regularizers.
    regname : str
        Regularizer name. Must be a key of _REGULARIZER_DISPATCH.
    mask : np.ndarray of bool
        Pixel embedding mask. Spatial regularizers embed through this before computing
        and slice the gradient back through ``mask`` after.
    **kwargs
        Per-regularizer parameters; see compute_regularizer_term.

    Returns
    -------
    np.ndarray
        Gradient with shape (nimage,) for Stokes-I and mf regularizers, or
        (4, nimage) for pol regularizers. Bundling a Stokes-I gradient into
        the (4, nimage) shape for pol-mode imaging is the caller's responsibility.
    """
    if regname not in _REGULARIZER_DISPATCH:
        raise Exception(f"regularizer term {regname} not recognized!")
    _, grad_fn, _ = _REGULARIZER_DISPATCH[regname]
    return grad_fn(imvec_or_imarr, mask=mask, **kwargs)


def warn_about_pol_weighting(dat_term_keys, data_weighting):
    """Warn when data weighting settings reach, or are ignored by, the polarimetric terms.

    snrcut and systematic_noise apply to the polarimetric terms as they do to the Stokes-I
    terms (m gets no systematic noise). That changed in ehtim 2.0, so a nonzero setting gets
    a warning. The polarimetric terms ignore the weighting setting, so weighting='uniform'
    gets a warning too.

    Parameters
    ----------
    dat_term_keys : iterable of str
        Names of the active data terms.
    data_weighting : DataWeighting
        Weighting settings passed to the chisqdata functions.

    Warns
    -----
    PolWeightingAppliedWarning
        If a polarimetric term has a nonzero snrcut, or systematic_noise is nonzero and pvis
        or vvis is used.
    PolWeightingIgnoredWarning
        If weighting is not 'natural'.
    """
    pol_terms = sorted(set(dat_term_keys) & set(DATATERMS_POL))
    if not pol_terms:
        return

    # maxset, cp_uv_min and systematic_cphase_noise only apply to closure terms and debias
    # only to amplitudes; the polarimetric terms are neither
    applied = []
    if any(data_weighting.snrcut.get(term, 0.) for term in pol_terms):
        applied.append("snrcut")
    noise = data_weighting.systematic_noise
    has_noise = any(noise.values()) if isinstance(noise, dict) else bool(noise)
    if has_noise and set(pol_terms) - {"m"}:
        applied.append("systematic_noise")
    if applied:
        note = " (m gets no systematic noise)" if "systematic_noise" in applied and "m" in pol_terms else ""
        warnings.warn(
            f"ehtim 2.0 applies {' and '.join(applied)} to the polarimetric data terms {pol_terms} "
            f"as it does to Stokes I{note}. Earlier versions did not.",
            ehw.PolWeightingAppliedWarning, stacklevel=2)

    if data_weighting.weighting != "natural":
        warnings.warn(
            f"the polarimetric data terms {pol_terms} ignore "
            f"weighting={data_weighting.weighting!r}; it only applies to the Stokes-I terms.",
            ehw.PolWeightingIgnoredWarning, stacklevel=2)


def compute_data_tuples(obslist, prior, embed_mask, dat_term_keys, config,
                        data_weighting, fourier_grid):
    """Pre-compute (data, sigma, A) tuples for every (data-term, observation) pair.

    Dispatches to polutils.polchisqdata for polarimetric terms (in
    DATATERMS_POL) and imutils.chisqdata for standard terms (in DATATERMS). Warns when
    snrcut or systematic_noise reaches the polarimetric terms, or they ignore the weighting
    setting.

    Parameters
    ----------
    obslist : list of Obsdata
    prior : Image
    embed_mask : np.ndarray of bool
    dat_term_keys : iterable of str
        Sorted dat_term names. Each must be in DATATERMS or DATATERMS_POL.
    config : ImagerConfig
        Provides pol and ttype for dispatch.
    data_weighting : DataWeighting
        Per-data-term knobs forwarded to imutils.chisqdata. See the DataWeighting
        docstring for the field list.
    fourier_grid : FourierGridParams
        Gridding parameters for ttype='fast' / 'nfft'. See the FourierGridParams
        docstring for the field list.

    Returns
    -------
    dict
        Keys are dname (single-obs) or f"{dname}_{i}" (multi-obs).
        Values are (data, sigma, A) tuples returned by chisqdata/polchisqdata.
    """
    n_obs = len(obslist)
    warn_about_pol_weighting(dat_term_keys, data_weighting)

    data_tuples = {}

    for dname in dat_term_keys:
        for i, obs in enumerate(obslist):
            dname_key = dname if n_obs == 1 else f"{dname}_{i}"
            data_tuples[dname_key] = compute_chisqdata_term(
                obs, prior, embed_mask, dname, config,
                maxset=data_weighting.maxset,
                debias=data_weighting.debias,
                snrcut=data_weighting.snrcut[dname],
                weighting=data_weighting.weighting,
                systematic_noise=data_weighting.systematic_noise,
                systematic_cphase_noise=data_weighting.systematic_cphase_noise,
                cp_uv_min=data_weighting.cp_uv_min,
                order=fourier_grid.fft_interp_order,
                fft_pad_factor=fourier_grid.fft_pad_factor,
                conv_func=fourier_grid.fft_conv_func,
                p_rad=fourier_grid.fft_gridder_prad,
                nfft_eps=fourier_grid.nfft_eps,
                nfft_nthreads=fourier_grid.nfft_nthreads,
            )

    return data_tuples


def compute_init_state(
    obslist, init_image, prior_image,
    freq_list, reffreq,
    config,
    norm_init, flux, clipfloor,
    dat_term_keys,
    data_weighting, fourier_grid,
    *, compute_data=True, prior_data_tuples=None, seed=0,
):
    """Build solver-ready imager state. Pure function.

    Composes compute_embed + compute_logfreqratios + compute_which_solve +
    make_initarr + transform_imarr_inverse + pack_imarr + compute_data_tuples
    into the single state bundle consumed by compute_objective /
    compute_objective_grad.

    JAX note: when jitted, expect static_argnames=('config', 'dat_term_keys',
    'compute_data') with config as a frozen pytree.

    Parameters
    ----------
    obslist : list of Obsdata
    init_image, prior_image : Image
        Initial image (L-BFGS-B start point) and regularizer prior image.
    freq_list : list of float
        Reference frequencies (Hz) of each obs in obslist.
    reffreq : float
        Reference frequency (Hz) of the multi-frequency expansion. When
        config.mf=True this is overridden by init_image.rf.
    config : ImagerConfig
        Static imager configuration. Provides pol, transforms, ttype, mf,
        and the nested mf_config bundle.
    norm_init : bool
    flux, clipfloor : float
    dat_term_keys : iterable of str
        Sorted dat_term names. Each must be in DATATERMS or DATATERMS_POL.
    data_weighting : DataWeighting
        Per-data-term knobs forwarded to compute_data_tuples.
    fourier_grid : FourierGridParams
        Gridding parameters forwarded to compute_data_tuples.

    Other Parameters
    ----------------
    compute_data : bool, optional
        When False, skip compute_data_tuples and reuse prior_data_tuples
        (used by Imager when _change_imgr_params is False).
    prior_data_tuples : dict, optional
        Pre-existing data_tuples dict reused when compute_data=False.

    Returns
    -------
    ImagerInitState
    """
    pol = config.pol
    mf = config.mf
    transforms = config.transforms
    ttype = config.ttype
    mf_cfg = config.mf_config

    n_obs = len(obslist)
    if len(freq_list) != n_obs:
        raise Exception(
            "compute_init_state: len(obslist) and len(freq_list) must match.")

    embed_mask, coord_matrix = compute_embed(
        prior_image.imvec, prior_image.xdim, prior_image.ydim,
        prior_image.psize, clipfloor,
    )
    nimage = int(np.sum(embed_mask))

    # multi-freq: reffreq is re-bound to the init image's rf (matches the
    # legacy Imager.init_imager behavior at the start of the mf branch).
    reffreq_eff = init_image.rf if mf else reffreq
    logfreqratio_list = compute_logfreqratios(freq_list, reffreq_eff)

    which_solve = compute_which_solve(config)

    is_pol = pol in POLARIZATION_MODES

    # Decide here (not inside make_initarr) whether random-pol initialization
    # is needed. Random init only kicks in when (a) the imager is in
    # polarimetric mode for that Stokes block, AND (b) init_image has no
    # nonzero polarization to use as a starting point. If init_image already
    # carries Q/U/V, make_initarr will use those values directly.
    init_has_pol_lin = is_pol and (
        (len(init_image.qvec) > 0 and np.any(init_image.qvec != 0))
        or (len(init_image.uvec) > 0 and np.any(init_image.uvec != 0))
        or (len(init_image.vvec) > 0 and np.any(init_image.vvec != 0))
    )
    init_has_pol_circ = is_pol and (
        len(init_image.vvec) > 0 and np.any(init_image.vvec != 0)
    )
    randompol_lin = is_pol and (('P' in pol) or ('QU' in pol)) and not init_has_pol_lin
    randompol_circ = is_pol and ('V' in pol) and not init_has_pol_circ

    init_phys = make_initarr(
        init_image, embed_mask,
        norm_init=norm_init, flux=flux,
        mf=mf, pol=is_pol,
        randompol_lin=randompol_lin, randompol_circ=randompol_circ,
        meanpol=MEANPOL_INIT, sigmapol=SIGMAPOL_INIT, seed=seed,
    )
    prior_phys = make_initarr(
        prior_image, embed_mask,
        norm_init=norm_init, flux=flux,
        mf=mf, pol=is_pol,
        randompol_lin=False, randompol_circ=False,
    )

    init_solver = transform_imarr_inverse(init_phys, transforms, which_solve)
    init_vec = pack_imarr(init_solver, which_solve)

    if compute_data:
        data_tuples = compute_data_tuples(
            obslist, prior_image, embed_mask, dat_term_keys, config,
            data_weighting, fourier_grid,
        )
    else:
        data_tuples = prior_data_tuples

    return ImagerInitState(
        init_arr=init_solver, init_vec=init_vec, prior_arr=prior_phys,
        data_tuples=data_tuples, embed_mask=embed_mask,
        coord_matrix=coord_matrix, logfreqratio_list=logfreqratio_list,
        nimage=nimage, which_solve=which_solve, reffreq=reffreq_eff,
    )


def compute_embed(imvec, xdim, ydim, psize, clipfloor):
    """Compute embedding mask and coordinate matrix from a prior image vector.

    Parameters
    ----------
    imvec : np.ndarray
        Prior image vector (full, not embedded).
    xdim : int
        Image x dimension.
    ydim : int
        Image y dimension.
    psize : float
        Pixel size in radians.
    clipfloor : float
        Minimum pixel value; pixels below this are masked out.

    Returns
    -------
    embed_mask : np.ndarray of bool
        Boolean mask, True for pixels above clipfloor.
    coord_matrix : np.ndarray, shape (n_embed, 2)
        Pixel coordinates (in radians) for unmasked pixels.
    """

    embed_mask = (imvec > clipfloor)
    if not np.any(embed_mask):
        raise Exception("clipfloor too large: all prior pixels have been clipped!")

    xmax = xdim // 2
    ymax = ydim // 2

    if xdim % 2:
        xmin = -xmax - 1
    else:
        xmin = -xmax

    if ydim % 2:
        ymin = -ymax - 1
    else:
        ymin = -ymax

    coord = np.array([[[x, y]
                        for x in np.arange(xmax, xmin, -1)]
                        for y in np.arange(ymax, ymin, -1)])

    coord = coord.reshape(ydim * xdim, 2)
    coord = coord * psize

    coord_matrix = coord[embed_mask]

    return embed_mask, coord_matrix


def compute_chisq_dict(imcur, dat_term_keys, config,
                       data_tuples, logfreqratio_list, n_obs,
                       embed_mask):
    """Compute chi^2 value for each data term across all observations.

    Parameters
    ----------
    imcur : np.ndarray
        Current image array transformed to bounded values.
    dat_term_keys : list of str
        Data term names to evaluate, already sorted.
    config : ImagerConfig
        Bundled imager config; reads mf, pol, ttype fields.
    data_tuples : dict
        Pre-computed data products keyed by dname or dname_i,
        each value is a (data, sigma, A) tuple.
    logfreqratio_list : list of float
        Log frequency ratios log(nu_i/reffreq); one per obs.
    n_obs : int
        Number of observations (frequencies/epochs). Must equal
        len(logfreqratio_list); validated by Imager.init_imager.
    embed_mask : np.ndarray of bool
        Pixel embedding mask.

    Returns
    -------
    chi2_dict : dict
        Mapping from dname (or dname_i for multi-obs) to chi^2 scalar.
    """
    mf = config.mf
    ttype = config.ttype

    chi2_dict = {}
    for dname in dat_term_keys:
        for i in range(n_obs):
            dname_key = dname if n_obs == 1 else f"{dname}_{i}"
            data, sigma, A = data_tuples[dname_key]
            imcur_nu = (
                mfutils.image_at_freq(imcur, logfreqratio_list[i])
                if mf else imcur
            )
            chi2_dict[dname_key] = compute_chisq_term(
                imcur_nu, dname, A, data, sigma,
                ttype=ttype, mask=embed_mask,
            )

    return chi2_dict


def compute_chisqgrad_dict(imcur, dat_term_keys, config,
                           data_tuples, logfreqratio_list, n_obs,
                           embed_mask,
                           which_solve, nimage):
    """Compute chi^2 gradient for each data term across all observations.

    Parameters
    ----------
    imcur : np.ndarray
        Current image array transformed to bounded values.
    dat_term_keys : list of str
        Data term names to evaluate, already sorted.
    config : ImagerConfig
        Bundled imager config; reads mf, pol, ttype fields.
    data_tuples : dict
        Pre-computed data products keyed by dname or dname_i,
        each value is a (data, sigma, A) tuple.
    logfreqratio_list : list of float
        Log frequency ratios log(nu_i/reffreq); one per obs.
    n_obs : int
        Number of observations (frequencies/epochs). Must equal
        len(logfreqratio_list); validated by Imager.init_imager.
    embed_mask : np.ndarray of bool
        Pixel embedding mask.
    which_solve : np.ndarray of int
        Binary flags for which parameters are solved.
    nimage : int
        Number of active pixels (sum of embed_mask).

    Returns
    -------
    chi2grad_dict : dict
        Mapping from dname (or dname_i for multi-obs) to chi^2 gradient array.
    """
    mf = config.mf
    pol = config.pol
    ttype = config.ttype

    chi2grad_dict = {}
    pol_grad_slots = physical_grad_slots(which_solve, config.transforms)
    # np.array((...)) below copies, so sharing zero_row across iterations is safe.
    zero_row = np.zeros(nimage)
    is_pol_mode = pol in POLARIZATION_MODES
    for dname in dat_term_keys:
        for i in range(n_obs):
            dname_key = dname if n_obs == 1 else f"{dname}_{i}"
            data, sigma, A = data_tuples[dname_key]
            imcur_nu = (
                mfutils.image_at_freq(imcur, logfreqratio_list[i])
                if mf else imcur
            )

            chi2grad = compute_chisqgrad_term(
                imcur_nu, dname, A, data, sigma,
                ttype=ttype, mask=embed_mask, pol_solve=pol_grad_slots,
            )

            # Pad standard (nimage,) grad to (4, nimage) Stokes block so the
            # regularizer + mf chains see a uniform layout.
            if dname in DATATERMS and is_pol_mode:
                chi2grad = np.array((chi2grad, zero_row, zero_row, zero_row))

            if mf:
                chi2grad = mfutils.mf_all_grads_chain(
                    chi2grad, imcur_nu, imcur, logfreqratio_list[i],
                )

            chi2grad_dict[dname_key] = np.array(chi2grad)

    return chi2grad_dict


def compute_reg_dict(imcur, reg_term_keys, config,
                     logfreqratio_list, n_obs,
                     priorvec, norm_reg, reg_params,
                     embed_mask):
    """Compute regularizer value for each regularizer term.

    Parameters
    ----------
    imcur : np.ndarray
        Current image array transformed to bounded values.
    reg_term_keys : list of str
        Regularizer term names to evaluate, already sorted.
    config : ImagerConfig
        Bundled imager config; reads mf and pol fields.
    logfreqratio_list : list of float
        Log frequency ratios log(nu_i/reffreq); one per obs.
    n_obs : int
        Number of observations (frequencies/epochs). Must equal
        len(logfreqratio_list); validated by Imager.init_imager.
    priorvec : np.ndarray
        Prior image array (same shape as imcur). Used by regularizer terms
        that depend on a reference image; distinct from `initvec` (the
        initial image used for not-solved-for slots in `unpack_imarr`).
    norm_reg : bool
        Whether to apply per-regularizer normalization.
    reg_params : RegParams
        Bundle of regularizer parameters. See the RegParams docstring for the
        field list. Forwarded into each regularizer call via
        ``**reg_params._asdict()``.
    embed_mask : np.ndarray of bool
        Pixel embedding mask.

    Returns
    -------
    reg_dict : dict
        Mapping from regname to regularizer scalar.
    """
    mf = config.mf
    pol = config.pol

    mf_flux = reg_params.mf_flux
    reg_kwargs = reg_params._asdict()
    reg_dict = {}

    for regname in reg_term_keys:

        if mf:
            if regname in REGULARIZERS_POL:
                reg = compute_regularizer_term(imcur[0:4], regname, embed_mask,
                                               norm_reg=norm_reg, **reg_kwargs)

            elif regname in REGULARIZERS:
                if regname in REGULARIZERS_ALLFREQS_I:
                    if (not isinstance(mf_flux, list)) or len(mf_flux) != n_obs:
                        raise Exception(f"when using regularizer '{regname}', "
                                        + "mf_flux must be a list of same length as n_obs!")

                    regname_base = '_'.join(regname.split('_')[:-1])  # strip '_mf' tag
                    reg = 0
                    for i in range(n_obs):
                        logfreqratio = logfreqratio_list[i]
                        imcur_nu = mfutils.image_at_freq(imcur, logfreqratio)
                        prior_nu = mfutils.image_at_freq(priorvec, logfreqratio)
                        if pol in POLARIZATION_MODES:
                            imcur_nu, prior_nu = imcur_nu[0], prior_nu[0]
                        reg = reg + compute_regularizer_term(
                            imcur_nu, regname_base, embed_mask,
                            nprior=prior_nu, norm_reg=norm_reg,
                            **{**reg_kwargs, 'flux': mf_flux[i]})
                else:
                    reg = compute_regularizer_term(imcur[0], regname, embed_mask,
                                                   nprior=priorvec[0],
                                                   norm_reg=norm_reg, **reg_kwargs)

            elif regname in REGULARIZERS_SPECTRAL:
                idx = mfutils.spectral_slot(regname, len(imcur))
                reg = compute_regularizer_term(imcur[idx], regname, embed_mask,
                                               nprior=priorvec[idx],
                                               norm_reg=norm_reg, **reg_kwargs)
            else:
                raise Exception(f"regularizer term {regname} not recognized!")

        elif regname in REGULARIZERS_POL:
            reg = compute_regularizer_term(imcur, regname, embed_mask,
                                           norm_reg=norm_reg, **reg_kwargs)

        elif regname in REGULARIZERS:
            if pol in POLARIZATION_MODES:
                imcur0, prior0 = imcur[0], priorvec[0]
            else:
                imcur0, prior0 = imcur, priorvec
            reg = compute_regularizer_term(imcur0, regname, embed_mask,
                                           nprior=prior0,
                                           norm_reg=norm_reg, **reg_kwargs)
        else:
            raise Exception(f"regularizer term {regname} not recognized!")

        reg_dict[regname] = reg

    return reg_dict


def compute_reggrad_dict(imcur, reg_term_keys, config,
                         logfreqratio_list, n_obs,
                         priorvec, norm_reg, reg_params,
                         embed_mask,
                         which_solve, nimage):
    """Compute regularizer gradient for each regularizer term.

    Parameters
    ----------
    imcur, reg_term_keys, config, logfreqratio_list, n_obs,
    priorvec, norm_reg, reg_params, embed_mask : see compute_reg_dict.
    which_solve : np.ndarray of bool
        Per-Stokes solve mask (used by polregularizergrad).
    nimage : int
        Number of solved-for pixels (rows of the gradient array).

    Returns
    -------
    reggrad_dict : dict
        Mapping from regname to gradient array of shape (nimage,)
        for single-pol, (4, nimage) for pol-bundled, or
        (len(imcur), nimage) for multifrequency.
    """
    mf = config.mf
    pol = config.pol

    mf_flux = reg_params.mf_flux
    reg_kwargs = reg_params._asdict()
    reggrad_dict = {}

    for regname in reg_term_keys:

        if mf:
            if regname in REGULARIZERS_POL:
                # Zero spectral rows are deliberate: this runs on the reference-frequency
                # image only, so it has no alpha/beta dependence, and the value side agrees.
                # The '_mf' variants below are the ones that see every frequency.
                pol_grad_slots = physical_grad_slots(which_solve, config.transforms)
                regp = compute_regularizergrad_term(
                    imcur[0:4], regname, embed_mask,
                    pol_solve=pol_grad_slots,
                    norm_reg=norm_reg, **reg_kwargs)
                reggrad = np.zeros((len(imcur), nimage))
                reggrad[0:4] = regp

            elif regname in REGULARIZERS:
                if regname in REGULARIZERS_ALLFREQS_I:
                    if (not isinstance(mf_flux, list)) or len(mf_flux) != n_obs:
                        raise Exception(f"when using regularizer '{regname}', "
                                        + "mf_flux must be a list of same length as n_obs!")

                    regname_base = '_'.join(regname.split('_')[:-1])  # strip '_mf' tag
                    reggrad = 0
                    for i in range(n_obs):
                        logfreqratio = logfreqratio_list[i]
                        imcur_nu = mfutils.image_at_freq(imcur, logfreqratio)
                        prior_nu = mfutils.image_at_freq(priorvec, logfreqratio)
                        reg_imcur, reg_prior = imcur_nu, prior_nu
                        if pol in POLARIZATION_MODES:
                            reg_imcur, reg_prior = imcur_nu[0], prior_nu[0]
                        regi = compute_regularizergrad_term(
                            reg_imcur, regname_base, embed_mask,
                            nprior=reg_prior, norm_reg=norm_reg,
                            **{**reg_kwargs, 'flux': mf_flux[i]})
                        if pol in POLARIZATION_MODES:
                            stokes_grad = np.zeros_like(imcur_nu)
                            stokes_grad[0] = regi
                            regi = stokes_grad
                        reggrad = reggrad + mfutils.mf_all_grads_chain(
                            regi, imcur_nu, imcur, logfreqratio)
                else:
                    regi = compute_regularizergrad_term(
                        imcur[0], regname, embed_mask,
                        nprior=priorvec[0], norm_reg=norm_reg, **reg_kwargs)
                    reggrad = np.zeros((len(imcur), nimage))
                    reggrad[0] = regi

            elif regname in REGULARIZERS_SPECTRAL:
                idx = mfutils.spectral_slot(regname, len(imcur))
                regmf = compute_regularizergrad_term(
                    imcur[idx], regname, embed_mask,
                    nprior=priorvec[idx], norm_reg=norm_reg, **reg_kwargs)
                reggrad = np.zeros((len(imcur), nimage))
                reggrad[idx] = regmf
            else:
                raise Exception(f"regularizer term {regname} not recognized!")

        elif regname in REGULARIZERS_POL:
            pol_grad_slots = physical_grad_slots(which_solve, config.transforms)
            reggrad = compute_regularizergrad_term(
                imcur, regname, embed_mask,
                pol_solve=pol_grad_slots, norm_reg=norm_reg, **reg_kwargs)

        elif regname in REGULARIZERS:
            if pol in POLARIZATION_MODES:
                imcur0, prior0 = imcur[0], priorvec[0]
            else:
                imcur0, prior0 = imcur, priorvec
            reggrad = compute_regularizergrad_term(
                imcur0, regname, embed_mask,
                nprior=prior0, norm_reg=norm_reg, **reg_kwargs)
            # In polarization mode, pad the Stokes-I gradient into a (4, nimage)
            # array with zeros for Q, U, V slots so it can be summed alongside
            # polregularizergrad outputs.
            if pol in POLARIZATION_MODES:
                reggrad = np.array((reggrad,
                                    np.zeros(nimage),
                                    np.zeros(nimage),
                                    np.zeros(nimage)))
        else:
            raise Exception(f"regularizer term {regname} not recognized!")

        reggrad_dict[regname] = reggrad

    return reggrad_dict


def compute_objective(imvec, initvec, config,
                      which_solve, data_tuples, logfreqratio_list, n_obs,
                      dat_term, reg_term,
                      priorvec, norm_reg, reg_params,
                      embed_mask):
    """Compute the scalar imaging objective: data fidelity + regularization.

    Pure-functional version of Imager.objfunc. Unpacks the 1D solver vector
    `imvec` into a multi-D image array (filling not-solved-for slots from
    `initvec`), applies the bounded-value transforms, evaluates each chi^2
    and regularizer term via the dispatcher dicts, and returns the
    hyperparameter-weighted sum.

    Parameters
    ----------
    imvec : np.ndarray
        1D solver vector (length sum(which_solve) * nimage), the optimization
        variable for L-BFGS-B.
    initvec : np.ndarray
        Initial-image array (unwrapped, multi-D); used by `unpack_imarr` to
        fill any not-solved-for slots. Distinct from `priorvec` (the
        regularizer prior).
    config : ImagerConfig
        Bundled imager config; reads pol, mf, transforms, ttype fields.
    which_solve : np.ndarray of int
        Per-Stokes / per-spectral-term solve mask.
    data_tuples : dict
        Pre-computed (data, sigma, A) tuples keyed by dname or dname_i.
    logfreqratio_list : list of float
        log(nu_i / reffreq) for each observation.
    n_obs : int
        Number of observations. Must equal len(logfreqratio_list); enforced
        upstream by Imager.init_imager.
    dat_term, reg_term : dict
        Hyperparameter weights per data term and per regularizer term.
    priorvec : np.ndarray
        Prior-image array consumed by regularizers like 'simple', 'l1',
        'rgauss'. Distinct from `initvec` (the optimization start point).
    norm_reg : bool
        Whether to apply per-regularizer normalization.
    reg_params : RegParams
        Bundle of regularizer parameters. See compute_reg_dict.
    embed_mask : np.ndarray of bool
        Pixel embedding mask.

    Returns
    -------
    cost : float
        Scalar objective value, sum of weighted chi^2 deviations and
        regularizer contributions.

    Notes
    -----
    On jax, ``make_value_and_grad_jax`` differentiates this function with
    ``jax.value_and_grad``; ``use_jax`` and the optax optimizers use that. The sharded path
    builds its own loss in ``sharding.py``, and the numpy path uses the analytic gradient
    ``compute_objective_grad``.
    """
    transforms = config.transforms

    dat_term_keys = sorted(dat_term.keys())
    reg_term_keys = sorted(reg_term.keys())

    # Unpack solver vector into image array, then apply bounded-value transform.
    # `initvec` provides the values used for any not-solved-for slots (it is
    # the *initial* image, NOT the regularizer prior `priorvec`).
    imcur = unpack_imarr(imvec, initvec, which_solve)
    imcur = transform_imarr(imcur, transforms, which_solve)

    chi2_dict = compute_chisq_dict(
        imcur, dat_term_keys, config,
        data_tuples, logfreqratio_list, n_obs,
        embed_mask,
    )
    reg_dict = compute_reg_dict(
        imcur, reg_term_keys, config,
        logfreqratio_list, n_obs,
        priorvec, norm_reg, reg_params,
        embed_mask,
    )

    datterm = 0.0
    for dname in dat_term_keys:
        weight = dat_term[dname]
        for i in range(n_obs):
            key = dname if n_obs == 1 else f"{dname}_{i}"
            datterm = datterm + weight * (chi2_dict[key] - 1.0)

    regterm = 0.0
    for regname in reg_term_keys:
        regterm = regterm + reg_term[regname] * reg_dict[regname]

    return datterm + regterm


def compute_objective_grad(imvec, initvec, config,
                           which_solve, data_tuples, logfreqratio_list, n_obs,
                           dat_term, reg_term,
                           priorvec, norm_reg, reg_params,
                           embed_mask, nimage):
    """Compute the gradient of the imaging objective with respect to imvec.

    Pure-functional version of Imager.objgrad. Computes the chi^2 and
    regularizer gradients via the dispatcher dicts, sums them with the
    hyperparameter weights, applies the chain rule through the bounded-value
    transform, and packs the result back into solver space.

    Designed so that `jax.grad(compute_objective)` is a drop-in replacement
    once the underlying backends are JAXified (Phase 5D three-way check
    against finite differences and analytic).

    Parameters
    ----------
    imvec, initvec, config, which_solve, data_tuples, logfreqratio_list,
    n_obs, dat_term, reg_term, priorvec, norm_reg, reg_params,
    embed_mask : see compute_objective.
    nimage : int
        Number of active pixels (sum of embed_mask). Used to size the
        pre-pack gradient array.

    Returns
    -------
    grad : np.ndarray
        1D gradient vector (same length as imvec), suitable as the `jac`
        argument to scipy.optimize.minimize.
    """
    transforms = config.transforms

    dat_term_keys = sorted(dat_term.keys())
    reg_term_keys = sorted(reg_term.keys())

    # Unpack solver vector; keep a pre-transform copy for the chain rule.
    # `initvec` is the initial image (for not-solved-for slots), distinct
    # from `priorvec` which is the regularizer prior.
    imcur = unpack_imarr(imvec, initvec, which_solve)
    imcur_prime = imcur.copy()
    imcur = transform_imarr(imcur, transforms, which_solve)

    chi2grad_dict = compute_chisqgrad_dict(
        imcur, dat_term_keys, config,
        data_tuples, logfreqratio_list, n_obs,
        embed_mask,
        which_solve, nimage,
    )

    reggrad_dict = compute_reggrad_dict(
        imcur, reg_term_keys, config,
        logfreqratio_list, n_obs,
        priorvec, norm_reg, reg_params,
        embed_mask,
        which_solve, nimage,
    )

    datterm = 0.0
    for dname in dat_term_keys:
        weight = dat_term[dname]
        for i in range(n_obs):
            key = dname if n_obs == 1 else f"{dname}_{i}"
            datterm = datterm + weight * chi2grad_dict[key]

    regterm = 0.0
    for regname in reg_term_keys:
        regterm = regterm + reg_term[regname] * reggrad_dict[regname]

    grad = datterm + regterm
    grad = transform_gradients(grad, imcur_prime, transforms, which_solve)
    return pack_imarr(grad, which_solve)


def check_jax_supported(ttype, dat_terms):
    """Check that the jax backend covers this transform and these data terms.

    Call before building any jax objective. Without it the run fails deep inside jax, with a
    tracer or dtype error that says nothing about what the caller did wrong.

    Parameters
    ----------
    ttype : str
        Transform type: 'direct', 'nfft' or 'fast'.
    dat_terms : iterable of str
        Names of the active data terms.

    Raises
    ------
    ValueError
        If the transform or any data term has no jax kernel.
    """
    if ttype not in JAX_TTYPES:
        raise ValueError(
            f"ttype={ttype!r} has no jax kernels; use ttype='nfft' (or 'direct') to run on "
            f"jax, or drop use_jax and the optax optimizers to image it on numpy.")
    unsupported = sorted(set(dat_terms) & set(JAX_UNSUPPORTED_DATATERMS))
    if unsupported:
        raise ValueError(
            f"data terms {unsupported} have no jax kernels; use their undiagonalized "
            f"counterparts ('cphase', 'logcamp') to run on jax, or drop use_jax and the "
            f"optax optimizers to image them on numpy.")


def _place_jax_arrays(data_tuples, priorvec, initvec, device=None):
    """Device-place the captured arrays once for a jax objective.

    Returns (data_d, prior_d, init_d, put); `put` places a host array onto the chosen device
    like the captured ones. Warns if x64 is off -- in float32 the gradient is only ~1e-3
    accurate (and the nfft tolerance clamps), so we warn rather than return a bad gradient.
    """
    import jax
    import jax.numpy as jnp

    if not jax.config.read("jax_enable_x64"):
        warnings.warn("jax x64 is disabled -- the objective runs in float32 and "
                      "gradients will be inaccurate. Set "
                      "jax.config.update('jax_enable_x64', True) before imaging.",
                      stacklevel=3)

    def put(a):
        return jnp.asarray(a) if device is None else jax.device_put(np.asarray(a), device)

    # Each data tuple may hold a non-array entry (the nfft NFFTInfo); leave it be.
    data_d = {key: tuple(put(v) if hasattr(v, "shape") else v for v in val)
              for key, val in data_tuples.items()}
    _warm_up_nfft(data_tuples, put)
    return data_d, put(priorvec), put(initvec), put


def _warm_up_nfft(data_tuples, put):
    """Run tiny eager jax_finufft transforms at each eps the nfft data terms use.

    Parameters
    ----------
    data_tuples : dict
        The objective's data tuples. Their NFFTInfo entries may sit alone or in lists.
    put : callable
        Places a host array on the objective's device, as made by _place_jax_arrays.
    """
    eps_set = set()
    for val in data_tuples.values():
        for entry in val:
            for info in (entry if isinstance(entry, (list, tuple)) else [entry]):
                if isinstance(info, obsh.NFFTInfo):
                    eps_set.add(info.eps)
    if not eps_set:
        return
    from jax_finufft import nufft1, nufft2
    from jax_finufft.options import Opts

    # jax-finufft 1.3's finufft fills a shared kernel cache without a lock, so its first calls can
    # crash if two run at once. It always picks upsampling 1.25 or 2.0; tiny calls at both fill it.
    grid = put(np.ones((16, 16), dtype=complex))
    pts = put(np.linspace(-np.pi, np.pi, 8, endpoint=False))
    for eps in sorted(eps_set):
        for upsampfac in (1.25, 2.0):
            opts = Opts(upsampfac=upsampfac)
            vis = nufft2(grid, pts, pts, iflag=-1, eps=eps, opts=opts).block_until_ready()
            nufft1(grid.shape, vis, pts, pts, iflag=-1, eps=eps, opts=opts).block_until_ready()


def _prepare_jax_loss(initvec, config, which_solve, data_tuples, logfreqratio_list,
                      n_obs, dat_term, reg_term, priorvec, norm_reg, reg_params,
                      embed_mask, device=None):
    """Set up the loss with its data and image arrays already sitting on the device.

    The data, prior, and init arrays go to the device once and stay there, so x is the only
    thing that changes from one loss(x) call to the next -- which is what lets jax
    differentiate and compile it cleanly. make_value_and_grad_jax builds on this.

    Parameters
    ----------
    initvec ... embed_mask
        The same backend-objective arguments as compute_objective.
    device : jax device, optional
        Device to place the captured arrays on; None uses jax's default device.

    Returns
    -------
    loss : callable
        loss(x) -> scalar objective, with the data and image arrays already on the device.
    to_device : callable
        Places a host x0 on the same device as those arrays.
    """
    check_jax_supported(config.ttype, dat_term)
    data_d, prior_d, init_d, put = _place_jax_arrays(data_tuples, priorvec, initvec, device)

    def loss(x):
        return compute_objective(x, init_d, config, which_solve, data_d,
                                 logfreqratio_list, n_obs, dat_term, reg_term,
                                 prior_d, norm_reg, reg_params, embed_mask)

    return loss, put


def make_objective_jax(initvec, config, which_solve, data_tuples, logfreqratio_list,
                       n_obs, dat_term, reg_term, priorvec, norm_reg, reg_params,
                       embed_mask, device=None):
    """Wrap the jax objective as a plain fun(x) so scipy's L-BFGS-B can drive it.

    Returns fun(x) -> (value, gradient) in numpy, ready to pass straight to
    scipy.optimize.minimize(..., jac=True). The value and its autodiff gradient come out of
    one jitted call. This works for every pol mode and ttype, and is the easiest way to get a
    jax run that closely tracks the numpy result -- a good first step before moving to a fully
    on-device optimizer.

    scipy runs in Python and gets numpy arrays back at each step, but the objective and its
    gradient are computed on `device`, or on jax's default device (the GPU if there is one)
    when `device` is None. At every step x is copied to the device and the value and
    gradient are copied back. To avoid the copies, use an optax optimizer, which keeps
    everything on the device.

    Parameters
    ----------
    initvec ... embed_mask
        The same backend-objective arguments as compute_objective.
    device : jax device, optional
        Device the objective runs on; None uses jax's default device.

    Returns
    -------
    fun : callable
        fun(x) -> (value, gradient): takes a numpy x, returns a Python float and a numpy
        gradient, ready for scipy.optimize.minimize(..., jac=True).
    """
    import jax

    value_and_grad, _loss, to_device = make_value_and_grad_jax(
        initvec, config, which_solve, data_tuples, logfreqratio_list, n_obs,
        dat_term, reg_term, priorvec, norm_reg, reg_params, embed_mask, device=device)
    value_and_grad = jax.jit(value_and_grad)

    def fun(x):
        value, grad = value_and_grad(to_device(x))
        return float(value), np.asarray(grad, dtype=np.float64)

    return fun


def make_value_and_grad_jax(initvec, config, which_solve, data_tuples, logfreqratio_list,
                            n_obs, dat_term, reg_term, priorvec, norm_reg, reg_params,
                            embed_mask, device=None):
    """On-device value, gradient, and loss for an optax optimizer to run with.

    Returns jax's value_and_grad(loss), the loss on its own, and a helper that puts the
    starting x on the device. These come back un-jitted on purpose: optax compiles the whole
    iteration loop around them, so x lives on the device from start to finish with nothing
    copied back to numpy in between. That same on-device loop is what the multi-GPU sharding
    path builds on. If you want scipy instead, make_objective_jax wraps these.

    Parameters
    ----------
    initvec ... embed_mask
        The same backend-objective arguments as compute_objective.
    device : jax device, optional
        Device to run on; None uses jax's default device.

    Returns
    -------
    value_and_grad : callable
        Un-jitted jax value_and_grad(loss): x (on device) -> (value, gradient).
    loss : callable
        The scalar loss(x) on its own (optax's line search needs it).
    to_device : callable
        Places a host x0 on the device next to the captured arrays.
    """
    import jax

    loss, put = _prepare_jax_loss(initvec, config, which_solve, data_tuples,
                                  logfreqratio_list, n_obs, dat_term, reg_term,
                                  priorvec, norm_reg, reg_params, embed_mask, device)
    return jax.value_and_grad(loss), loss, put


def make_survey_value_and_grad(initvec, config, which_solve, data_tuples, logfreqratio_list,
                               n_obs, priorvec, norm_reg, base_reg_params, embed_mask,
                               device=None):
    """On-device handles for sweeping a grid of hyperparameters in one vmap.

    Same idea as make_value_and_grad_jax, except the data-term and reg-term weights and the
    RegParams scalars are passed in at call time as an hparams pytree rather than baked into the
    closure. That lets a single jax.vmap run a whole grid of hyperparameters at once while the
    config, data, and image structure stay fixed. hparams looks like
    {"dat_term": {name: weight}, "reg_term": {name: weight}, "reg_params": {field: scalar}};
    include every active key -- the ones you're sweeping vary across the batch, the rest are held
    constant. The extra chisq_dict(imcur) gives each term's reduced chi^2 for a result, regardless
    of the weights, which is how the survey ranks its Top Set.

    Parameters
    ----------
    initvec ... embed_mask
        Backend-objective arguments as in compute_objective, except there is no dat_term /
        reg_term here -- those arrive per call inside hparams.
    base_reg_params : RegParams
        Default RegParams; the swept scalars in hparams["reg_params"] override its fields.
    device : jax device, optional
        Device to run on; None uses jax's default device.

    Returns
    -------
    value_and_grad : callable
        value_and_grad(x, hparams) -> (value, gradient), differentiated w.r.t. x.
    loss : callable
        loss(x, hparams) -> scalar objective.
    to_device : callable
        Places a host x0 on the device.
    chisq_dict : callable
        chisq_dict(imcur) -> per-term reduced chi^2, weight-independent, for ranking.

    Raises
    ------
    ValueError
        If the transform or a data term has no jax kernel, or if `n_obs` is not 1.
    """
    import jax

    check_jax_supported(config.ttype, data_tuples)

    # TODO: lift this. A keying bug, not a design limit: dat_keys wants bare term names, but
    # with several observations they arrive suffixed and get suffixed again (KeyError
    # 'vis_0_0'). Stripping the suffix looks enough, but that path has no test coverage yet.
    if n_obs != 1:
        raise ValueError(
            f"the survey handles a single observation, got {n_obs}; pass one Obsdata, or "
            f"run a survey per observation.")

    data_d, prior_d, init_d, put = _place_jax_arrays(data_tuples, priorvec, initvec, device)
    dat_keys = sorted(data_d)            # single-frequency survey: keys are the data-term names

    def loss(x, hparams):
        reg_params = base_reg_params._replace(**hparams["reg_params"])
        return compute_objective(x, init_d, config, which_solve, data_d, logfreqratio_list,
                                 n_obs, hparams["dat_term"], hparams["reg_term"], prior_d,
                                 norm_reg, reg_params, embed_mask)

    def chisq_dict(imcur):
        return compute_chisq_dict(imcur, dat_keys, config, data_d, logfreqratio_list,
                                  n_obs, embed_mask)

    return jax.value_and_grad(loss, argnums=0), loss, put, chisq_dict
