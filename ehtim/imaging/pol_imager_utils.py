# pol_imager_utils.py
# General imager functions for polarimetric VLBI data
#
#    Copyright (C) 2018 Andrew Chael
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <http://www.gnu.org/licenses/>.

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.recfunctions import rename_fields

from ehtim.backends import array_namespace
from ehtim.const_def import (
    FFT_PAD_DEFAULT,
    GRIDDER_P_RAD_DEFAULT,
    NFFT_EPS_DEFAULT,
    NFFT_NTHREADS_DEFAULT,
    RADPERAS,
)
from ehtim.imaging.imager_utils import apply_systematic_noise_snrcut
from ehtim.observing.obs_helpers import NFFTInfo, adjoint_dot, ftmatrix, nufft2_backend, ticks

# Floor on the polarization fraction m for the entropy regularizer: I*log(m) is
# -inf at an unpolarized pixel, which polcv can reach exactly.
MFRAC_FLOOR = 1e-12

TANWIDTH_M = 0.5
TANWIDTH_V = 1
TANWIDTH_PSI = 1
POL_SOLVE_DEFAULT = (0,1,1,0)
POL_SOLVE_DEFAULT_V = (0,0,0,1)
RANDOMFLOOR=True

##################################################################################################
# Constants & Definitions
##################################################################################################

NORM_REGULARIZER = True
DATATERMS_POL = ['pvis', 'm','vvis']
REGULARIZERS_POL = ['msimple', 'hw', 'ptv', 'ptv2', 'l1v', 'l2v', 'vtv', 'vtv2', 'vflux']

nit = 0 # global variable to track the iteration number in the plotting callback

# CONVENTIONS
# P = M = RL = Q+iU = I \rho cos(\psi) e^(i\phi)
# \phi = 2\chi = 2*EVPA
# m = abs(Q+iU)/I = I \rho cos(\psi)
# rho = Sqrt(Q^2 + U^2 + V^2)/I
# V = I \rho sin(\psi)
# v = V/I = \rho sin(\psi)
# imarr = (I, \rho, \phi, \psi)

##################################################################################################
# Linear Polarimetric image representations and Change of Variables
##################################################################################################

def make_i_image(imarr):
    """return total intensity image
    """

    return imarr[0]

def make_p_image(imarr):
    """construct a polarimetric image P = RL = Q + iU (see CONVENTIONS at top)
    """

    xp = array_namespace(imarr)
    pimage = imarr[0] * imarr[1] * xp.exp(1j*imarr[2]) * xp.cos(imarr[3])

    return pimage

def make_m_image(imarr):
    """construct a polarimetric ratrio image abs(P/I) = abs(Q + iU)/I
    """

    xp = array_namespace(imarr)
    mimage = imarr[1] * xp.cos(imarr[3])

    return mimage

def make_chi_image(imarr):
    """construct an EVPA image
    """
    # NOTE! We replaced EVPA chi with phi=2chi in the imarr
    chiimage = 0.5*imarr[2]

    return chiimage

def make_psi_image(imarr):
    """construct a circular polarization angle image
    """
    psiimage = imarr[3]

    return psiimage

def make_q_image(imarr):
    """construct an image of stokes Q
    """

    # NOTE! We replaced EVPA chi with phi=2chi in the imarr
    xp = array_namespace(imarr)
    qimage = imarr[0] * imarr[1] * xp.cos(imarr[2]) *  xp.cos(imarr[3])

    return qimage

def make_u_image(imarr):
    """construct an image of stokes U
    """
    # NOTE! We replaced EVPA chi with phi=2chi in the imarr
    xp = array_namespace(imarr)
    uimage = imarr[0] * imarr[1] * xp.sin(imarr[2]) *  xp.cos(imarr[3])

    return uimage

def make_v_image(imarr):
    """construct an image of stokes V
    """

    xp = array_namespace(imarr)
    vimage = imarr[0] * imarr[1] * xp.sin(imarr[3])

    return vimage

def make_vf_image(imarr):
    """construct an image of stokes V/I
    """

    xp = array_namespace(imarr)
    vfimage = imarr[1] * xp.sin(imarr[3])

    return vfimage

def polcv(imarr):
    r"""change of variables rho(rho') from range (-inf, inf) to (0,1)
       and \psi(\psi') from range (-inf, inf) to (-pi/2, pi/2)
       input is solver values, output is physical values
    """

    xp = array_namespace(imarr)
    rho_prime =  imarr[1]
    rho = 0.5 + xp.arctan(rho_prime/TANWIDTH_M)/np.pi

    psi_prime = imarr[3]
    psi = xp.arctan(psi_prime/TANWIDTH_PSI)

    out = xp.stack((imarr[0], rho, imarr[2], psi))
    return out

def polcv_r(imarr):
    r"""Reverse change of variables rho'(rho) from range (0,1) to (-inf, inf)
       and \psi'(\psi) from range (-pi/2, pi/2) to (-inf, inf)
       input is physical values, output is solver values
    """

    rho = imarr[1]
    rho_prime = TANWIDTH_M*np.tan(np.pi*(rho - 0.5))

    psi = imarr[3]
    psi_prime = TANWIDTH_PSI*np.tan(psi)

    out = np.array((imarr[0], rho_prime, imarr[2], psi_prime))

    return out

def polcv_grad(imarr, gradarr):
    """Apply J^T @ gradarr for polcv.

    Diagonal Jacobian on slots 1 and 3; slot 2 (phi) passes through.

    Parameters
    ----------
    imarr : np.ndarray, shape (4, ...)
        Solver-space image array.
    gradarr : np.ndarray, shape (4, ...)
        Gradient w.r.t. physical components phys[0:4]. gradarr[0] is unused.

    Returns
    -------
    out : np.ndarray, shape (3, ...)
        Gradient w.r.t. solver slots (1, 2, 3).
    """
    rho_pre = imarr[1]
    psi_pre = imarr[3]
    drho_dpre = 1 / (TANWIDTH_M * np.pi * (1 + (rho_pre / TANWIDTH_M) ** 2))
    dpsi_dpre = 1 / (TANWIDTH_PSI * (1 + (psi_pre / TANWIDTH_PSI) ** 2))

    out = np.empty((3,) + gradarr.shape[1:])
    out[0] = drho_dpre * gradarr[1]
    out[1] = gradarr[2]
    out[2] = dpsi_dpre * gradarr[3]
    return out


def rho_psi_from_mfrac_vfrac(xp, mfrac, vfrac):
    """Polar coordinates (rho, psi) of the (mfrac, vfrac) polarization vector.

    rho = sqrt(mfrac^2 + vfrac^2), psi = arcsin(vfrac/rho), guarded so jax.grad
    stays finite at zero-polarization pixels (the sqrt(0) and arcsin(+/-1)
    singularities). Values are unchanged where rho > 0 and |vfrac/rho| < 1.
    """
    r2 = mfrac**2 + vfrac**2
    rho = xp.where(r2 > 0, xp.sqrt(xp.where(r2 > 0, r2, 1.0)), 0.0)
    s = vfrac / xp.where(rho > 0, rho, 1.0)
    inbound = xp.abs(s) < 1
    psi = xp.where(inbound, xp.arcsin(xp.where(inbound, s, 0.0)), xp.sign(s) * (np.pi / 2))
    return rho, psi


def mcv(imarr):
    """change of variables m(n') from range (-inf, inf) to (0,1) keeping v=V/I fixed
       input is solver values, output is physical values
    """

    xp = array_namespace(imarr)
    vfrac = imarr[3] # with this transform, imarr[3] holds vfrac = \rho sin(\psi)
    mfrac_max = 1-xp.abs(vfrac)

    # transformed imarr[1] is m' --> the transformed mfrac = \rho cos(\psi)
    mfrac_prime =  imarr[1]
    mfrac = mfrac_max*(0.5 + xp.arctan(mfrac_prime/TANWIDTH_M)/np.pi)

    rho, psi = rho_psi_from_mfrac_vfrac(xp, mfrac, vfrac)

    out = xp.stack((imarr[0], rho, imarr[2], psi))
    return out

def mcv_r(imarr):
    """Reverse change of variables m'(m) from range (0,1-|v|) to (-inf, inf) keeping v=V/I fixed
       input is physical values, output is solver values
    """
    rho = imarr[1]
    psi = imarr[3]
    mfrac = rho*np.cos(psi)
    vfrac = rho*np.sin(psi)
    mfrac_max = 1-np.abs(vfrac)
    if np.any(mfrac_max>1):
        raise Exception("mfrac_max>1 in mcv_r!")

    mfrac_prime = TANWIDTH_M*np.tan(np.pi*(mfrac/mfrac_max - 0.5))
    # when using this transform, transformed imarr[3] is the fixed vfrac=\rho sin(\psi)
    out = np.array((imarr[0], mfrac_prime, imarr[2], vfrac))
    return out

def mcv_grad(imarr, gradarr):
    """Apply J^T @ gradarr for mcv (mprime → rho, psi; vfrac held constant).

    phys[1]=rho and phys[3]=psi both depend on mprime via mfrac,
    so the Jacobian has off-diagonal terms.
    Slot 3 of the result is zero because vfrac is held constant.

    Parameters
    ----------
    imarr : np.ndarray, shape (4, ...)
        Solver-space image array.
    gradarr : np.ndarray, shape (4, ...)
        Gradient w.r.t. physical components phys[0:4]. gradarr[0] is unused.

    Returns
    -------
    out : np.ndarray, shape (3, ...)
        Gradient w.r.t. solver slots (1, 2, 3).
    """

    # when using this transform, transformed imarr[3] is the fixed vfrac=\rho sin(\psi)
    vfrac = imarr[3]
    mfrac_max = 1 - np.abs(vfrac)

    # transformed imarr[1] is m' --> the transformed mfrac = \rho cos(\psi)
    mprime = imarr[1]
    mfrac = mfrac_max * (0.5 + np.arctan(mprime / TANWIDTH_M) / np.pi)
    rho = np.sqrt(mfrac ** 2 + vfrac ** 2)

    # gradient of m(m') transformation (from original polarimetric imaging paper)
    dm_dmprime = mfrac_max / (TANWIDTH_M * np.pi * (1 + (mprime / TANWIDTH_M) ** 2))

    # Avoid 0/0 when total polarization is zero; in that limit both terms vanish.
    safe_rho = np.where(rho > 0, rho, 1.0)

    # Jacobian terms
    drho_dmprime = (mfrac / safe_rho) * dm_dmprime
    dpsi_dmprime = -(vfrac * np.sign(mfrac)) / (safe_rho ** 2) * dm_dmprime

    # package result
    out = np.empty((3,) + gradarr.shape[1:])
    out[0] = drho_dmprime * gradarr[1] + dpsi_dmprime * gradarr[3]
    out[1] = gradarr[2]
    out[2] = 0.0
    return out

def vcv(imarr):
    """change of variables for v(v') from range (-inf,inf) to (-1+|m|,1-|m|) keeping m=P/I fixed
       input is solver values, output is physical values"""

    xp = array_namespace(imarr)
    mfrac = imarr[1] # when using this transform, we interpret transformed imarr[1] as mfrac=\rho cos(\psi)
    vfrac_max = 1-xp.abs(mfrac)

    # transformed imarr[3] is v' --> the transformed vfrac = \rho sin(\psi)
    vfrac_prime = imarr[3]
    vfrac = 2*vfrac_max*xp.arctan(vfrac_prime/TANWIDTH_V)/np.pi

    rho, psi = rho_psi_from_mfrac_vfrac(xp, mfrac, vfrac)

    out = xp.stack((imarr[0], rho, imarr[2], psi))
    return out

def vcv_r(imarr):
    """Reverse change of variables for v'(v) from range(-1+|m|,1-|m|) to (-inf,inf) keeping m=P/I fixed
       input is physical values, output is solver values"""
    rho = imarr[1]
    psi = imarr[3]
    mfrac = rho*np.cos(psi)
    vfrac = rho*np.sin(psi)
    vfrac_max = 1-np.abs(mfrac)
    if np.any(vfrac_max>1):
        raise Exception("vfrac_max>1 in vcv_r!")

    vfrac_prime = TANWIDTH_V*np.tan(np.pi*vfrac/(2*vfrac_max))
    # when using this transform, transformed imarr[1] is the fixed mfrac=\rho cos(\psi)
    out = np.array((imarr[0], mfrac, imarr[2], vfrac_prime))
    return out

def vcv_grad(imarr, gradarr):
    """Apply J^T @ gradarr for vcv (vprime → rho, psi; mfrac held constant).

    phys[1]=rho and phys[3]=psi both depend on vprime via vfrac,
    so the Jacobian has off-diagonal terms.
    Slot 1 of the result is zero because mfrac is held constant.

    Parameters
    ----------
    imarr : np.ndarray, shape (4, ...)
        Solver-space image array.
    gradarr : np.ndarray, shape (4, ...)
        Gradient w.r.t. physical components phys[0:4]. gradarr[0] is unused.

    Returns
    -------
    out : np.ndarray, shape (3, ...)
        Gradient w.r.t. solver slots (1, 2, 3).
    """
    # when using this transform, transformed imarr[1] is the fixed mfrac=\rho cos(\psi)
    mfrac = imarr[1]
    vfrac_max = 1 - np.abs(mfrac)

    # transformed imarr[3] is v' --> the transformed vfrac = \rho sin(\psi)
    vprime = imarr[3]
    vfrac = 2 * vfrac_max * np.arctan(vprime / TANWIDTH_V) / np.pi
    rho = np.sqrt(mfrac ** 2 + vfrac ** 2)

    # gradient of v(v') transformation (from M87 Paper IX)
    dv_dvprime = 2 * vfrac_max / (TANWIDTH_V * np.pi * (1 + (vprime / TANWIDTH_V) ** 2))

    # Avoid 0/0 when total polarization is zero; in that limit both terms vanish.
    safe_rho = np.where(rho > 0, rho, 1.0)

    # Jacobian terms
    drho_dvprime = (vfrac / safe_rho) * dv_dvprime
    dpsi_dvprime = (np.abs(mfrac) / (safe_rho ** 2)) * dv_dvprime

    # package result
    out = np.empty((3,) + gradarr.shape[1:])
    out[0] = 0.0
    out[1] = gradarr[2]
    out[2] = drho_dvprime * gradarr[1] + dpsi_dvprime * gradarr[3]
    return out


##################################################################################################
# Wrapper Functions (Backward Compatibility Shims)
##################################################################################################

def polchisq(imarr, A, data, sigma, dtype, ttype='direct', mask=[]):
    """Return chi^2 for a polarimetric data term.

    Thin shim around imager_backend.compute_chisq_term retained for backward
    compatibility. New code should call compute_chisq_term directly.
    """
    from ehtim.imaging.imager_backend import compute_chisq_term
    if dtype not in DATATERMS_POL:
        raise Exception(f"data term {dtype!r} is not a polarimetric data term")
    return compute_chisq_term(imarr, dtype, A, data, sigma,
                              ttype=ttype, mask=mask)


def polchisqgrad(imarr, A, data, sigma, dtype, ttype='direct', mask=[],
                 pol_solve=POL_SOLVE_DEFAULT):
    """Return chi^2 gradient for a polarimetric data term.

    Thin shim around imager_backend.compute_chisqgrad_term retained for
    backward compatibility. New code should call compute_chisqgrad_term
    directly.

    pol_solve here is the gating mask passed straight to the kernels: it flags
    the required physical gradients (I, rho, phi, psi), not the solver DOFs.
    For mcv/vcv imaging pass physical_grad_slots(dof_mask, transforms), not the
    raw DOF mask.
    """
    from ehtim.imaging.imager_backend import compute_chisqgrad_term
    if dtype not in DATATERMS_POL:
        raise Exception(f"data term {dtype!r} is not a polarimetric data term")
    return compute_chisqgrad_term(imarr, dtype, A, data, sigma,
                                  ttype=ttype, mask=mask, pol_solve=pol_solve)


def polregularizer(imarr, priorarr, mask, flux, pflux, vflux, xdim, ydim, psize, stype, **kwargs):
    """Return the regularizer value for a polarimetric regularizer.

    Thin shim around imager_backend.compute_regularizer_term retained for
    backward compatibility. New code should call compute_regularizer_term
    directly. `priorarr` is currently not consumed by any pol regularizer.
    """
    from ehtim.imaging.imager_backend import compute_regularizer_term
    if stype not in REGULARIZERS_POL:
        raise Exception(f"regularizer term {stype!r} is not a polarimetric regularizer")
    return compute_regularizer_term(imarr, stype, mask,
                                    flux=flux, pflux=pflux, vflux=vflux,
                                    xdim=xdim, ydim=ydim, psize=psize, **kwargs)


def polregularizergrad(imarr, priorarr, mask, flux, pflux, vflux, xdim, ydim, psize, stype, **kwargs):
    """Return the regularizer gradient for a polarimetric regularizer.

    Thin shim around imager_backend.compute_regularizergrad_term retained for
    backward compatibility. New code should call compute_regularizergrad_term
    directly.
    """
    from ehtim.imaging.imager_backend import compute_regularizergrad_term
    if stype not in REGULARIZERS_POL:
        raise Exception(f"regularizer term {stype!r} is not a polarimetric regularizer")
    return compute_regularizergrad_term(imarr, stype, mask,
                                        flux=flux, pflux=pflux, vflux=vflux,
                                        xdim=xdim, ydim=ydim, psize=psize, **kwargs)


def polchisqdata(Obsdata, Prior, mask, dtype, **kwargs):
    """Return (data, sigma, A) for a polarimetric data term.

    Thin shim around imager_backend.compute_chisqdata_term retained for
    backward compatibility. New code should call compute_chisqdata_term
    directly.
    """
    from ehtim.imaging.imager_backend import (
        ImagerConfig,
        MfConfig,
        compute_chisqdata_term,
    )
    ttype = kwargs.pop('ttype', 'direct')
    pol = kwargs.pop('pol', 'I')
    if dtype not in DATATERMS_POL:
        raise Exception(f"data term {dtype!r} is not a polarimetric data term")
    config = ImagerConfig(
        pol=pol, transforms=[], ttype=ttype, mf=False,
        mf_config=MfConfig(mf_order=0, mf_order_pol=0, mf_rm=0, mf_cm=0),
    )
    return compute_chisqdata_term(Obsdata, Prior, mask, dtype, config, **kwargs)


##################################################################################################
# DFT Chi-squared and Gradient Functions
##################################################################################################

def chisq_p(imarr, Amatrix, p, sigmap):
    """Polarimetric visibility chi-squared
    """

    xp = array_namespace(imarr)
    pimage = make_p_image(imarr)
    psamples = xp.dot(Amatrix, pimage)
    chisq =  xp.sum(xp.abs(p - psamples)**2/(sigmap**2)) / (2*len(p))
    return chisq

def chisqgrad_p(imarr, Amatrix, p, sigmap,pol_solve=POL_SOLVE_DEFAULT):
    """Polarimetric visibility chi-squared gradient

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    gradout = np.zeros(imarr.shape)

    iimage = make_i_image(imarr)
    pimage = make_p_image(imarr)
    mimage = make_m_image(imarr)
    chiimage = make_chi_image(imarr)
    psiimage = make_psi_image(imarr)

    psamples = np.dot(Amatrix, pimage)
    pdiff = (p - psamples) / (sigmap**2)

    adj_pdiff = adjoint_dot(Amatrix, pdiff)

    # dchi2/dI
    if pol_solve[0]!=0:
        gradi = -np.real(mimage * np.exp(-2j*chiimage) * adj_pdiff) / len(p)
        gradout[0] = gradi
    # dchi2/drho
    if pol_solve[1]!=0:
        gradm = -np.real(iimage * np.exp(-2j*chiimage) * adj_pdiff) / len(p)
        gradrho = gradm * np.cos(psiimage)
        gradout[1] = gradrho
    # dchi2/dphi
    if pol_solve[2]!=0:
        gradchi = -2 * np.imag(pimage.conj() * adj_pdiff) / len(p)
        gradphi = 0.5*gradchi
        gradout[2] = gradphi
    # dchi2/dpsi
    if pol_solve[3]!=0:
        gradm = -np.real(iimage * np.exp(-2j*chiimage) * adj_pdiff) / len(p)
        gradpsi = gradm * (-mimage*np.tan(psiimage))
        gradout[3] = gradpsi

    return gradout

def chisq_m(imarr, Amatrix, m, sigmam):
    """Polarimetric ratio chi-squared
    """

    xp = array_namespace(imarr)
    iimage = make_i_image(imarr)
    pimage = make_p_image(imarr)
    msamples = xp.dot(Amatrix, pimage) / xp.dot(Amatrix, iimage)
    chisq = xp.sum(xp.abs(m - msamples)**2/(sigmam**2)) / (2*len(m))
    return chisq

def chisqgrad_m(imarr, Amatrix, m, sigmam,pol_solve=POL_SOLVE_DEFAULT):
    """The gradient of the polarimetric ratio chisq

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    gradout = np.zeros(imarr.shape)

    iimage = make_i_image(imarr)
    pimage = make_p_image(imarr)
    mimage = make_m_image(imarr)
    chiimage = make_chi_image(imarr)
    psiimage = make_psi_image(imarr)

    isamples = np.dot(Amatrix, iimage)
    psamples = np.dot(Amatrix, pimage)
    msamples = psamples/isamples
    mdiff = (m - msamples) / (isamples.conj() * sigmam**2)

    adj_mdiff = adjoint_dot(Amatrix, mdiff)

    # dchi2/dI
    if pol_solve[0]!=0:
        gradi = (-np.real(mimage * np.exp(-2j*chiimage) * adj_mdiff) / len(m) +
                  np.real(adjoint_dot(Amatrix, msamples.conj() * mdiff)) / len(m))
        gradout[0] = gradi
    # dchi2/drho
    if pol_solve[1]!=0:
        gradm = -np.real(iimage*np.exp(-2j*chiimage) * adj_mdiff) / len(m)
        gradrho = gradm * np.cos(psiimage)
        gradout[1] = gradrho
    # dchi2/dphi
    if pol_solve[2]!=0:
        gradchi = -2 * np.imag(pimage.conj() * adj_mdiff) / len(m)
        gradphi = 0.5*gradchi
        gradout[2] = gradphi
    # dchi2/dpsi
    if pol_solve[3]!=0:
        gradm = -np.real(iimage*np.exp(-2j*chiimage) * adj_mdiff) / len(m)
        gradpsi = gradm * (-mimage*np.tan(psiimage))
        gradout[3] = gradpsi


    return gradout

def chisq_vvis(imarr, Amatrix, v, sigmav):
    """V visibility chi-squared
    """

    xp = array_namespace(imarr)
    vimage = make_v_image(imarr)
    vsamples = xp.dot(Amatrix, vimage)
    chisq =  xp.sum(xp.abs(v - vsamples)**2/(sigmav**2)) / (2*len(v))
    return chisq

def chisqgrad_vvis(imarr, Amatrix, v, sigmav, pol_solve=POL_SOLVE_DEFAULT_V):
    """V visibility chi-squared gradient

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """

    gradout = np.zeros(imarr.shape)

    iimage = make_i_image(imarr)
    vimage = make_v_image(imarr)
    vfimage = make_vf_image(imarr)
    psiimage = make_psi_image(imarr)

    vsamples = np.dot(Amatrix, vimage)
    vdiff = (v - vsamples) / (sigmav**2)

    adj_vdiff = adjoint_dot(Amatrix, vdiff)

    # dchi2/dI
    if pol_solve[0]!=0:
        gradi = -np.real(vfimage * adj_vdiff) / len(v)
        gradout[0] = gradi
    # dchi2/drho
    if pol_solve[1]!=0:
        gradv = -np.real(iimage * adj_vdiff) / len(v)
        gradrho = gradv*np.sin(psiimage)
        gradout[1] = gradrho
    # dchi2/dpsi
    if pol_solve[3]!=0:
        gradv = -np.real(iimage * adj_vdiff) / len(v)
        gradpsi = gradv * make_m_image(imarr)
        gradout[3] = gradpsi

    return gradout

##################################################################################################
# NFFT Chi-squared and Gradient Functions
##################################################################################################
def chisq_p_nfft(imarr, A, p, sigmap):
    """P visibility chi-squared from nfft
    """
    xp = array_namespace(imarr)
    pimage = make_p_image(imarr)
    psamples = nufft2_backend(pimage, A[0]) * A[0].pulsefac
    return xp.sum(xp.abs(p - psamples)**2/(sigmap**2)) / (2*len(p))

def chisqgrad_p_nfft(imarr, A, p, sigmap,pol_solve=POL_SOLVE_DEFAULT):
    """P visibility chi-squared gradient

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    gradout = np.zeros(imarr.shape)

    iimage = make_i_image(imarr)
    pimage = make_p_image(imarr)
    mimage = make_m_image(imarr)
    chiimage = make_chi_image(imarr)
    psiimage = make_psi_image(imarr)

    #get nfft object
    nfft_info = A[0]
    plan = nfft_info.plan
    pulsefac = nfft_info.pulsefac

    #compute uniform --> nonuniform transform
    plan.f_hat = pimage.copy().reshape((nfft_info.ydim,nfft_info.xdim)).T
    plan.trafo()
    psamples = plan.f.copy()*pulsefac

    # compute gradient
    pdiff_vec = (-1.0/len(p)) * (p - psamples) / (sigmap**2) * pulsefac.conj()
    plan.f = pdiff_vec
    plan.adjoint()
    ppart = (plan.f_hat.copy().T).reshape(nfft_info.xdim*nfft_info.ydim)

    # dchi2/dI
    if pol_solve[0]!=0:
        gradi = np.real(mimage * np.exp(-2j*chiimage) * ppart)
        gradout[0] = gradi
    # dchi2/drho
    if pol_solve[1]!=0:
        gradm = np.real(iimage*np.exp(-2j*chiimage) *ppart)
        gradrho = gradm * np.cos(psiimage)
        gradout[1] = gradrho
    # dchi2/dphi
    if pol_solve[2]!=0:
        gradchi = 2 * np.imag(pimage.conj() * ppart)
        gradphi = 0.5*gradchi
        gradout[2] = gradphi
    # dchi2/dpsi
    if pol_solve[3]!=0:
        gradm = np.real(iimage*np.exp(-2j*chiimage) *ppart)
        gradpsi = gradm * (-mimage*np.tan(psiimage))
        gradout[3] = gradpsi

    return gradout


def chisq_m_nfft(imarr, A, m, sigmam):
    """Polarimetric ratio chi-squared from nfft
    """
    xp = array_namespace(imarr)
    iimage = make_i_image(imarr)
    pimage = make_p_image(imarr)
    isamples = nufft2_backend(iimage, A[0]) * A[0].pulsefac
    psamples = nufft2_backend(pimage, A[0]) * A[0].pulsefac
    msamples = psamples / isamples
    return xp.sum(xp.abs(m - msamples)**2/(sigmam**2)) / (2*len(m))

def chisqgrad_m_nfft(imarr, A, m, sigmam,pol_solve=POL_SOLVE_DEFAULT):
    """Polarimetric ratio chi-squared gradient

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    gradout = np.zeros(imarr.shape)

    iimage = make_i_image(imarr)
    pimage = make_p_image(imarr)
    mimage = make_m_image(imarr)
    chiimage = make_chi_image(imarr)
    psiimage = make_psi_image(imarr)

    #get nfft object
    nfft_info = A[0]
    plan = nfft_info.plan
    pulsefac = nfft_info.pulsefac

    #compute uniform --> nonuniform transform
    plan.f_hat = iimage.copy().reshape((nfft_info.ydim,nfft_info.xdim)).T
    plan.trafo()
    isamples = plan.f.copy()*pulsefac

    plan.f_hat = pimage.copy().reshape((nfft_info.ydim,nfft_info.xdim)).T
    plan.trafo()
    psamples = plan.f.copy()*pulsefac

    # compute gradient
    msamples = psamples/isamples
    mdiff_vec = (-1./len(m))*(m - msamples) / (isamples.conj() * sigmam**2) * pulsefac.conj()
    plan.f = mdiff_vec
    plan.adjoint()
    mpart = (plan.f_hat.copy().T).reshape(nfft_info.xdim*nfft_info.ydim)

    # dchi2/dI
    if pol_solve[0]!=0:
        plan.f = mdiff_vec * msamples.conj()
        plan.adjoint()
        mpart2 = (plan.f_hat.copy().T).reshape(nfft_info.xdim*nfft_info.ydim)

        gradi = (np.real(mimage * np.exp(-2j*chiimage) * mpart) - np.real(mpart2))
        gradout[0] = gradi
    # dchi2/drho
    if pol_solve[1]!=0:
        gradm = np.real(iimage*np.exp(-2j*chiimage) * mpart)
        gradrho = gradm * np.cos(psiimage)
        gradout[1] = gradrho
    # dchi2/dphi
    if pol_solve[2]!=0:
        gradchi = 2 * np.imag(pimage.conj() * mpart)
        gradphi = 0.5*gradchi
        gradout[2] = gradphi
    # dchi2/dpsi
    if pol_solve[3]!=0:
        gradm = np.real(iimage*np.exp(-2j*chiimage) * mpart)
        gradpsi = gradm * (-mimage*np.tan(psiimage))
        gradout[3] = gradpsi

    return gradout

def chisq_vvis_nfft(imarr, A, v, sigmav):
    """V visibility chi-squared from nfft
    """
    xp = array_namespace(imarr)
    vimage = make_v_image(imarr)
    vsamples = nufft2_backend(vimage, A[0]) * A[0].pulsefac
    return xp.sum(xp.abs(v - vsamples)**2/(sigmav**2)) / (2*len(v))

def chisqgrad_vvis_nfft(imarr, A, v, sigmav,pol_solve=POL_SOLVE_DEFAULT):
    """V visibility chi-squared gradient

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    gradout = np.zeros(imarr.shape)

    iimage = make_i_image(imarr)
    vimage = make_v_image(imarr)
    vfimage = make_vf_image(imarr)
    psiimage = make_psi_image(imarr)

    #get nfft object
    nfft_info = A[0]
    plan = nfft_info.plan
    pulsefac = nfft_info.pulsefac

    #compute uniform --> nonuniform transform
    iimage = imarr[0]
    vimage = make_v_image(imarr)
    plan.f_hat = vimage.copy().reshape((nfft_info.ydim,nfft_info.xdim)).T
    plan.trafo()
    vsamples = plan.f.copy()*pulsefac

    # compute gradient
    vdiff_vec = (-1.0/len(v)) * (v - vsamples) / (sigmav**2) * pulsefac.conj()
    plan.f = vdiff_vec
    plan.adjoint()
    vpart = (plan.f_hat.copy().T).reshape(nfft_info.xdim*nfft_info.ydim)

    # dchi2/dI
    if pol_solve[0]!=0:
        gradi = np.real(vfimage*vpart)
        gradout[0] = gradi
    # dchi2/drho
    if pol_solve[1]!=0:
        gradv = np.real(iimage*vpart)
        gradrho = gradv*np.sin(psiimage)
        gradout[1] = gradrho
    # dchi2/dpsi
    if pol_solve[3]!=0:
        gradv = np.real(iimage*vpart)
        gradpsi = gradv * make_m_image(imarr)
        gradout[3] = gradpsi

    return gradout


##################################################################################################
# Polarimetric regularizers
#
# Each `reg_X` / `reggrad_X` implements a polarimetric regularizer with the
# uniform `(imarr, mask, **kwargs)` signature used by the `_REGULARIZER_DISPATCH`
# table in `imager_backend.py`.
#
# Each returns the penalty value (defined positive; cf the old entropy style negative regularizers).
# Spatial regularizers (ptv, vtv, vtv2) use `embed_imarr` (not `embed`) for the pre-step
# and slice the gradient as `g[:, mask]` since the pol gradient is shaped (4, nimage)
# (one row per Stokes component, gated on `pol_solve[0..3]`).
##################################################################################################

def reg_msimple(imarr, mask, **kwargs):
    """Simple polarimetric entropy regularizer."""
    xp = array_namespace(imarr)
    flux = kwargs['flux']
    norm = flux if kwargs.get('norm_reg', True) else 1

    iimage = make_i_image(imarr)
    mimage = xp.maximum(make_m_image(imarr), MFRAC_FLOOR)
    return xp.sum(iimage * xp.log(mimage)) / norm


def reggrad_msimple(imarr, mask, **kwargs):
    """Gradient of the simple polarimetric entropy regularizer.

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT)

    flux = kwargs['flux']
    norm = flux if kwargs.get('norm_reg', True) else 1

    iimage = make_i_image(imarr)
    mimage = make_m_image(imarr)
    psiimage = make_psi_image(imarr)

    # The value floors m, so the gradient is flat below the floor.
    active = mimage > MFRAC_FLOOR
    msafe = np.maximum(mimage, MFRAC_FLOOR)

    gradout = np.zeros(imarr.shape)
    # dR/dI
    if pol_solve[0] != 0:
        gradout[0] = np.log(msafe)
    # dR/drho; dm/drho = cos(psi)
    if pol_solve[1] != 0:
        gradout[1] = np.where(active, iimage / msafe, 0.0) * np.cos(psiimage)
    # dR/dpsi; dm/dpsi = -m*tan(psi), so the 1/m cancels outright
    if pol_solve[3] != 0:
        gradout[3] = np.where(active, -iimage * np.tan(psiimage), 0.0)
    return gradout / norm


def reg_hw(imarr, mask, **kwargs):
    """Holdaway-Wardle polarimetric entropy regularizer."""
    xp = array_namespace(imarr)
    flux = kwargs['flux']
    norm = flux if kwargs.get('norm_reg', True) else 1

    iimage = make_i_image(imarr)
    mimage = make_m_image(imarr)
    return xp.sum(iimage * (((1+mimage)/2) * xp.log((1+mimage)/2)
                            + ((1-mimage)/2) * xp.log((1-mimage)/2))) / norm


def reggrad_hw(imarr, mask, **kwargs):
    """Gradient of the Holdaway-Wardle polarimetric entropy regularizer.

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT)

    flux = kwargs['flux']
    norm = flux if kwargs.get('norm_reg', True) else 1

    iimage = make_i_image(imarr)
    mimage = make_m_image(imarr)
    psiimage = make_psi_image(imarr)

    gradout = np.zeros(imarr.shape)
    # dR/dI
    if pol_solve[0] != 0:
        gradout[0] = (((1+mimage)/2) * np.log((1+mimage)/2)
                      + ((1-mimage)/2) * np.log((1-mimage)/2))
    # dR/drho
    if pol_solve[1] != 0:
        gradm = iimage * np.arctanh(mimage)
        gradout[1] = gradm * np.cos(psiimage)
    # dR/dpsi
    if pol_solve[3] != 0:
        gradm = iimage * np.arctanh(mimage)
        gradout[3] = gradm * (-mimage * np.tan(psiimage))
    return gradout / norm


def reg_ptv(imarr, mask, **kwargs):
    """Linear polarimetric total-variation regularizer."""
    # embed image if masked
    from ehtim.imaging.imager_utils import _safe_sqrt, embed_imarr
    xp = array_namespace(imarr)
    if np.any(np.invert(mask)):
        imarr = embed_imarr(imarr, mask, randomfloor=True)

    # parameters and normalization
    flux = kwargs['flux']
    nx, ny, psize = kwargs['xdim'], kwargs['ydim'], kwargs['psize']
    beam_size = kwargs.get('beam_size', 1) or psize
    norm = flux * psize / beam_size if kwargs.get('norm_reg', True) else 1

    # compute TV
    pimage = make_p_image(imarr)
    im = pimage.reshape(ny, nx)
    mask2d = mask.reshape(ny, nx)
    impad = xp.pad(im, 1, mode='edge')
    maskpad = np.pad(mask2d, 1, mode='edge')
    # Shift the mask with P so a neighbor outside the mask contributes no edge.
    m_l1 = np.roll(maskpad, -1, axis=0)[1:ny+1, 1:nx+1]
    m_l2 = np.roll(maskpad, -1, axis=1)[1:ny+1, 1:nx+1]
    im_l1 = xp.where(m_l1, xp.roll(impad, -1, axis=0)[1:ny+1, 1:nx+1], im)
    im_l2 = xp.where(m_l2, xp.roll(impad, -1, axis=1)[1:ny+1, 1:nx+1], im)
    # _safe_sqrt keeps the jax gradient finite at near-zero-|P|-difference pixels
    # (epsilon_tv default 0); the forward value is unchanged for any epsilon_tv.
    epsilon = kwargs.get('epsilon_tv', 0.)
    tv = _safe_sqrt(xp, xp.abs(im_l1 - im)**2 + xp.abs(im_l2 - im)**2 + epsilon)
    return xp.sum(xp.where(mask2d, tv, 0.)) / norm


def reggrad_ptv(imarr, mask, **kwargs):
    """Gradient of the polarimetric total-variation regularizer.

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    # embed image if masked
    from ehtim.imaging.imager_utils import embed_imarr
    do_slice = np.any(np.invert(mask))
    if do_slice:
        imarr = embed_imarr(imarr, mask, randomfloor=True)

    # pol_solve output mask
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT)

    # parameters and normalization
    epsilon = kwargs.get('epsilon_tv', 0.)
    flux = kwargs['flux']
    nx, ny, psize = kwargs['xdim'], kwargs['ydim'], kwargs['psize']
    beam_size = kwargs.get('beam_size', 1) or psize
    norm = flux * psize / beam_size if kwargs.get('norm_reg', True) else 1

    # compute necessary images
    iimage = make_i_image(imarr)
    pimage = make_p_image(imarr)
    mimage = make_m_image(imarr)
    psiimage = make_psi_image(imarr)

    # shifted 2D images
    im = pimage.reshape(ny, nx)
    mask2d = mask.reshape(ny, nx)
    impad = np.pad(im, 1, mode='edge')
    maskpad = np.pad(mask2d, 1, mode='edge')
    # The four shifted masks select valid neighbors in each direction.
    m_l1 = np.roll(maskpad, -1, axis=0)[1:ny+1, 1:nx+1]
    m_l2 = np.roll(maskpad, -1, axis=1)[1:ny+1, 1:nx+1]
    m_r1 = np.roll(maskpad, 1, axis=0)[1:ny+1, 1:nx+1]
    m_r2 = np.roll(maskpad, 1, axis=1)[1:ny+1, 1:nx+1]
    im_l1 = np.where(m_l1, np.roll(impad, -1, axis=0)[1:ny+1, 1:nx+1], im)
    im_l2 = np.where(m_l2, np.roll(impad, -1, axis=1)[1:ny+1, 1:nx+1], im)
    im_r1 = np.where(m_r1, np.roll(impad, 1, axis=0)[1:ny+1, 1:nx+1], im)
    im_r2 = np.where(m_r2, np.roll(impad, 1, axis=1)[1:ny+1, 1:nx+1], im)

    # A back-neighbor uses the forward denominator at its own pixel.
    d1 = np.sqrt(np.abs(im_l1 - im)**2 + np.abs(im_l2 - im)**2 + epsilon)
    d2 = np.roll(d1, 1, axis=0)
    d3 = np.roll(d1, 1, axis=1)
    # Guarded denominators (mirror reggrad_tv_spec): at a flat-|P| pixel d == 0 when epsilon_tv == 0,
    # and the numerators below are 0 there too (cos terms cancel, sin -> 0), so each m/d term is 0
    # rather than 0/0 = NaN. Unchanged wherever d > 0, so non-flat results are identical.
    d1 = np.where(d1 > 0, d1, 1.0)
    d2 = np.where(d2 > 0, d2, 1.0)
    d3 = np.where(d3 > 0, d3, 1.0)
    # Numerators below use cos/sin of the single-angle difference between
    # neighbors, from d|P_l1 - P|^2/d|P| = 2|P| - 2|P_l1|*cos(angle(P_l1) - angle(P)).
    gradout = np.zeros(imarr.shape)
    # dR/d|P| numerators; slots 0, 1 and 3 all chain through it, so build it once
    if pol_solve[0] != 0 or pol_solve[1] != 0 or pol_solve[3] != 0:
        m1 = 2*np.abs(im) - np.abs(im_l1)*np.cos(np.angle(im_l1) - np.angle(im)) - np.abs(im_l2)*np.cos(np.angle(im_l2) - np.angle(im))
        m2 = np.abs(im) - np.abs(im_r1)*np.cos(np.angle(im) - np.angle(im_r1))
        m3 = np.abs(im) - np.abs(im_r2)*np.cos(np.angle(im) - np.angle(im_r2))
        grad_absp = (m1/d1 + m2/d2 + m3/d3).flatten()
    # dR/dI, chaining through |P| = I*m
    if pol_solve[0] != 0:
        gradout[0] = mimage * grad_absp
    # dR/drho; dR/dm = I * dR/d|P| and dm/drho = cos(psi)
    if pol_solve[1] != 0:
        gradout[1] = iimage * grad_absp * np.cos(psiimage)
    # dR/dphi numerators
    # `gradchi` is dR/dchi; chain through chi = phi/2 gives the *0.5.
    if pol_solve[2] != 0:
        c1 = -2*np.abs(im*im_l1)*np.sin(np.angle(im_l1) - np.angle(im)) - 2*np.abs(im*im_l2)*np.sin(np.angle(im_l2) - np.angle(im))
        c2 = 2*np.abs(im*im_r1)*np.sin(np.angle(im) - np.angle(im_r1))
        c3 = 2*np.abs(im*im_r2)*np.sin(np.angle(im) - np.angle(im_r2))
        gradchi = (c1/d1 + c2/d2 + c3/d3).flatten()
        gradout[2] = 0.5 * gradchi
    # dR/dpsi; reuse dR/dm and chain through dm/dpsi = -m*tan(psi)
    if pol_solve[3] != 0:
        gradout[3] = iimage * grad_absp * (-mimage * np.tan(psiimage))
    g = gradout / norm
    return g[:, mask] if do_slice else g


def reg_ptv2(imarr, mask, **kwargs):
    """Linear polarimetric total-squared-variation regularizer.

    The quadratic counterpart of reg_ptv: sums |P_l - P|^2 over neighboring pixels
    of the complex linear polarization image P = I*m*exp(i*phi). Smooth everywhere
    (no kink at zero |P| difference), which makes it the well-behaved choice for
    gradient-based samplers where ptv is not.
    """
    # embed image if masked
    from ehtim.imaging.imager_utils import embed_imarr
    xp = array_namespace(imarr)
    if np.any(np.invert(mask)):
        imarr = embed_imarr(imarr, mask, randomfloor=True)

    # parameters and normalization
    flux = kwargs['flux']
    nx, ny, psize = kwargs['xdim'], kwargs['ydim'], kwargs['psize']
    beam_size = kwargs.get('beam_size', 1) or psize
    norm = psize**4 * flux**2 / beam_size**4 if kwargs.get('norm_reg', True) else 1

    # compute TSV on the complex P image
    pimage = make_p_image(imarr)
    im = pimage.reshape(ny, nx)
    mask2d = mask.reshape(ny, nx)
    impad = xp.pad(im, 1, mode='edge')
    maskpad = np.pad(mask2d, 1, mode='edge')
    m_l1 = np.roll(maskpad, -1, axis=0)[1:ny+1, 1:nx+1]
    m_l2 = np.roll(maskpad, -1, axis=1)[1:ny+1, 1:nx+1]
    im_l1 = xp.where(m_l1, xp.roll(impad, -1, axis=0)[1:ny+1, 1:nx+1], im)
    im_l2 = xp.where(m_l2, xp.roll(impad, -1, axis=1)[1:ny+1, 1:nx+1], im)
    tv2 = xp.abs(im_l1 - im)**2 + xp.abs(im_l2 - im)**2
    return xp.sum(xp.where(mask2d, tv2, 0.)) / norm


def reggrad_ptv2(imarr, mask, **kwargs):
    """Gradient of the polarimetric total-squared-variation regularizer.

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    # embed image if masked
    from ehtim.imaging.imager_utils import embed_imarr
    do_slice = np.any(np.invert(mask))
    if do_slice:
        imarr = embed_imarr(imarr, mask, randomfloor=True)

    # pol_solve output mask
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT)

    # parameters and normalization
    flux = kwargs['flux']
    nx, ny, psize = kwargs['xdim'], kwargs['ydim'], kwargs['psize']
    beam_size = kwargs.get('beam_size', 1) or psize
    norm = psize**4 * flux**2 / beam_size**4 if kwargs.get('norm_reg', True) else 1

    # necessary images
    iimage = make_i_image(imarr)
    mimage = make_m_image(imarr)
    psiimage = make_psi_image(imarr)
    pimage = make_p_image(imarr)
    im = pimage.reshape(ny, nx)

    # shifted 2D images
    mask2d = mask.reshape(ny, nx)
    impad = np.pad(im, 1, mode='edge')
    maskpad = np.pad(mask2d, 1, mode='edge')
    m_l1 = np.roll(maskpad, -1, axis=0)[1:ny+1, 1:nx+1]
    m_l2 = np.roll(maskpad, -1, axis=1)[1:ny+1, 1:nx+1]
    m_r1 = np.roll(maskpad, 1, axis=0)[1:ny+1, 1:nx+1]
    m_r2 = np.roll(maskpad, 1, axis=1)[1:ny+1, 1:nx+1]
    im_l1 = np.where(m_l1, np.roll(impad, -1, axis=0)[1:ny+1, 1:nx+1], im)
    im_l2 = np.where(m_l2, np.roll(impad, -1, axis=1)[1:ny+1, 1:nx+1], im)
    im_r1 = np.where(m_r1, np.roll(impad, 1, axis=0)[1:ny+1, 1:nx+1], im)
    im_r2 = np.where(m_r2, np.roll(impad, 1, axis=1)[1:ny+1, 1:nx+1], im)

    # complex TSV gradient (Wirtinger dR/dPbar): pixel j appears in its own two
    # forward differences and as the forward neighbor of its back-pixels
    g1 = 2*im - im_l1 - im_l2
    g2 = im - im_r1
    g3 = im - im_r2

    G = g1 + g2 + g3

    # dR/d|P| = 2 Re[G e^{-i angle(P)}] and dR/dphi = 2 Im[G conj(P)]
    # (angle(P) = phi = 2*chi, so the phi slot needs no extra chain factor)
    dRdA = 2 * np.real(G * np.exp(-1j*np.angle(im))).flatten()
    dRdphi = 2 * np.imag(G * np.conj(im)).flatten()

    gradout = np.zeros(imarr.shape)
    # dR/dI via |P| = I*m
    if pol_solve[0] != 0:
        gradout[0] = mimage * dRdA
    # dR/drho via |P| = I*m and dm/drho = cos(psi)
    if pol_solve[1] != 0:
        gradm = iimage * dRdA
        gradout[1] = gradm * np.cos(psiimage)
    # dR/dphi
    if pol_solve[2] != 0:
        gradout[2] = dRdphi
    # dR/dpsi via dm/dpsi = -m*tan(psi)
    if pol_solve[3] != 0:
        gradm = iimage * dRdA
        gradout[3] = gradm * (-mimage * np.tan(psiimage))

    g = gradout / norm
    return g[:, mask] if do_slice else g


def reg_vflux(imarr, mask, **kwargs):
    """Total circular flux regularizer"""
    xp = array_namespace(imarr)
    vflux = kwargs['vflux']
    norm = np.abs(vflux)**2 if kwargs.get('norm_reg', True) else 1
    vimage = make_v_image(imarr)
    return (xp.sum(vimage) - vflux)**2 / norm


def reggrad_vflux(imarr, mask, **kwargs):
    """Gradient of the total circular flux regularizer.

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT_V)

    # normalization
    vflux = kwargs['vflux']
    norm = np.abs(vflux)**2 if kwargs.get('norm_reg', True) else 1

    # necessary images
    iimage = make_i_image(imarr)
    vimage = make_v_image(imarr)
    vfimage = make_vf_image(imarr)
    psiimage = make_psi_image(imarr)

    # gradients
    gradout = np.zeros(imarr.shape)
    base = 2 * (np.sum(vimage) - vflux) * np.ones(len(vimage)) #dR/dV
    # dR/dI
    if pol_solve[0] != 0:
        gradout[0] = vfimage * base
    # dR/drho
    if pol_solve[1] != 0:
        gradv = iimage * base
        gradout[1] = gradv * np.sin(psiimage)
    # dR/dpsi
    if pol_solve[3] != 0:
        gradv = iimage * base
        gradout[3] = gradv * make_m_image(imarr)
    return gradout / norm


def reg_l1v(imarr, mask, **kwargs):
    """Stokes V L1-norm regularizer"""
    xp = array_namespace(imarr)
    vflux = kwargs['vflux']
    norm = np.abs(vflux) if kwargs.get('norm_reg', True) else 1
    vimage = make_v_image(imarr)
    return xp.sum(xp.abs(vimage)) / norm


def reggrad_l1v(imarr, mask, **kwargs):
    """Gradient of the Stokes V l1-norm regularizer.

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT_V)

    # normalization
    vflux = kwargs['vflux']
    norm = np.abs(vflux) if kwargs.get('norm_reg', True) else 1

    # necessary images
    iimage = make_i_image(imarr)
    vimage = make_v_image(imarr)
    vfimage = make_vf_image(imarr)
    psiimage = make_psi_image(imarr)

    # gradient
    gradout = np.zeros(imarr.shape)
    base = np.sign(vimage) # dR/dV
    # dR/dI
    if pol_solve[0] != 0:
        gradout[0] = vfimage * base
    # dR/drho
    if pol_solve[1] != 0:
        gradv = iimage * base
        gradout[1] = gradv * np.sin(psiimage)
    # dR/dpsi
    if pol_solve[3] != 0:
        gradv = iimage * base
        gradout[3] = gradv * make_m_image(imarr)
    return gradout / norm


def reg_l2v(imarr, mask, **kwargs):
    """Stokes V L2-norm regularizer"""
    xp = array_namespace(imarr)
    vflux = kwargs['vflux']
    norm = np.abs(vflux**2) if kwargs.get('norm_reg', True) else 1
    vimage = make_v_image(imarr)
    return xp.sum(vimage**2) / norm


def reggrad_l2v(imarr, mask, **kwargs):
    """Gradient of the Stokes V l2-norm regularizer.

    pol_solve here flags the required physical gradients (I, rho, phi, psi),
    not the solver variables.
    """
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT_V)

    # normalization
    vflux = kwargs['vflux']
    norm = np.abs(vflux**2) if kwargs.get('norm_reg', True) else 1

    # necessary images
    iimage = make_i_image(imarr)
    vimage = make_v_image(imarr)
    vfimage = make_vf_image(imarr)
    psiimage = make_psi_image(imarr)

    # gradient
    gradout = np.zeros(imarr.shape)
    base = 2 * vimage #dR/dV
    # dR/dI
    if pol_solve[0] != 0:
        gradout[0] = vfimage * base
    # dR/drho
    if pol_solve[1] != 0:
        gradv = iimage * base
        gradout[1] = gradv * np.sin(psiimage)
    # dR/dpsi
    if pol_solve[3] != 0:
        gradv = iimage * base
        gradout[3] = gradv * make_m_image(imarr)
    return gradout / norm


def reg_vtv(imarr, mask, **kwargs):
    """Stokes V total-variation regularizer."""
    from ehtim.imaging.imager_utils import reg_tv
    tv_kwargs = dict(kwargs, flux=np.abs(kwargs['vflux']),
                     beam_size=kwargs.get('beam_size', 1) or kwargs['psize'])
    return reg_tv(make_v_image(imarr), mask, **tv_kwargs)


def reggrad_vtv(imarr, mask, **kwargs):
    """Gradient of the Stokes V total-variation regularizer.

    pol_solve flags the required physical gradients (I, rho, phi, psi).
    """
    from ehtim.imaging.imager_utils import reggrad_tv
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT_V)
    tv_kwargs = dict(kwargs, flux=np.abs(kwargs['vflux']),
                     beam_size=kwargs.get('beam_size', 1) or kwargs['psize'])
    base = reggrad_tv(make_v_image(imarr), mask, **tv_kwargs)

    gradout = np.zeros(imarr.shape)
    if pol_solve[0] != 0:
        gradout[0] = make_vf_image(imarr) * base
    if pol_solve[1] != 0:
        gradout[1] = make_i_image(imarr) * base * np.sin(make_psi_image(imarr))
    if pol_solve[3] != 0:
        gradout[3] = make_i_image(imarr) * base * make_m_image(imarr)
    return gradout


def reg_vtv2(imarr, mask, **kwargs):
    """Stokes V total-squared-variation regularizer."""
    from ehtim.imaging.imager_utils import reg_tv2
    tv_kwargs = dict(kwargs, flux=np.abs(kwargs['vflux']),
                     beam_size=kwargs.get('beam_size', 1) or kwargs['psize'])
    return reg_tv2(make_v_image(imarr), mask, **tv_kwargs)


def reggrad_vtv2(imarr, mask, **kwargs):
    """Gradient of the Stokes V squared-total-variation regularizer.

    pol_solve flags the required physical gradients (I, rho, phi, psi).
    """
    from ehtim.imaging.imager_utils import reggrad_tv2
    pol_solve = kwargs.get('pol_solve', POL_SOLVE_DEFAULT_V)
    tv_kwargs = dict(kwargs, flux=np.abs(kwargs['vflux']),
                     beam_size=kwargs.get('beam_size', 1) or kwargs['psize'])
    base = reggrad_tv2(make_v_image(imarr), mask, **tv_kwargs)

    gradout = np.zeros(imarr.shape)
    if pol_solve[0] != 0:
        gradout[0] = make_vf_image(imarr) * base
    if pol_solve[1] != 0:
        gradout[1] = make_i_image(imarr) * base * np.sin(make_psi_image(imarr))
    if pol_solve[3] != 0:
        gradout[3] = make_i_image(imarr) * base * make_m_image(imarr)
    return gradout


##################################################################################################
# Chi^2 Data functions
##################################################################################################
def _unpack_pol_rows(Obsdata, fields, conj, snrcut, systematic_noise):
    """Unpack a polarimetric data term, applying snrcut and systematic noise as for Stokes I.

    Rows whose data or sigma is missing fail the SNR cut, so they are dropped too.

    Parameters
    ----------
    Obsdata : Obsdata
        The observation.
    fields : tuple of str
        The data, amplitude and sigma fields, such as ('pvis', 'pamp', 'psigma').
    conj : bool
        If True, also include the conjugate baselines.
    snrcut : float
        Rows whose amplitude over sigma (before the systematic noise) is below this are dropped.
    systematic_noise : float or dict
        Fraction of the amplitude each site adds to sigma in quadrature. A float applies to
        every site, so a baseline gets sqrt(2) times it. A dict sets it per site (0 for sites
        not listed), and a negative value drops that site's rows.

    Returns
    -------
    uv : np.ndarray
        (u, v) of the rows kept, shape (N, 2).
    data : np.ndarray
        Data of the rows kept.
    sigma : np.ndarray
        Sigma of the rows kept, with the systematic noise added.

    Raises
    ------
    ValueError
        If no rows are left.
    """
    data_arr = Obsdata.unpack(['t1', 't2', 'u', 'v', *fields], conj=conj)
    # The Stokes I helper reads the data, amplitude and sigma under these names
    data_arr = rename_fields(data_arr, dict(zip(fields, ('vis', 'amp', 'sigma'))))
    (uv, data, _, sigma) = apply_systematic_noise_snrcut(data_arr, systematic_noise, snrcut, 'I')
    if len(data) == 0:
        raise ValueError(f"{fields[0]}: no data points left after dropping missing data, rows below "
                         f"snrcut and sites with negative systematic_noise; lower snrcut or remove "
                         f"{fields[0]!r} from the data terms")
    return (uv, data, sigma)

def chisqdata_pvis(Obsdata, Prior, mask, **kwargs):
    """Return the visibilities, sigmas, and fourier matrix for an observation, prior, mask.

    Applies snrcut and systematic_noise as the Stokes I vis term does, which also drops rows
    with missing data. The other standard-chisqdata kwargs are accepted and ignored.
    """

    snrcut = kwargs.get('snrcut', 0.)
    systematic_noise = kwargs.get('systematic_noise', 0.)
    (uv, vis, sigma) = _unpack_pol_rows(Obsdata, ('pvis', 'pamp', 'psigma'), True,
                                        snrcut, systematic_noise)
    A = ftmatrix(Prior.psize, Prior.xdim, Prior.ydim, uv, pulse=Prior.pulse, mask=mask)

    return (vis, sigma, A)

def chisqdata_pvis_nfft(Obsdata, Prior, **kwargs):
    """Return the visibilities, sigmas, and nfft plan for an observation.

    Applies snrcut and systematic_noise like the direct version.
    """

    # unpack keyword args
    fft_pad_factor = kwargs.get('fft_pad_factor',FFT_PAD_DEFAULT)
    p_rad = kwargs.get('p_rad', GRIDDER_P_RAD_DEFAULT)
    nfft_eps = kwargs.get('nfft_eps', NFFT_EPS_DEFAULT)
    nfft_nthreads = kwargs.get('nfft_nthreads', NFFT_NTHREADS_DEFAULT)
    snrcut = kwargs.get('snrcut', 0.)
    systematic_noise = kwargs.get('systematic_noise', 0.)

    # unpack data
    (uv, vis, sigma) = _unpack_pol_rows(Obsdata, ('pvis', 'pamp', 'psigma'), True,
                                        snrcut, systematic_noise)

    # get NFFT info
    npad = int(fft_pad_factor * np.max((Prior.xdim, Prior.ydim)))
    A1 = NFFTInfo(Prior.xdim, Prior.ydim, Prior.psize, Prior.pulse, npad, p_rad, uv,
                  eps=nfft_eps, nthreads=nfft_nthreads)
    A = [A1]

    return (vis, sigma, A)


def chisqdata_m(Obsdata, Prior, mask, **kwargs):
    """Return the pol ratios, sigmas, and fourier matrix for an observation, prior, mask.

    Applies snrcut as the Stokes I terms do, which also drops rows with missing data. m is a
    ratio, like a closure quantity, so it gets no systematic noise. The other
    standard-chisqdata kwargs are accepted and ignored.
    """

    snrcut = kwargs.get('snrcut', 0.)
    (uv, m, sigmam) = _unpack_pol_rows(Obsdata, ('m', 'mamp', 'msigma'), True, snrcut, 0.)
    A = ftmatrix(Prior.psize, Prior.xdim, Prior.ydim, uv, pulse=Prior.pulse, mask=mask)

    return (m, sigmam, A)

def chisqdata_m_nfft(Obsdata, Prior, **kwargs):
    """Return the pol ratios, sigmas, and nfft plan for an observation.

    Applies snrcut like the direct version, with no systematic noise.
    """

    # unpack keyword args
    fft_pad_factor = kwargs.get('fft_pad_factor',FFT_PAD_DEFAULT)
    p_rad = kwargs.get('p_rad', GRIDDER_P_RAD_DEFAULT)
    nfft_eps = kwargs.get('nfft_eps', NFFT_EPS_DEFAULT)
    nfft_nthreads = kwargs.get('nfft_nthreads', NFFT_NTHREADS_DEFAULT)
    snrcut = kwargs.get('snrcut', 0.)

    # unpack data
    (uv, m, sigmam) = _unpack_pol_rows(Obsdata, ('m', 'mamp', 'msigma'), True, snrcut, 0.)

    # get NFFT info
    npad = int(fft_pad_factor * np.max((Prior.xdim, Prior.ydim)))
    A1 = NFFTInfo(Prior.xdim, Prior.ydim, Prior.psize, Prior.pulse, npad, p_rad, uv,
                  eps=nfft_eps, nthreads=nfft_nthreads)
    A = [A1]

    return (m, sigmam, A)


def chisqdata_vvis(Obsdata, Prior, mask, **kwargs):
    """Return the visibilities, sigmas, and fourier matrix for an observation, prior, mask.

    Applies snrcut and systematic_noise as the Stokes I vis term does, which also drops rows
    with missing data. The other standard-chisqdata kwargs are accepted and ignored.
    """

    snrcut = kwargs.get('snrcut', 0.)
    systematic_noise = kwargs.get('systematic_noise', 0.)
    (uv, vis, sigma) = _unpack_pol_rows(Obsdata, ('vvis', 'vamp', 'vsigma'), False,
                                        snrcut, systematic_noise)
    A = ftmatrix(Prior.psize, Prior.xdim, Prior.ydim, uv, pulse=Prior.pulse, mask=mask)

    return (vis, sigma, A)

def chisqdata_vvis_nfft(Obsdata, Prior, **kwargs):
    """Return the visibilities, sigmas, and nfft plan for an observation.

    Applies snrcut and systematic_noise like the direct version.
    """

    # unpack keyword args
    fft_pad_factor = kwargs.get('fft_pad_factor',FFT_PAD_DEFAULT)
    p_rad = kwargs.get('p_rad', GRIDDER_P_RAD_DEFAULT)
    nfft_eps = kwargs.get('nfft_eps', NFFT_EPS_DEFAULT)
    nfft_nthreads = kwargs.get('nfft_nthreads', NFFT_NTHREADS_DEFAULT)
    snrcut = kwargs.get('snrcut', 0.)
    systematic_noise = kwargs.get('systematic_noise', 0.)

    # unpack data
    (uv, vis, sigma) = _unpack_pol_rows(Obsdata, ('vvis', 'vamp', 'vsigma'), False,
                                        snrcut, systematic_noise)

    # get NFFT info
    npad = int(fft_pad_factor * np.max((Prior.xdim, Prior.ydim)))
    A1 = NFFTInfo(Prior.xdim, Prior.ydim, Prior.psize, Prior.pulse, npad, p_rad, uv,
                  eps=nfft_eps, nthreads=nfft_nthreads)
    A = [A1]

    return (vis, sigma, A)

##################################################################################################
# Plotting
##################################################################################################

def plot_m(polarr, Prior, nit, chi2_dict, **kwargs):

    cmap = kwargs.get('cmap','afmhot')
    interpolation = kwargs.get('interpolation', 'gaussian')
    pcut = kwargs.get('pcut', 0.05)
    nvec = kwargs.get('nvec', 15)
    scale = kwargs.get('scale',None)
    dynamic_range = kwargs.get('dynamic_range',1.e5)
    gamma = kwargs.get('dynamic_range',.5)

    plt.ion()
    plt.pause(1.e-6)
    plt.clf()

    # unpack
    im = make_i_image(polarr)
    mim = make_m_image(polarr)
    chiim = make_chi_image(polarr)
    imarr = im.reshape(Prior.ydim,Prior.xdim)

    if scale=='log':
        if (imarr < 0.0).any():
            print('clipping values less than 0')
            imarr[imarr<0.0] = 0.0
        imarr = np.log(imarr + np.max(imarr)/dynamic_range)

    if scale=='gamma':
        if (imarr < 0.0).any():
            print('clipping values less than 0')
            imarr[imarr<0.0] = 0.0
        imarr = (imarr + np.max(imarr)/dynamic_range)**(gamma)

    # Mask for low flux points
    thin = int(round(Prior.xdim/nvec))
    mask = imarr > pcut * np.max(im)
    mask2 = mask[::thin, ::thin]

    # Get vectors and ratio from current image
    x = np.array([[i for i in range(Prior.xdim)] for j in range(Prior.ydim)])[::thin, ::thin][mask2]
    y = np.array([[j for i in range(Prior.xdim)] for j in range(Prior.ydim)])[::thin, ::thin][mask2]
    q = im * mim * np.cos(2*chiim)
    u = im * mim * np.sin(2*chiim)
    a = -np.sin(np.angle(q+1j*u)/2).reshape(Prior.ydim, Prior.xdim)[::thin, ::thin][mask2]
    b = np.cos(np.angle(q+1j*u)/2).reshape(Prior.ydim, Prior.xdim)[::thin, ::thin][mask2]
    m = (np.abs(q + 1j*u)/im).reshape(Prior.ydim, Prior.xdim)
    m[~mask] = 0

    # Stokes I plot
    plt.subplot(121)
    plt.imshow(imarr, cmap=plt.get_cmap('afmhot'), interpolation='gaussian')
    plt.quiver(x, y, a, b,
               headaxislength=20, headwidth=1, headlength=.01, minlength=0, minshaft=1,
               width=.01*Prior.xdim, units='x', pivot='mid', color='k', angles='uv', scale=1.0/thin)
    plt.quiver(x, y, a, b,
               headaxislength=20, headwidth=1, headlength=.01, minlength=0, minshaft=1,
               width=.005*Prior.xdim, units='x', pivot='mid', color='w', angles='uv', scale=1.1/thin)

    xticks = ticks(Prior.xdim, Prior.psize/RADPERAS/1e-6)
    yticks = ticks(Prior.ydim, Prior.psize/RADPERAS/1e-6)
    plt.xticks(xticks[0], xticks[1])
    plt.yticks(yticks[0], yticks[1])
    plt.xlabel(r'Relative RA ($\mu$as)')
    plt.ylabel(r'Relative Dec ($\mu$as)')
    plt.title('Stokes I')

    # Ratio plot
    plt.subplot(122)
    plt.imshow(m, cmap=plt.get_cmap('winter'), interpolation='gaussian', vmin=0, vmax=1)
    plt.quiver(x, y, a, b,
               headaxislength=20, headwidth=1, headlength=.01, minlength=0, minshaft=1,
               width=.01*Prior.xdim, units='x', pivot='mid', color='k', angles='uv', scale=1.0/thin)
    plt.quiver(x, y, a, b,
               headaxislength=20, headwidth=1, headlength=.01, minlength=0, minshaft=1,
               width=.005*Prior.xdim, units='x', pivot='mid', color='w', angles='uv', scale=1.1/thin)

    plt.xticks(xticks[0], xticks[1])
    plt.yticks(yticks[0], yticks[1])
    plt.xlabel(r'Relative RA ($\mu$as)')
    plt.ylabel(r'Relative Dec ($\mu$as)')
    plt.title(f'm (above {int(pcut*100)} % max flux)')

    # Create title
    plotstr = f"step: {nit}  "
    for key in chi2_dict.keys():
        plotstr += rf"$\chi^2_{{{key}}}$: {chi2_dict[key]:0.2f}  "
    plt.suptitle(plotstr, fontsize=18)
