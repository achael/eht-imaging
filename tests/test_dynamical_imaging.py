"""Tests for dynamical_imaging, mostly rectangular-image (xdim != ydim) regressions.

Locks in the (ydim, xdim) reshape contract on the public image-operation
and averaging entry points so future shape-sensitive changes regress
loudly instead of silently corrupting movie frames.
"""
import numpy as np
import pytest

import ehtim as eh
import ehtim.imaging.dynamical_imaging as di

RECT_XDIM = 32
RECT_YDIM = 48


class TestImageOperations:
    """Image-shape sanity checks for KLS, core position, centering, alignment."""

    def test_kls_identical_images_is_zero(self, make_rect_image):
        """Symmetric KL divergence between an image and itself is exactly zero."""
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        assert di.get_KLS(im, im) == pytest.approx(0.0, abs=1e-12)

    def test_core_position_is_centered(self, make_rect_image):
        """A centered Gaussian source on a rect grid peaks at the pixel-grid centre."""
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        ypix, xpix = di.get_core_position(im)
        assert abs(ypix - im.ydim // 2) <= 1
        assert abs(xpix - im.xdim // 2) <= 1

    def test_center_core_preserves_shape_and_flux(self, make_rect_image):
        """Rotating a centered source about its core preserves vector length and flux."""
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        rotated = di.center_core(im)
        assert rotated.imvec.shape == im.imvec.shape
        assert rotated.total_flux() == pytest.approx(im.total_flux(), rel=1e-10)

    def test_align_left_preserves_shape_and_flux(self, make_rect_image):
        """Off-center Gaussian: align is a flux-preserving roll whose post-shift peak matches the documented formula."""
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        # Shift the centered Gaussian xdim/4 columns to the left so align has a
        # non-trivial roll to perform (the centered case is near a no-op and
        # cannot distinguish a y-vs-x roll bug from the correct fix).
        arr = im.imvec.reshape(im.ydim, im.xdim)
        shifted = np.roll(arr, -im.xdim // 4, axis=1)
        offcenter = im.copy()
        offcenter.imvec = shifted.flatten()

        aligned = di.align_left(offcenter)

        # Pure roll: shape + total flux preserved.
        assert aligned.imvec.shape == offcenter.imvec.shape
        assert aligned.total_flux() == pytest.approx(offcenter.total_flux(), rel=1e-10)
        # Predict the post-align peak column from the documented algorithm:
        # the leftmost above-threshold column j_first rolls to (xdim-1)//2.
        projected = shifted.sum(axis=0)
        j_first = int(np.argmax(projected > projected.max() * 0.1))
        roll = (im.xdim - 1) // 2 - j_first
        old_peak = int(np.argmax(projected))
        expected_peak = (old_peak + roll) % im.xdim
        new_arr = aligned.imvec.reshape(aligned.ydim, aligned.xdim)
        assert int(np.argmax(new_arr.sum(axis=0))) == expected_peak

    def test_align_left_rolls_to_x_axis_center_on_rect(self, make_rect_image):
        """A single bright column at x=0 lands at the x-axis centre after align.

        Catches the bug where the roll amount uses the y-centre instead of
        the x-centre, which is silent on square images but visibly wrong on
        rectangular ones.
        """
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        arr = np.zeros((im.ydim, im.xdim))
        arr[:, 0] = 1.0
        arr /= arr.sum()
        bright = im.copy()
        bright.imvec = arr.flatten()

        aligned = di.align_left(bright, min_frac=0.1)

        new_arr = aligned.imvec.reshape(aligned.ydim, aligned.xdim)
        col_with_bright = int(np.argmax(new_arr.sum(axis=0)))
        assert col_with_bright == (aligned.xdim - 1) // 2


class TestAveraging:
    """Frame-list averaging and Gaussian blurring on rectangular frames."""

    def test_average_of_identical_images_recovers_input(self, make_rect_image):
        """Averaging N copies of the same frame returns that frame bit-for-bit."""
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        avg = di.average_im_list([im, im, im])
        np.testing.assert_allclose(avg.imvec, im.imvec, rtol=1e-12)

    def test_blur_im_list_preserves_shape_and_total_flux(self, make_rect_image):
        """Gaussian (space + time) blur keeps the per-frame shape and approximate flux."""
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        blurred = di.blur_im_list([im, im, im], fwhm_x=2 * im.psize, fwhm_t=1.0)
        assert len(blurred) == 3
        for frame in blurred:
            assert frame.imvec.shape == im.imvec.shape
            assert frame.total_flux() == pytest.approx(
                im.total_flux(), rel=1e-2,
            )


class TestStaticRegularizer:
    """static_regularizer + static_regularizer_gradient on rectangular frames.

    Exercises the explicit xdim/ydim kwargs that prevent silent square-image
    dimension inference from corrupting regularizer values on rect grids.
    """

    @staticmethod
    def _single_frame_inputs(im):
        """Pack an Image into the (1, ydim, xdim) frame stack the helpers expect."""
        frame = im.imvec.reshape(im.ydim, im.xdim)
        mask = np.ones(im.xdim * im.ydim, dtype=bool)
        return (
            np.array([frame]),
            np.array([frame]),
            np.array([mask]),
            im.total_flux(),
            im.psize,
        )

    def test_tv_value_is_finite_on_rect_frame(self, make_rect_image):
        """Total-variation regularizer on a rect frame returns a finite scalar."""
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        frames, priors, masks, flux, psize = self._single_frame_inputs(im)
        value = di.static_regularizer(
            frames, priors, masks, flux, psize,
            stype="tv", xdim=im.xdim, ydim=im.ydim,
        )
        assert np.isfinite(value)

    def test_tv_gradient_shape_matches_image_on_rect_frame(self, make_rect_image):
        """TV-regularizer gradient on a rect frame returns the full-pixel vector."""
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        frames, priors, masks, flux, psize = self._single_frame_inputs(im)
        grad = di.static_regularizer_gradient(
            frames, priors, masks, flux, psize,
            stype="tv", xdim=im.xdim, ydim=im.ydim,
        )
        assert grad.shape == im.imvec.shape
        assert np.all(np.isfinite(grad))

    def test_rect_call_without_xdim_ydim_falls_back_to_square_and_raises(
        self, make_rect_image,
    ):
        """Omitting xdim/ydim defaults to the sqrt(npix) square inference.

        Codifies the API contract: rect callers must opt in by passing both
        ``xdim`` and ``ydim``. On a rectangular frame the silent square
        fallback raises ``ValueError`` inside the leaf regularizer (because
        the inferred square shape does not match the actual pixel count).
        """
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        frames, priors, masks, flux, psize = self._single_frame_inputs(im)
        with pytest.raises(ValueError):
            di.static_regularizer(frames, priors, masks, flux, psize, stype="tv")
        with pytest.raises(ValueError):
            di.static_regularizer_gradient(frames, priors, masks, flux, psize,
                                           stype="tv")


class TestTtypeCheck:
    """The ttype check at the top of dynamical_imaging."""

    def test_fast_ttype_raises(self, obs_direct, gauss_im):
        """ttype='fast' raises instead of imaging without the data terms."""
        with pytest.raises(ValueError, match="removed in ehtim 2.0"):
            di.dynamical_imaging([obs_direct], [gauss_im], gauss_im, ttype="fast", maxit=1)


class TestContPlotter:
    """Cont contour-plotter axis ordering and extent on rectangular frames."""

    @staticmethod
    def _spy_contour(monkeypatch):
        """Return (captured_dict, side-effect-free fake) for plt.contour / plt.show."""
        import matplotlib.pyplot as plt
        captured = {}

        def fake_contour(Z, *args, **kwargs):
            captured["Z_shape"] = Z.shape
            captured["extent"] = kwargs.get("extent")
            return None

        monkeypatch.setattr(plt, "contour", fake_contour)
        monkeypatch.setattr(plt, "show", lambda: None)
        return captured

    def test_reshapes_rect_image_to_ydim_xdim_grid(self, make_rect_image,
                                                   monkeypatch):
        """Cont's internal 2D grid follows the (ydim, xdim) row-major convention."""
        captured = self._spy_contour(monkeypatch)
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        di.Cont(im)
        assert captured["Z_shape"] == (im.ydim, im.xdim)

    def test_extent_uses_separate_x_and_y_field_of_view(self, make_rect_image,
                                                        monkeypatch):
        """Contour extent is (-povx/2, povx/2, -povy/2, povy/2) with separate axes."""
        captured = self._spy_contour(monkeypatch)
        im = make_rect_image(RECT_XDIM, RECT_YDIM)
        di.Cont(im)
        pov_x_mas = im.xdim * im.psize / (eh.RADPERUAS * 1.e3)
        pov_y_mas = im.ydim * im.psize / (eh.RADPERUAS * 1.e3)
        expected = (-pov_x_mas / 2., pov_x_mas / 2.,
                    -pov_y_mas / 2., pov_y_mas / 2.)
        assert captured["extent"] == pytest.approx(expected, rel=1e-12)


class _StopAtMinimize(Exception):
    """Raised by the stub minimize, to stop the imager once it has built its objective."""


@pytest.fixture
def captured_objective(monkeypatch):
    """Replace scipy's minimize with a stub that records what it is given, then stops."""
    captured = {}

    def fake_minimize(fun, x0, jac=None, **kwargs):
        captured.update(fun=fun, jac=jac, x0=x0)
        raise _StopAtMinimize

    monkeypatch.setattr(di.opt, "minimize", fake_minimize)
    return captured


class TestDynamicalImagers:
    """The objective the dynamical imagers hand to scipy."""

    def test_minimal_runs_with_default_data_terms(self, obs_direct, gauss_prior,
                                                  captured_objective):
        """dynamical_imaging_minimal builds a finite objective with its default data terms."""
        with pytest.raises(_StopAtMinimize):
            di.dynamical_imaging_minimal([obs_direct, obs_direct],
                                         [gauss_prior, gauss_prior], gauss_prior,
                                         ttype="direct")
        assert np.isfinite(captured_objective["fun"](captured_objective["x0"]))

    def test_multifreq_runs_with_default_data_terms(self, obs_direct, gauss_prior,
                                                    captured_objective):
        """multifreq_dynamical_imaging builds a finite objective with its default data terms."""
        with pytest.raises(_StopAtMinimize):
            di.multifreq_dynamical_imaging([[obs_direct, obs_direct]] * 2,
                                           [[gauss_prior, gauss_prior]] * 2,
                                           gauss_prior, ttype="direct")
        assert np.isfinite(captured_objective["fun"](captured_objective["x0"]))

    def test_multifreq_regularizer_gradient_matches_finite_difference(
            self, obs_direct, gauss_prior, captured_objective):
        """With the data term off, the regularizers' gradient matches finite differences."""
        r_dt = {"alpha": 1.0, "metric": "SymKL", "sigma_dt": 0.0, "p": 2.0}
        with pytest.raises(_StopAtMinimize):
            di.multifreq_dynamical_imaging(
                [[obs_direct, obs_direct]] * 2, [[gauss_prior, gauss_prior]] * 2,
                gauss_prior, alpha_d1=0.0, alpha_s1=1.0, alpha_s2=1.0,
                entropy1="tv2", entropy2="l1", alpha_dF=1.0, R_dt=r_dt,
                ttype="direct")
        fun, jac = captured_objective["fun"], captured_objective["jac"]
        rng = np.random.default_rng(0)
        x = captured_objective["x0"] + 0.05 * rng.standard_normal(captured_objective["x0"].size)
        step = 1e-6
        for i in rng.choice(x.size, 10, replace=False):
            dx = np.zeros_like(x)
            dx[i] = step
            fd = (fun(x + dx) - fun(x - dx)) / (2 * step)
            assert jac(x)[i] == pytest.approx(fd, rel=1e-4, abs=1e-9)
