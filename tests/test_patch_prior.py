"""Tests for ehtim.imaging.patch_prior."""

import os

import numpy as np

import ehtim as eh
from ehtim.imaging.patch_prior import NATURAL_PRIOR_FILE, patchPrior


def test_natural_prior_ships_with_package():
    """The default patch model sits next to the module, so it is in the installed package."""
    assert os.path.isfile(NATURAL_PRIOR_FILE)
    assert os.path.dirname(NATURAL_PRIOR_FILE) == os.path.dirname(os.path.abspath(eh.imaging.patch_prior.__file__))


def test_patch_prior_runs_from_any_directory(tmp_path, monkeypatch):
    """patchPrior finds its default model outside the source tree and keeps a smooth image intact."""
    monkeypatch.chdir(tmp_path)
    im = eh.image.Image(np.zeros((16, 16)), 6 * eh.RADPERUAS, 17.76, -29.0, rf=230e9)
    im = im.add_gauss(1.0, (30 * eh.RADPERUAS, 30 * eh.RADPERUAS, 0, 0, 0))

    out, count = patchPrior(im, 1e4)

    assert out.imvec.shape == im.imvec.shape
    assert count == 64  # every pixel is covered by patchSize**2 patches
    assert abs(out.total_flux() - im.total_flux()) < 0.01
    assert out.compare_images(im, metric=["nxcorr"])[0][0] > 0.999
