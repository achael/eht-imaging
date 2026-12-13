from __future__ import division
from __future__ import print_function

import numpy as np
import pytest

import ehtim as eh
from ehtim.io import load
#path = eh.__path__[0]
path = './tests'

def test_load_obs_uvfits():
    """Test if load_obs_uvfits() can successfully read a uvfits file
    """
    assert load.load_obs_uvfits(path + "/../data/sample.uvfits")
    # TODO: verify the result


@pytest.mark.parametrize("pol, name", [("R", "RR"), ("L", "LL")])
def test_load_obs_uvfits_force_singlepol(pol, name):
    """'RR' and 'LL' should select the same data as 'R' and 'L'
    """
    fname = path + "/../data/sample.uvfits"
    short = load.load_obs_uvfits(fname, force_singlepol=pol)
    full = load.load_obs_uvfits(fname, force_singlepol=name)
    np.testing.assert_array_equal(short.data["vis"], full.data["vis"])
    np.testing.assert_array_equal(short.data["sigma"], full.data["sigma"])
