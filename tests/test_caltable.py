"""Tests for ehtim.caltable.Caltable."""

import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import ehtim as eh
import ehtim.const_def as ehc
import ehtim.observing.obs_simulate as simobs
from ehtim.const_def import DTARR, DTCAL
from ehtim.observing import pol_conventions
from ehtim.warnings import MixedPolConventionWarning

# ---------------------------------------------------------------------------
# Constants used across the module
# ---------------------------------------------------------------------------

# Bit-clean numerical-equality tolerances for applycal scaling and gain
# round-trips. 1e-12 is the float-roundoff floor for products and inversions
# of double-precision complex numbers across this module.
# Gain used by the applycal D-term warning tests. Any well-conditioned value
# works; the tests assert on the warning and on output equality, not on it.
APPLYCAL_WARN_GAIN = 1.3 + 0.4j

# D-term persistence tests. DTERM_TIMES is deliberately not the gain time grid:
# the two tables are sampled independently. TIME_ATOL is in hours and covers
# the MJD round-trip, where a double holds ~1e-9 hr of resolution near MJD 5e4.
SEED_DTERM_ROUNDTRIP = 20260810
# (times, d_p1, d_p2) for a D-term table whose last row is an outlier, so its
# median and mean differ. Medians: d_p1 = 0.02+0.01j, d_p2 = 0.01j.
DTERM_OUTLIER_ROWS = ([0.0, 1.0, 2.0],
                      [0.01, 0.02 + 0.01j, 0.5 + 0.5j],
                      [0.0, 0.01j, 0.3j])
DTERM_TIMES = (0.5, 3.25)
SINGLE_ROW_TIME_HR = 2.0
TIME_ATOL = 1e-6

BIT_CLEAN_RTOL = 1e-12
BIT_CLEAN_ATOL = 1e-12

# Interpolated-path tolerance (scipy.interp1d adds a small kernel error).
INTERP_RTOL = 1e-10

# Save/load round-trip precision floors. Gains save as 17-digit floats so
# they read back near float-roundoff. Times go through MJD + time/24 then a
# subtraction, so the floor is ~1e-10.
GAIN_RTOL = BIT_CLEAN_RTOL
TIME_RTOL = 1e-9

# Synthetic gain values for characterization.
CONST_REAL_GAIN = 2.0 + 0j        # used in applycal, invert_gains, enforce
CONST_LOW_GAIN = 0.5 + 0j         # below DEFAULT_MIN_GAIN; triggers rescaling
CONST_INTERP_GAIN = 1.7 + 0.3j    # complex gain for interp-mode tests
CONST_CUBIC_GAIN = 1.5 + 0j       # used in the cubic-interp test
CONST_PHASE = 0.37                # pure-phase rotation for amp-preservation

# Feed-type tests: different p1 and p2 gains, so a swap shows up.
GAIN_P1 = 2.0 + 0.5j
GAIN_P2 = 3.0 - 0.25j

# applycal feed-basis tests: random per-site, per-feed gains, so any swap of
# stations, feeds or a conjugate shows up. JONES_RTOL covers the 2x2 matmuls.
SEED_FEED_BASIS_GAINS = 17
JONES_RTOL = 1e-10
JONES_ATOL = 1e-12

# apply_dterms tests: random per-site D-terms of a few percent.
SEED_DTERMS = 23
DTERM_SCALE = 0.05
MIXED_XY_SITES = ('LMT', 'SMA')

# enforce_positive threshold (matches the Caltable default).
DEFAULT_MIN_GAIN = 0.9

# RNG seeds for reproducible injected-gain caltables.
SEED_INVERT_ROUNDTRIP = 7
SEED_SAVE_LOAD_ROUNDTRIP = 3
SEED_SAVE_TXT_MATCH = 5
SEED_SQRT_ROUNDTRIP = 11
SEED_SCAN_AVG_PHASES = 0

# pad_scans synthetic-block geometry.
PAD_SCAN_NSAMPLES = 3
PAD_SCAN_DT_SEC = 10.0          # spacing between samples within one scan
PAD_SCAN_GAP_SEC = 300.0        # gap between consecutive scans (> maxdiff)
PAD_SCAN_MAXDIFF_SEC = 60       # default applied in pad_scans tests
# Per-scan median gains used in the median-padding test.
PAD_SCAN_MEDIAN_GAINS = (0.5 + 0j, 0.7 + 0j)
# Constant gain seeded into each per-scan block for the endval-padding test.
PAD_SCAN_ENDVAL_GAIN = 1.3 + 0j

# scan_avg synthetic data.
SCAN_INCOH_MAGNITUDES = (0.6, 1.2)
SCAN_COH_GAINS = (0.5 + 0.5j, -0.8 + 0.2j)

# merge test gains.
MERGE_GAIN_A = 1.7 + 0j
MERGE_GAIN_B = 0.5 + 0j


def _stack_gains(ct):
    """Return (rscale_stack, lscale_stack) concatenated across sites.

    Many tests assert a single property uniformly over all sites; flattening
    the per-site arrays into one buffer turns the assertion into one vectorised
    call instead of a per-site loop.
    """
    rs = np.concatenate([arr['rscale'] for arr in ct.data.values()])
    ls = np.concatenate([arr['lscale'] for arr in ct.data.values()])
    return rs, ls


def _unity_caltable(obs):
    """A Caltable with rscale = lscale = 1 for every site, spanning the obs times.

    Kept local so the existing applycal test stays self-contained; new tests
    use the session-scoped ``unity_caltable`` fixture from conftest.
    """
    times = np.array([obs.data['time'].min() - 1.0, obs.data['time'].max() + 1.0])
    caldict = {}
    for site in obs.tarr['site']:
        caldict[site] = np.array(
            [(t, 1.0 + 0j, 1.0 + 0j) for t in times], dtype=DTCAL
        ).view(np.recarray)
    return eh.caltable.Caltable(
        obs.ra, obs.dec, obs.rf, obs.bw, caldict, obs.tarr,
        source=obs.source, mjd=obs.mjd, timetype=obs.timetype,
    )


def _assert_same_calibration(a, b):
    """Two calibrated observations agree exactly, slot by slot."""
    for slot in ('p1p1', 'p2p2', 'p1p2', 'p2p1'):
        for kind in ('vis', 'sigma'):
            np.testing.assert_array_equal(a.data[slot + kind], b.data[slot + kind])


def test_applycal_unity_preserves_data(obs_direct):
    """Unity-gain calibration returns every visibility unchanged.

    Exercises applycal's per-baseline assembly (collect then single hstack):
    the calibrated observation must keep all rows and, with gains of 1, leave
    the visibility amplitudes untouched.
    """
    obs = obs_direct
    calobs = _unity_caltable(obs).applycal(obs, interp='nearest')

    assert len(calobs.data) == len(obs.data)

    obs_c = obs.switch_polrep('circ')
    cal_c = calobs.switch_polrep('circ')
    for field in ('rrvis', 'llvis'):
        np.testing.assert_allclose(
            np.sort(np.abs(cal_c.data[field])),
            np.sort(np.abs(obs_c.data[field])),
            rtol=INTERP_RTOL, atol=BIT_CLEAN_ATOL,
        )


# ---------------------------------------------------------------------------
# Section 1: Construction
# ---------------------------------------------------------------------------


class TestCaltableConstruction:
    """Building a table from a datadict, and the make_caltable helper."""

    def test_init_sets_scalar_attrs(self, unity_caltable, obs_direct):
        """The observation's scalar metadata is copied onto the table."""
        ct = unity_caltable
        assert ct.source == obs_direct.source
        assert ct.ra == obs_direct.ra
        assert ct.dec == obs_direct.dec
        assert ct.rf == obs_direct.rf
        assert ct.bw == obs_direct.bw
        assert ct.mjd == obs_direct.mjd
        assert ct.timetype == obs_direct.timetype

    def test_init_builds_tkey_from_tarr(self, unity_caltable):
        """tkey maps each site name to its row index in tarr."""
        ct = unity_caltable
        idx = np.fromiter((ct.tkey[s] for s in ct.tarr['site']),
                          dtype=int, count=len(ct.tarr))
        np.testing.assert_array_equal(idx, np.arange(len(ct.tarr)))

    def test_init_rejects_bad_timetype(self, obs_direct):
        """Only 'GMST' and 'UTC' are accepted as time conventions."""
        with pytest.raises(Exception, match="GMST"):
            eh.caltable.Caltable(
                obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
                {}, obs_direct.tarr, timetype='TAI',
            )

    def test_init_data_keys_match_sites(self, unity_caltable, obs_direct):
        """Every site in the array gets an entry in the gain table."""
        assert set(unity_caltable.data.keys()) == set(obs_direct.tarr['site'])

    def test_make_caltable_square_ntele_eq_ntimes(self, obs_direct):
        """make_caltable lays the flat gain list out as gains[site*ntimes + time].

        Square case, ntele == ntimes, where a transposed index would still agree;
        the rectangular test below is the one that can tell them apart.
        """
        sites = list(obs_direct.tarr['site'])[:3]
        times = [obs_direct.data['time'].min(),
                 (obs_direct.data['time'].min() + obs_direct.data['time'].max()) / 2,
                 obs_direct.data['time'].max()]
        gains = [complex(idx) for idx in range(9)]   # flat list, s*ntimes + t
        ct = eh.caltable.make_caltable(obs_direct, gains, sites, times)
        assert isinstance(ct, eh.caltable.Caltable)
        # site sites[1], time times[2] -> gains[1*3 + 2] = 5
        assert ct.data[sites[1]][2]['rscale'] == 5 + 0j
        assert ct.data[sites[1]][2]['lscale'] == 5 + 0j

    def test_make_caltable_returns_false_on_empty(self, obs_direct):
        """With no sites or times there is nothing to build, so it returns False."""
        assert eh.caltable.make_caltable(obs_direct, [], [], []) is False

    def test_make_caltable_rect_ntele_ne_ntimes(self, obs_direct):
        """Two sites and three times, where a transposed index would disagree."""
        sites = list(obs_direct.tarr['site'])[:2]
        times = [obs_direct.data['time'].min(),
                 (obs_direct.data['time'].min() + obs_direct.data['time'].max()) / 2,
                 obs_direct.data['time'].max()]
        gains = np.arange(6, dtype=complex)
        ct = eh.caltable.make_caltable(obs_direct, gains, sites, times)
        expected = gains.reshape(2, 3)
        got_r = np.stack([ct.data[site]['rscale'] for site in sites])
        got_l = np.stack([ct.data[site]['lscale'] for site in sites])
        np.testing.assert_array_equal(got_r, expected)
        np.testing.assert_array_equal(got_l, expected)


# ---------------------------------------------------------------------------
# Section 2: Copy
# ---------------------------------------------------------------------------


class TestCaltableCopy:
    """copy() is a deep copy: the result shares no array with the original."""

    def test_copy_returns_caltable_instance(self, unity_caltable):
        """copy() hands back a Caltable, not a bare dict."""
        assert isinstance(unity_caltable.copy(), eh.caltable.Caltable)

    def test_copy_preserves_scalar_attrs(self, unity_caltable):
        """The copy carries the same scalar metadata."""
        ct = unity_caltable.copy()
        for attr in ('source', 'ra', 'dec', 'rf', 'bw', 'mjd', 'timetype'):
            assert getattr(ct, attr) == getattr(unity_caltable, attr)

    def test_copy_data_is_independent(self, constant_gain_caltable_factory):
        """Mutating the copy's gains leaves the original alone."""
        original = constant_gain_caltable_factory(2.0 + 0j)
        cp = original.copy()
        first_site = next(iter(cp.data))
        cp.data[first_site]['rscale'] *= 10
        assert original.data[first_site]['rscale'][0] == 2 + 0j

    def test_copy_tarr_is_independent(self, unity_caltable):
        """The telescope array is deep-copied too, not shared."""
        cp = unity_caltable.copy()
        cp.tarr['sefdr'][0] = -1234.0
        assert unity_caltable.tarr['sefdr'][0] != -1234.0


# ---------------------------------------------------------------------------
# Section 3: Invert gains
# ---------------------------------------------------------------------------


class TestInvertGains:
    """invert_gains() replaces every gain by its reciprocal, in place."""

    def test_invert_unity_is_unity(self, unity_caltable):
        """Inverting unit gains leaves them at unity."""
        ct = unity_caltable.copy()
        ct.invert_gains()
        r_stack, l_stack = _stack_gains(ct)
        np.testing.assert_allclose(r_stack, 1 + 0j)
        np.testing.assert_allclose(l_stack, 1 + 0j)

    def test_invert_constant_g_yields_reciprocal(self, constant_gain_caltable_factory):
        """A constant gain g becomes 1/g."""
        ct = constant_gain_caltable_factory(CONST_REAL_GAIN)
        ct.invert_gains()
        r_stack, l_stack = _stack_gains(ct)
        np.testing.assert_allclose(r_stack, 1 / CONST_REAL_GAIN)
        np.testing.assert_allclose(l_stack, 1 / CONST_REAL_GAIN)

    def test_invert_twice_is_identity(self, injected_gain_caltable_factory):
        """Inverting twice returns the original gains, to roundoff."""
        ct = injected_gain_caltable_factory(seed=SEED_INVERT_ROUNDTRIP)
        ref_r, _ = _stack_gains(ct)
        ct.invert_gains()
        ct.invert_gains()
        r_stack, _ = _stack_gains(ct)
        np.testing.assert_allclose(r_stack, ref_r, rtol=BIT_CLEAN_RTOL)

    def test_invert_returns_self(self, unity_caltable):
        """It works in place and returns the same object, so calls can be chained."""
        ct = unity_caltable.copy()
        assert ct.invert_gains() is ct


# ---------------------------------------------------------------------------
# Section 4: applycal
# ---------------------------------------------------------------------------


def _caltable_with_times(obs, times, rscale=1.0 + 0j, lscale=1.0 + 0j):
    """Helper: build a Caltable with arbitrary per-time gains for every site.

    All sites share the same gain template; per-site arrays are copies so
    mutating one site's gains doesn't leak across sites.
    """
    times = np.asarray(times, dtype=float)
    n = len(times)
    template = np.empty(n, dtype=DTCAL)
    template['time'] = times
    template['rscale'] = np.broadcast_to(np.asarray(rscale, dtype=complex), (n,))
    template['lscale'] = np.broadcast_to(np.asarray(lscale, dtype=complex), (n,))
    caldict = {site: template.copy().view(np.recarray)
               for site in obs.tarr['site']}
    return eh.caltable.Caltable(
        obs.ra, obs.dec, obs.rf, obs.bw, caldict, obs.tarr,
        source=obs.source, mjd=obs.mjd, timetype=obs.timetype,
    )


class TestApplycalConstantGain:
    """applycal scales each visibility by g_i * conj(g_j) for its two stations."""

    def test_real_gain_scales_amp_by_g_squared(self, obs_direct,
                                               constant_gain_caltable_factory):
        """A real gain shared by every station scales each visibility by |g|^2.

        Each baseline picks up g_i * conj(g_j).
        """
        g = CONST_REAL_GAIN
        out = constant_gain_caltable_factory(g).applycal(obs_direct, interp='nearest')
        for f in ('vis', 'qvis', 'uvis', 'vvis'):
            np.testing.assert_allclose(
                out.data[f], obs_direct.data[f] * np.abs(g) ** 2,
                rtol=BIT_CLEAN_RTOL, atol=BIT_CLEAN_ATOL,
            )

    def test_pure_phase_gain_preserves_amplitude(self, obs_direct):
        """A phase shared by every station leaves the amplitudes untouched.

        |g_i * conj(g_j)| = 1 for any phase common to all stations.
        """
        g = np.exp(1j * CONST_PHASE)
        ct = _caltable_with_times(
            obs_direct,
            [obs_direct.data['time'].min() - 1.0,
             obs_direct.data['time'].max() + 1.0],
            rscale=g, lscale=g,
        )
        out = ct.applycal(obs_direct, interp='nearest')
        np.testing.assert_allclose(
            np.abs(out.data['vis']), np.abs(obs_direct.data['vis']),
            rtol=BIT_CLEAN_RTOL, atol=BIT_CLEAN_ATOL,
        )


class TestApplycalSiteSubset:
    """Stations missing from the table are treated as already calibrated."""

    def test_missing_site_baselines_unscaled(self, obs_direct,
                                             constant_gain_caltable_factory):
        """A site with no gain entry falls back to gain 1.

        Its baselines then scale by the surviving station's g rather than g^2.
        """
        g = CONST_REAL_GAIN
        ct = constant_gain_caltable_factory(g)
        dropped = obs_direct.tarr['site'][0]
        ct.data.pop(dropped)

        out = ct.applycal(obs_direct, interp='nearest')
        # Both present: g**2.  One dropped: g (the survivor) * conj(1).
        both_present = (out.data['t1'] != dropped) & (out.data['t2'] != dropped)
        one_dropped = ~both_present
        if both_present.any():
            np.testing.assert_allclose(
                out.data['vis'][both_present],
                obs_direct.data['vis'][both_present] * np.abs(g) ** 2,
                rtol=BIT_CLEAN_RTOL,
            )
        if one_dropped.any():
            np.testing.assert_allclose(
                out.data['vis'][one_dropped],
                obs_direct.data['vis'][one_dropped] * g,
                rtol=BIT_CLEAN_RTOL,
            )


class TestApplycalPolrep:
    """applycal works in circular internally and hands back the caller's polrep."""

    def test_stokes_input_returns_stokes(self, obs_direct, unity_caltable):
        """A Stokes observation comes back as Stokes."""
        out = unity_caltable.applycal(obs_direct, interp='nearest')
        assert out.polrep == 'stokes'

    def test_circ_input_returns_circ(self, obs_direct, unity_caltable):
        """A circular observation comes back as circular."""
        obs_circ = obs_direct.switch_polrep('circ')
        out = unity_caltable.applycal(obs_circ, interp='nearest')
        assert out.polrep == 'circ'


class TestApplycalRejectsMismatchedTarr:
    """The table and the observation have to describe the same array."""

    def test_different_tarr_raises(self, obs_direct, unity_caltable):
        """One perturbed station coordinate makes applycal refuse rather than mis-apply."""
        obs_mut = obs_direct.copy()
        obs_mut.tarr['x'][0] += 1.0
        with pytest.raises(Exception, match="telescope array"):
            unity_caltable.applycal(obs_mut, interp='nearest')


class TestApplycalInterpModes:
    """The interp kwarg chooses how gains are sampled between cal-table times."""

    @pytest.mark.parametrize("interp", ["nearest", "linear"])
    def test_constant_gain_recovered_at_every_time(self, obs_direct, interp):
        """A flat table returns |g|^2 at every observation time, in either interp mode."""
        g = CONST_INTERP_GAIN
        ct = _caltable_with_times(
            obs_direct,
            [obs_direct.data['time'].min() - 1.0,
             obs_direct.data['time'].max() + 1.0],
            rscale=g, lscale=g,
        )
        out = ct.applycal(obs_direct, interp=interp)
        np.testing.assert_allclose(
            out.data['vis'], obs_direct.data['vis'] * np.abs(g) ** 2,
            rtol=INTERP_RTOL, atol=BIT_CLEAN_ATOL,
        )

    def test_cubic_requires_four_points(self, obs_direct):
        """Cubic interpolation needs four anchors; given them, a constant gain still comes back exactly."""
        g = CONST_CUBIC_GAIN
        t0 = obs_direct.data['time'].min() - 1.0
        t1 = obs_direct.data['time'].max() + 1.0
        times = np.linspace(t0, t1, 4)
        ct = _caltable_with_times(obs_direct, times, rscale=g, lscale=g)
        out = ct.applycal(obs_direct, interp='cubic')
        np.testing.assert_allclose(
            out.data['vis'], obs_direct.data['vis'] * np.abs(g) ** 2,
            rtol=INTERP_RTOL, atol=BIT_CLEAN_ATOL,
        )


class TestApplycalExtrapolation:
    """What happens outside the table's time span.

    applycal only documents extrapolate=True; the None case falls through to
    scipy's interp1d default, which is a NaN fill. These pin that inherited
    behaviour rather than treating it as a bug.
    """

    def test_extrapolate_none_yields_nan_only_outside_span(self, obs_direct):
        """Rows past the end of the table come back NaN, and only those rows."""
        t0 = obs_direct.data['time'].min()
        t_mid = 0.5 * (obs_direct.data['time'].min()
                       + obs_direct.data['time'].max())
        ct = _caltable_with_times(obs_direct, [t0 - 1.0, t_mid])
        out = ct.applycal(obs_direct, interp='linear', extrapolate=None)
        outside = obs_direct.data['time'] > t_mid
        inside = ~outside
        # Outside-span rows are NaN; in-span rows remain finite.
        assert np.all(np.isnan(out.data['vis'][outside]))
        assert np.all(np.isfinite(out.data['vis'][inside]))

    def test_extrapolate_true_fills_outside_span(self, obs_direct):
        """With extrapolate=True scipy fills the ends and every row stays finite."""
        t0 = obs_direct.data['time'].min()
        t_mid = 0.5 * (obs_direct.data['time'].min()
                       + obs_direct.data['time'].max())
        ct = _caltable_with_times(obs_direct, [t0 - 1.0, t_mid])
        out = ct.applycal(obs_direct, interp='linear', extrapolate=True)
        assert np.all(np.isfinite(out.data['vis']))


# ---------------------------------------------------------------------------
# Section 5: Save / load round-trip
# ---------------------------------------------------------------------------


class TestSaveLoadRoundtrip:
    """Gains survive a trip out to the per-site text files and back."""

    def test_save_caltable_load_caltable_roundtrip(self, obs_direct,
                                                   injected_gain_caltable_factory,
                                                   tmp_path):
        """Saving then loading recovers the gains and their times."""
        ct = injected_gain_caltable_factory(seed=SEED_SAVE_LOAD_ROUNDTRIP)
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))
        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        assert isinstance(loaded, eh.caltable.Caltable)
        for site in ct.data:
            np.testing.assert_allclose(loaded.data[site]['rscale'],
                                       ct.data[site]['rscale'], rtol=GAIN_RTOL)
            np.testing.assert_allclose(loaded.data[site]['lscale'],
                                       ct.data[site]['lscale'], rtol=GAIN_RTOL)
            np.testing.assert_allclose(loaded.data[site]['time'],
                                       ct.data[site]['time'], rtol=TIME_RTOL)

    def test_sqrt_gains_roundtrip_preserves_squared_gain(self, obs_direct,
                                                        injected_gain_caltable_factory,
                                                        tmp_path):
        """With sqrt_gains the on-disk quantity is the squared gain.

        Comparing squares is the exact round-trip and also sidesteps the sqrt
        branch cut, which flips sign outside (-pi/2, pi/2).
        """
        ct = injected_gain_caltable_factory(seed=SEED_SQRT_ROUNDTRIP)
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path),
                                  sqrt_gains=True)
        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path),
                                           sqrt_gains=True)
        for site in ct.data:
            np.testing.assert_allclose(loaded.data[site]['rscale'] ** 2,
                                       ct.data[site]['rscale'] ** 2,
                                       rtol=GAIN_RTOL, atol=BIT_CLEAN_ATOL)
            np.testing.assert_allclose(loaded.data[site]['lscale'] ** 2,
                                       ct.data[site]['lscale'] ** 2,
                                       rtol=GAIN_RTOL, atol=BIT_CLEAN_ATOL)
            np.testing.assert_allclose(loaded.data[site]['time'],
                                       ct.data[site]['time'], rtol=TIME_RTOL)

    def test_save_txt_method_matches_module_function(self, obs_direct,
                                                     injected_gain_caltable_factory,
                                                     tmp_path):
        """Caltable.save_txt is a thin wrapper, so it writes byte-identical files."""
        ct = injected_gain_caltable_factory(seed=SEED_SAVE_TXT_MATCH)
        out_a = tmp_path / "a"
        out_b = tmp_path / "b"
        out_a.mkdir()
        out_b.mkdir()
        ct.save_txt(obs_direct, datadir=str(out_a))
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(out_b))
        for site in ct.data:
            fa = out_a / f"{obs_direct.source}_{site}.txt"
            fb = out_b / f"{obs_direct.source}_{site}.txt"
            assert fa.read_bytes() == fb.read_bytes()


# ---------------------------------------------------------------------------
# Section 6: enforce_positive
# ---------------------------------------------------------------------------


class TestEnforcePositive:
    """enforce_positive rescales a whole gain curve so no station sits below min_gain."""

    def test_no_op_when_all_gains_above_min(self, unity_caltable):
        """Gains already above the floor are left alone."""
        out = unity_caltable.enforce_positive(method='median', min_gain=0.5,
                                              verbose=False)
        out_r, out_l = _stack_gains(out)
        in_r, in_l = _stack_gains(unity_caltable)
        np.testing.assert_allclose(out_r, in_r)
        np.testing.assert_allclose(out_l, in_l)

    def test_rescales_low_gains_above_threshold(self, constant_gain_caltable_factory):
        """A curve sitting below the floor is divided by its median, landing at |gain| = 1."""
        ct = constant_gain_caltable_factory(CONST_LOW_GAIN)
        out = ct.enforce_positive(method='median', min_gain=DEFAULT_MIN_GAIN,
                                  verbose=False)
        out_r, out_l = _stack_gains(out)
        np.testing.assert_allclose(np.abs(out_r), 1.0)
        np.testing.assert_allclose(np.abs(out_l), 1.0)

    def test_unknown_method_returns_unchanged_copy(self, constant_gain_caltable_factory):
        """An unrecognised method returns an unchanged copy instead of raising."""
        ct = constant_gain_caltable_factory(CONST_LOW_GAIN)
        out = ct.enforce_positive(method='nope', min_gain=DEFAULT_MIN_GAIN,
                                  verbose=False)
        first = next(iter(out.data))
        np.testing.assert_allclose(out.data[first]['rscale'],
                                   ct.data[first]['rscale'])

    def test_sites_subset_only_affects_listed(self, constant_gain_caltable_factory):
        """Passing sites= confines the rescaling to those stations."""
        ct = constant_gain_caltable_factory(CONST_LOW_GAIN)
        first, second = list(ct.data.keys())[:2]
        out = ct.enforce_positive(method='median', min_gain=DEFAULT_MIN_GAIN,
                                  sites=[first], verbose=False)
        np.testing.assert_allclose(np.abs(out.data[first]['rscale']), 1.0)
        np.testing.assert_allclose(np.abs(out.data[second]['rscale']),
                                   np.abs(CONST_LOW_GAIN))

    def test_returns_independent_copy(self, constant_gain_caltable_factory):
        """The result is a copy; mutating it does not reach the original."""
        ct = constant_gain_caltable_factory(CONST_LOW_GAIN)
        out = ct.enforce_positive(method='median', min_gain=DEFAULT_MIN_GAIN,
                                  verbose=False)
        first = next(iter(ct.data))
        out.data[first]['rscale'] *= 7
        assert ct.data[first]['rscale'][0] == CONST_LOW_GAIN


# ---------------------------------------------------------------------------
# Section 7: relaxed_interp1d utility
# ---------------------------------------------------------------------------


class TestRelaxedInterp1d:
    """relaxed_interp1d wraps scipy's interp1d so degenerate inputs still work."""

    def test_single_point_falls_back_to_constant(self):
        """A one-point table is expanded to a flat two-point segment.

        The value is recovered at the anchor and on either side of it. Note the
        segment is only half a unit wide in x, which is why a one-row table is
        constant over a limited window rather than for all time.
        """
        f = eh.caltable.relaxed_interp1d(np.array([3.0]), np.array([2.5]),
                                         kind='linear')
        # The helper expands a 1-point input to a 2-point [x-0.5, x+0.5]
        # constant fan so the value is recovered at the anchor and nearby.
        assert f(3.0) == pytest.approx(2.5)
        assert f(2.7) == pytest.approx(2.5)
        assert f(3.3) == pytest.approx(2.5)

    def test_scalar_x_y_are_promoted_to_arrays(self):
        """Bare scalars are caught by the len() TypeError path and promoted to arrays."""
        f = eh.caltable.relaxed_interp1d(0.0, 1.5, kind='linear')
        assert f(0.0) == pytest.approx(1.5)

    def test_multi_point_matches_scipy_interp1d(self):
        """With more than one point it delegates straight to scipy, bit for bit."""
        import scipy.interpolate as spi
        x = np.linspace(0.0, 1.0, 5)
        y = x ** 2
        f_ehtim = eh.caltable.relaxed_interp1d(x, y, kind='linear')
        f_scipy = spi.interp1d(x, y, kind='linear')
        probes = np.linspace(0.1, 0.9, 7)
        np.testing.assert_array_equal(f_ehtim(probes), f_scipy(probes))


# ---------------------------------------------------------------------------
# Section 8: pad_scans
# ---------------------------------------------------------------------------


def _multi_scan_caltable(obs, n_scans, samples_per_scan=PAD_SCAN_NSAMPLES,
                         dt_in_scan_sec=PAD_SCAN_DT_SEC,
                         gap_sec=PAD_SCAN_GAP_SEC,
                         rscale=1.0 + 0j, lscale=1.0 + 0j, dterms=None):
    """Build a Caltable whose times form `n_scans` blocks separated by `gap_sec`.

    Each block has `samples_per_scan` points spaced by `dt_in_scan_sec`. The
    block structure is purely time-gap-driven and does not need to align with
    obs.scans (pad_scans only looks at gaps in the caltable times).
    """
    block_dt_hr = dt_in_scan_sec / 3600.0
    gap_hr = gap_sec / 3600.0
    t0 = obs.data['time'].min()
    block_offsets = t0 + np.arange(n_scans) * (samples_per_scan * block_dt_hr + gap_hr)
    inner = np.arange(samples_per_scan) * block_dt_hr
    times = (block_offsets[:, None] + inner[None, :]).reshape(-1)
    n = len(times)
    template = np.empty(n, dtype=DTCAL)
    template['time'] = times
    template['rscale'] = np.broadcast_to(np.asarray(rscale, dtype=complex), (n,))
    template['lscale'] = np.broadcast_to(np.asarray(lscale, dtype=complex), (n,))
    caldict = {site: template.copy().view(np.recarray) for site in obs.tarr['site']}
    return eh.caltable.Caltable(
        obs.ra, obs.dec, obs.rf, obs.bw, caldict, obs.tarr,
        source=obs.source, mjd=obs.mjd, timetype=obs.timetype, dtermdict=dterms,
    )


def _scan_aligned_caltable(obs, gains_per_scan, samples_per_scan=PAD_SCAN_NSAMPLES,
                           dterms=None):
    """Build a Caltable whose times fall inside the first len(gains_per_scan)
    scans of `obs` (so scan_avg's per-scan bucketing finds the samples).

    `gains_per_scan` may be scalars (one constant per scan, broadcast across
    its samples) or already shape (n_scans, samples_per_scan).
    """
    obs2 = obs.copy()
    obs2.add_scans()
    assert len(obs2.scans) >= len(gains_per_scan), (
        f"obs has {len(obs2.scans)} scans but {len(gains_per_scan)} are needed"
    )
    scans = obs2.scans[:len(gains_per_scan)]
    inner = np.linspace(0.0, 1.0, samples_per_scan + 2)[1:-1]  # interior
    times = np.concatenate([
        scan_start + (scan_stop - scan_start) * inner
        for scan_start, scan_stop in scans
    ])
    gains_per_scan = np.asarray(gains_per_scan, dtype=complex)
    if gains_per_scan.ndim == 1:
        gains = np.repeat(gains_per_scan, samples_per_scan)
    else:
        gains = gains_per_scan.reshape(-1)
    n = len(times)
    template = np.empty(n, dtype=DTCAL)
    template['time'] = times
    template['rscale'] = gains
    template['lscale'] = gains
    caldict = {site: template.copy().view(np.recarray) for site in obs.tarr['site']}
    return eh.caltable.Caltable(
        obs.ra, obs.dec, obs.rf, obs.bw, caldict, obs.tarr,
        source=obs.source, mjd=obs.mjd, timetype=obs.timetype, dtermdict=dterms,
    )


class TestPadScans:
    """pad_scans adds a row on each side of every scan.

    Gains are solved per chunk but applied by interpolation, so without the
    padding the interpolant ramps across the gaps between scans.
    """

    def test_endval_padding_inserts_endpoint_gains(self, obs_direct):
        """endval padding repeats each scan's first and last sample into the pad rows."""
        n_scans = len(PAD_SCAN_MEDIAN_GAINS)
        ct = _multi_scan_caltable(obs_direct, n_scans=n_scans,
                                  rscale=PAD_SCAN_ENDVAL_GAIN,
                                  lscale=PAD_SCAN_ENDVAL_GAIN)
        out = ct.pad_scans(maxdiff=PAD_SCAN_MAXDIFF_SEC, padtype='endval')
        block_len = PAD_SCAN_NSAMPLES + 2
        for site in out.data:
            assert len(out.data[site]) == n_scans * block_len
        out_r, out_l = _stack_gains(out)
        np.testing.assert_allclose(out_r, PAD_SCAN_ENDVAL_GAIN)
        np.testing.assert_allclose(out_l, PAD_SCAN_ENDVAL_GAIN)

    def test_median_padding_uses_per_scan_median(self, obs_direct):
        """median padding uses each scan's own median, not one median for the track."""
        gains = np.repeat(np.array(PAD_SCAN_MEDIAN_GAINS), PAD_SCAN_NSAMPLES)
        ct = _multi_scan_caltable(obs_direct, n_scans=len(PAD_SCAN_MEDIAN_GAINS),
                                  rscale=gains, lscale=gains)
        out = ct.pad_scans(maxdiff=PAD_SCAN_MAXDIFF_SEC, padtype='median')
        block_len = PAD_SCAN_NSAMPLES + 2
        # Each padded scan repeats its scan-median across all block_len rows.
        expected = np.repeat(np.array(PAD_SCAN_MEDIAN_GAINS), block_len)
        for site in out.data:
            np.testing.assert_allclose(out.data[site]['rscale'], expected)
            np.testing.assert_allclose(out.data[site]['lscale'], expected)


# ---------------------------------------------------------------------------
# Section 9: scan_avg
# ---------------------------------------------------------------------------


class TestScanAvg:
    """scan_avg collapses each scan to a single averaged gain.

    It emits one row per scan in obs.scans whatever the table covers, so scans
    with no cal data come back NaN. The tests check the covered scans recover
    their input and every later row is NaN.
    """

    def test_incoherent_avg_recovers_per_scan_magnitudes(self, obs_direct):
        """Averaging |g| across random phases recovers each scan's magnitude."""
        magnitudes = np.array(SCAN_INCOH_MAGNITUDES)
        n_scans = len(magnitudes)
        rng = np.random.default_rng(SEED_SCAN_AVG_PHASES)
        phases = rng.uniform(-np.pi, np.pi,
                             size=(n_scans, PAD_SCAN_NSAMPLES))
        gains = magnitudes[:, None] * np.exp(1j * phases)
        ct = _scan_aligned_caltable(obs_direct, gains)
        out = ct.scan_avg(obs_direct, incoherent=True)
        for site in out.data:
            rscale = out.data[site]['rscale']
            lscale = out.data[site]['lscale']
            np.testing.assert_allclose(np.abs(rscale[:n_scans]), magnitudes,
                                       rtol=INTERP_RTOL)
            np.testing.assert_allclose(np.abs(lscale[:n_scans]), magnitudes,
                                       rtol=INTERP_RTOL)
            assert np.all(np.isnan(rscale[n_scans:]))
            assert np.all(np.isnan(lscale[n_scans:]))

    def test_coherent_avg_keeps_phase(self, obs_direct):
        """Coherent averaging keeps the complex gain, phase included."""
        per_scan = np.array(SCAN_COH_GAINS)
        n_scans = len(per_scan)
        ct = _scan_aligned_caltable(obs_direct, per_scan)
        out = ct.scan_avg(obs_direct, incoherent=False)
        for site in out.data:
            rscale = out.data[site]['rscale']
            lscale = out.data[site]['lscale']
            np.testing.assert_allclose(rscale[:n_scans], per_scan,
                                       rtol=INTERP_RTOL)
            np.testing.assert_allclose(lscale[:n_scans], per_scan,
                                       rtol=INTERP_RTOL)
            assert np.all(np.isnan(rscale[n_scans:]))
            assert np.all(np.isnan(lscale[n_scans:]))


# ---------------------------------------------------------------------------
# Section 10: merge
# ---------------------------------------------------------------------------


class TestMerge:
    """merge multiplies two tables over the union of their time grids."""

    def test_two_constant_caltables_multiply(self, obs_direct,
                                             constant_gain_caltable_factory):
        """Two flat tables a and b merge to the pointwise product a*b."""
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        out = ct_a.merge([ct_b])
        out_r, out_l = _stack_gains(out)
        np.testing.assert_allclose(out_r, MERGE_GAIN_A * MERGE_GAIN_B,
                                   rtol=INTERP_RTOL)
        np.testing.assert_allclose(out_l, MERGE_GAIN_A * MERGE_GAIN_B,
                                   rtol=INTERP_RTOL)

    def test_disjoint_sites_are_unioned(self, obs_direct,
                                        constant_gain_caltable_factory):
        """A site present in only one input still appears in the merged table."""
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        sites = list(ct_a.data.keys())
        x, y = sites[0], sites[1]
        ct_a.data.pop(x)
        ct_b.data.pop(y)
        out = ct_a.merge([ct_b])
        assert x in out.data
        assert y in out.data


# ---------------------------------------------------------------------------
# Section 11: Gain / D-term storage split
# ---------------------------------------------------------------------------

# The row dtype from the era when D-terms shared the gain rows (PR #254),
# reproduced here so the migration paths can be driven from a caller's side.
# Gains and leakage used across the split tests. The gain is complex and not
# unity so an applycal comparison has teeth.
SPLIT_GAIN_R = 1.4 - 0.2j
SPLIT_GAIN_L = 0.8 + 0.5j
SPLIT_DR = 0.03 + 0.01j
SPLIT_DL = -0.02 + 0.04j
# A one-row D-term table is the storage form of a track-constant leakage.
SPLIT_DTERM_TIME = 0.0


def _clean_caldict(sites, times):
    """A datadict of constant complex gains for every listed site."""
    times = np.asarray(times, dtype=float)
    template = np.zeros(len(times), dtype=DTCAL)
    template['time'] = times
    template['rscale'] = SPLIT_GAIN_R
    template['lscale'] = SPLIT_GAIN_L
    return {site: template.copy() for site in sites}


def _span_times(obs):
    return [obs.data['time'].min() - 1.0, obs.data['time'].max() + 1.0]


def _first_sites(obs, n=2):
    """The first n site names of the observation's array."""
    return list(obs.tarr['site'])[:n]


class TestDataAliasesGains:
    """``data`` is the legacy name for the live gain table, not a snapshot."""

    def test_data_is_live_alias_of_gains(self, unity_caltable):
        """ct.data is the gains dict itself, not a copy of it."""
        assert unity_caltable.data is unity_caltable.gains

    def test_data_mutation_persists(self, constant_gain_caltable_factory):
        """Reassigning through ct.data reaches the table.

        This is the modeling_utils gain-assembly pattern: take .data, np.append
        into it per site, and expect the table itself to grow.
        """
        ct = constant_gain_caltable_factory(CONST_REAL_GAIN)
        site = next(iter(ct.data))
        n_before = len(ct.gains[site])
        caldict = ct.data
        caldict[site] = np.append(caldict[site], caldict[site])
        assert len(ct.gains[site]) == 2 * n_before

    def test_data_setter_replaces_gains(self, unity_caltable, obs_direct):
        """Assigning to ct.data swaps in a new gain table."""
        ct = unity_caltable.copy()
        replacement = _clean_caldict(_first_sites(obs_direct, 1),
                                     _span_times(obs_direct))
        ct.data = replacement
        assert ct.gains is replacement

    def test_data_setter_rejects_combined_tables(self, obs_direct, unity_caltable):
        """A combined gain+D-term table assigned to .data raises.

        That short-lived format is no longer read anywhere.
        """
        ct = unity_caltable.copy()
        combined = np.zeros(2, dtype=[('time', 'f8'), ('rscale', 'c16'),
                                      ('lscale', 'c16'), ('dr', 'c16'), ('dl', 'c16')])
        site = _first_sites(obs_direct, 1)[0]
        with pytest.raises(Exception, match="cannot interpret"):
            ct.data = {site: combined}

    def test_dterms_defaults_empty(self, unity_caltable):
        """A table built without leakage has an empty dterms dict."""
        assert unity_caltable.dterms == {}


class TestConstructorSplit:
    """``__init__`` upgrades legacy gains and honours an explicit ``dtermdict=``."""

    def test_constructor_rejects_combined_datadict(self, obs_direct):
        """A combined gain+D-term table raises; that format is no longer read."""
        times = _span_times(obs_direct)
        site = _first_sites(obs_direct, 1)[0]
        combined = np.zeros(len(times), dtype=[('time', 'f8'), ('rscale', 'c16'),
                                               ('lscale', 'c16'), ('dr', 'c16'),
                                               ('dl', 'c16')])
        with pytest.raises(Exception, match="cannot interpret"):
            eh.caltable.Caltable(
                obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
                {site: combined}, obs_direct.tarr,
                source=obs_direct.source, mjd=obs_direct.mjd,
            )

    def test_constructor_dtermdict_kwarg(self, obs_direct, dterm_dict_factory):
        """Gains and D-terms keep their own independent time grids."""
        times = _span_times(obs_direct)
        sites = _first_sites(obs_direct)
        ct = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            _clean_caldict(sites, times), obs_direct.tarr,
            dtermdict=dterm_dict_factory(sites, times=(SPLIT_DTERM_TIME,),
                                         dr=SPLIT_DR, dl=SPLIT_DL),
            source=obs_direct.source, mjd=obs_direct.mjd,
        )
        for site in sites:
            assert len(ct.gains[site]) == len(times)
            assert len(ct.dterms[site]) == 1
            assert ct.dterms[site]['time'][0] == SPLIT_DTERM_TIME
            np.testing.assert_array_equal(ct.gains[site]['rscale'], SPLIT_GAIN_R)
            np.testing.assert_array_equal(ct.dterms[site]['dr'], SPLIT_DR)

    def test_constructor_single_record_list_site(self, obs_direct):
        """A site handed over as a bare list of records is normalised, not rejected.

        network_cal and polgains_cal leave this shape behind for a site seen in
        exactly one non-first scan.
        """
        times = _span_times(obs_direct)
        site = _first_sites(obs_direct, 1)[0]
        row = _clean_caldict([site], times)[site][0]
        ct = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            {site: [row]}, obs_direct.tarr,
            source=obs_direct.source, mjd=obs_direct.mjd,
        )
        assert len(ct.gains[site]) == 1
        assert ct.gains[site]['rscale'][0] == SPLIT_GAIN_R

    def test_constructor_rejects_non_dict_dtermdict(self, obs_direct, dterm_dict_factory):
        """A non-dict dtermdict= names the problem instead of failing inside dict()."""
        site = _first_sites(obs_direct, 1)[0]
        table = dterm_dict_factory([site])[site]     # the bare table, not a dict
        with pytest.raises(TypeError, match="dtermdict must be a dict"):
            eh.caltable.Caltable(
                obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
                _clean_caldict([site], _span_times(obs_direct)), obs_direct.tarr,
                source=obs_direct.source, mjd=obs_direct.mjd, dtermdict=table,
            )

    def test_constructor_rejects_non_dict_datadict(self, obs_direct):
        """A bare array as datadict raises; the gains are a dict keyed by site."""
        site = _first_sites(obs_direct, 1)[0]
        arr = _clean_caldict([site], _span_times(obs_direct))[site]
        with pytest.raises(TypeError, match="datadict must be a dict"):
            eh.caltable.Caltable(
                obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
                arr, obs_direct.tarr, source=obs_direct.source, mjd=obs_direct.mjd,
            )


class TestSplitStateRoundTrips:
    """copy / pickle carry both tables, and legacy states still migrate."""

    def _dterm_caltable(self, obs):
        sites = _first_sites(obs)
        dterms = {site: np.array([(SPLIT_DTERM_TIME, SPLIT_DR, SPLIT_DL)],
                                 dtype=ehc.DTDTERM) for site in sites}
        return eh.caltable.Caltable(
            obs.ra, obs.dec, obs.rf, obs.bw,
            _clean_caldict(sites, _span_times(obs)), obs.tarr, dtermdict=dterms,
            source=obs.source, mjd=obs.mjd,
        )

    def test_copy_preserves_dterms_independently(self, obs_direct):
        """copy() deep-copies the leakage table as well as the gains."""
        ct = self._dterm_caltable(obs_direct)
        site = _first_sites(obs_direct, 1)[0]
        cp = ct.copy()
        np.testing.assert_array_equal(cp.dterms[site]['dr'], SPLIT_DR)
        cp.dterms[site]['dr'] *= 10
        np.testing.assert_array_equal(ct.dterms[site]['dr'], SPLIT_DR)

    def test_pickle_roundtrip_with_dterms(self, obs_direct):
        """Both tables survive a pickle round trip, and data comes back as an alias."""
        ct = self._dterm_caltable(obs_direct)
        revived = pickle.loads(pickle.dumps(ct))
        assert set(revived.dterms) == set(ct.dterms)
        for site in ct.gains:
            np.testing.assert_array_equal(revived.gains[site], ct.gains[site])
            np.testing.assert_array_equal(revived.dterms[site], ct.dterms[site])
        # the alias survives the round trip as an alias, not a copy
        assert revived.data is revived.gains

    def test_setstate_non_dict_data_stored_verbatim(self, obs_direct):
        """A pre-split pickle whose 'data' was never a dict is passed through untouched."""
        site = _first_sites(obs_direct, 1)[0]
        arr = _clean_caldict([site], _span_times(obs_direct))[site]
        ct = self._dterm_caltable(obs_direct)
        state = dict(ct.__dict__)
        state.pop('gains')
        state.pop('dterms')
        state['data'] = arr

        revived = eh.caltable.Caltable.__new__(eh.caltable.Caltable)
        revived.__setstate__(state)
        assert revived.gains is arr
        assert revived.dterms == {}

    def test_setstate_drops_legacy_data_key(self, obs_direct):
        """A legacy pickle's 'data' key is consumed, not left in the instance dict.

        data is a property now, and a property shadows an instance-dict entry of
        the same name, so leaving one behind would make those gains unreachable.
        """
        ct = self._dterm_caltable(obs_direct)
        site = _first_sites(obs_direct, 1)[0]
        state = dict(ct.__dict__)
        state.pop('gains')
        state.pop('dterms')
        state['data'] = _clean_caldict([site], _span_times(obs_direct))

        revived = eh.caltable.Caltable.__new__(eh.caltable.Caltable)
        revived.__setstate__(state)
        assert 'data' not in revived.__dict__
        np.testing.assert_array_equal(revived.gains[site]['rscale'], SPLIT_GAIN_R)

    def test_setstate_leaves_the_caller_state_dict_alone(self, obs_direct):
        """__setstate__ migrates onto a copy, not onto the dict it was handed.

        Unpickling passes a throwaway dict, but a direct call passes one the
        caller still owns, so consuming its 'data' key in place is visible to
        them. It also breaks the next restore from that dict: the migration is
        skipped as already-done and both objects end up on one gains dict.

        The row arrays stay shared, which is the same zero-copy contract the
        constructor has -- hand it the same arrays and you get the same buffers.
        """
        site = _first_sites(obs_direct, 1)[0]
        ct = self._dterm_caltable(obs_direct)
        state = dict(ct.__dict__)
        state.pop('gains')
        state.pop('dterms')
        state['data'] = _clean_caldict([site], _span_times(obs_direct))
        keys_before = set(state)

        first = eh.caltable.Caltable.__new__(eh.caltable.Caltable)
        first.__setstate__(state)
        assert set(state) == keys_before      # 'data' not consumed, no 'gains' added

        second = eh.caltable.Caltable.__new__(eh.caltable.Caltable)
        second.__setstate__(state)
        assert first.gains is not second.gains
        first.gains['EXTRASITE'] = None
        assert 'EXTRASITE' not in second.gains


class TestSplitLeavesApplycalUnchanged:
    """Carrying a D-term table must not perturb gain application."""

    def test_applycal_with_dterms_equals_without(self, obs_direct, dterm_dict_factory):
        """applycal ignores the D-term table, so the two give identical output."""
        times = _span_times(obs_direct)
        sites = obs_direct.tarr['site']
        kwargs = dict(source=obs_direct.source, mjd=obs_direct.mjd,
                      timetype=obs_direct.timetype)
        ct_leaky = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            _clean_caldict(sites, times), obs_direct.tarr,
            dtermdict=dterm_dict_factory(list(sites), dr=SPLIT_DR, dl=SPLIT_DL),
            **kwargs)
        ct_clean = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            _clean_caldict(sites, times), obs_direct.tarr, **kwargs)

        assert ct_leaky.dterms
        assert ct_clean.dterms == {}

        with pytest.warns(MixedPolConventionWarning):
            out_leaky = ct_leaky.applycal(obs_direct, interp='nearest')
        out_clean = ct_clean.applycal(obs_direct, interp='nearest')

        _assert_same_calibration(out_leaky.switch_polrep('circ'),
                                 out_clean.switch_polrep('circ'))


class TestSplitFixups:
    """Regressions for defects found reviewing the split."""

    def test_merge_self_side_gains_not_aliased(self, obs_direct,
                                               constant_gain_caltable_factory):
        """A site only the calling table has is copied into the merged result.

        Sharing it would let the merged table's invert_gains rewrite the input's
        gains, so a later applycal on the input divides where it should multiply.
        """
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        site = _first_sites(obs_direct, 1)[0]
        ct_b.data.pop(site)

        out = ct_a.merge([ct_b])

        assert out.data[site] is not ct_a.data[site]
        out.data[site]['rscale'] *= 10
        np.testing.assert_allclose(ct_a.data[site]['rscale'], MERGE_GAIN_A)

    def test_merge_tolerates_none_gain_table(self, obs_direct,
                                             constant_gain_caltable_factory):
        """A site whose gain table is None merges instead of raising.

        pad_scans already skips None entries, so they must not be assumed
        copyable on the way through merge.
        """
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        site = _first_sites(obs_direct, 1)[0]
        ct_a.data.pop(site)
        ct_b.gains[site] = None

        out = ct_a.merge([ct_b])
        assert out.data[site] is None

    def test_data_setter_normalizes_list_entries(self, unity_caltable, obs_direct):
        """A caldict holding a bare list of records is reshaped on assignment.

        The solvers leave that shape behind, and the constructor already fixes
        it, so assigning the same dict should not store something unindexable.
        """
        ct = unity_caltable.copy()
        site = _first_sites(obs_direct, 1)[0]
        row = _clean_caldict([site], _span_times(obs_direct))[site][0]

        ct.data = {site: [row]}

        assert isinstance(ct.gains[site], np.ndarray)
        assert ct.gains[site]['rscale'][0] == SPLIT_GAIN_R

    def test_constructor_normalizes_zero_d_dterm_record(self, obs_direct):
        """A 0-d D-term record becomes a one-row table.

        Solvers build a single time the same way they build gain rows, and
        save_caltable calls len() on whatever is stored.
        """
        site = _first_sites(obs_direct, 1)[0]
        rec = np.zeros((), dtype=ehc.DTDTERM)
        rec['dr'] = SPLIT_DR
        ct = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            _clean_caldict([site], _span_times(obs_direct)), obs_direct.tarr,
            source=obs_direct.source, mjd=obs_direct.mjd, dtermdict={site: rec},
        )
        assert len(ct.dterms[site]) == 1
        assert ct.dterms[site]['dr'][0] == SPLIT_DR

    def test_empty_dterm_table_is_not_stored(self, obs_direct):
        """An empty D-term table is dropped rather than kept as leakage.

        A sidecar file holding only its version line reads back this way, and
        `if self.dterms:` would then warn about leakage that is not there.
        """
        site = _first_sites(obs_direct, 1)[0]
        ct = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            _clean_caldict([site], _span_times(obs_direct)), obs_direct.tarr,
            source=obs_direct.source, mjd=obs_direct.mjd,
            dtermdict={site: np.array([])},
        )
        assert ct.dterms == {}

    def test_empty_typed_dterm_table_is_not_stored(self, obs_direct):
        """A zero-row table of the right dtype is dropped like an untyped one.

        The shared normalizer keeps empty tables so that an empty gain table
        survives; dropping them is the D-term side's own rule.
        """
        site = _first_sites(obs_direct, 1)[0]
        ct = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            _clean_caldict([site], _span_times(obs_direct)), obs_direct.tarr,
            source=obs_direct.source, mjd=obs_direct.mjd,
            dtermdict={site: np.zeros(0, dtype=ehc.DTDTERM)},
        )
        assert ct.dterms == {}

    def test_stale_dterm_file_removed_on_resave(self, obs_direct,
                                                injected_gain_caltable_factory,
                                                dterm_dict_factory, tmp_path):
        """Re-saving without leakage clears the sidecar from a reused directory.

        Otherwise the next load re-attaches D-terms the user believes they
        dropped.
        """
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        ct.dterms = dterm_dict_factory(list(ct.data))
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))
        assert list(tmp_path.glob("*" + eh.caltable.DTERM_FILE_SUFFIX))

        ct.dterms = {}
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path),
                                  overwrite=True)

        assert not list(tmp_path.glob("*" + eh.caltable.DTERM_FILE_SUFFIX))
        assert eh.caltable.load_caltable(obs_direct, str(tmp_path)).dterms == {}

    def test_pad_scans_keeps_linear_gain_dtype(self, obs_direct):
        """A linear-feed gain table pads as itself instead of being recast.

        The rows were being rebuilt with the circular dtype, which casts by
        position, so the X gains came back labelled rscale.
        """
        site = _first_sites(obs_direct, 1)[0]
        times = np.array([0.0, 0.1])
        lin = np.zeros(len(times), dtype=ehc.DTCAL_LIN)
        lin['time'] = times
        lin['xscale'] = [3 + 0j, 4 + 0j]
        lin['yscale'] = [5 + 0j, 6 + 0j]
        # a linear table needs a linear site
        tarr = obs_direct.tarr.copy()
        tarr['feed_type'][np.where(tarr['site'] == site)] = 'xy'
        ct = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            {site: lin}, tarr,
            source=obs_direct.source, mjd=obs_direct.mjd,
        )

        out = ct.pad_scans(maxdiff=PAD_SCAN_MAXDIFF_SEC, padtype='endval')

        assert out.data[site].dtype.names == ('time', 'xscale', 'yscale')
        np.testing.assert_array_equal(out.data[site]['xscale'][:2], [3 + 0j, 3 + 0j])

    def test_plot_dterms_draws_the_reduced_table(self, obs_direct, dterm_dict_factory):
        """The tarr holds each D-term table's reduced value, so that is what is drawn."""
        site = _first_sites(obs_direct, 1)[0]
        ct = eh.caltable.Caltable(obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
                                  {}, obs_direct.tarr, dtermdict=dterm_dict_factory([site]),
                                  source=obs_direct.source, mjd=obs_direct.mjd)

        with warnings.catch_warnings():
            warnings.simplefilter('error', MixedPolConventionWarning)
            ct.plot_dterms(sites=[site], show=False)
        xs = np.concatenate([line.get_xdata() for ax in plt.gcf().axes
                             for line in ax.get_lines()])
        assert np.any(np.isclose(xs, ct.tarr[ct.tkey[site]]['d_p1'].real))
        plt.close('all')


class TestDtermPersistence:
    """D-terms round-trip through their own per-site files. The gain files keep
    their long-standing format, so directories written before the split still
    load and directories written now are still readable by older code."""

    def test_save_load_roundtrip_with_dterms(self, obs_direct,
                                             injected_gain_caltable_factory,
                                             dterm_dict_factory, tmp_path):
        """D-terms written on their own time grid come back on that same grid."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        ct.dterms = dterm_dict_factory(list(ct.data), times=DTERM_TIMES)
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))

        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        assert set(loaded.dterms) == set(ct.dterms)
        for site in ct.dterms:
            np.testing.assert_allclose(loaded.dterms[site]['dr'],
                                       ct.dterms[site]['dr'], rtol=GAIN_RTOL)
            np.testing.assert_allclose(loaded.dterms[site]['dl'],
                                       ct.dterms[site]['dl'], rtol=GAIN_RTOL)
            np.testing.assert_allclose(loaded.dterms[site]['time'],
                                       ct.dterms[site]['time'], atol=TIME_ATOL)

    def test_single_row_dterm_file_roundtrip(self, obs_direct,
                                             injected_gain_caltable_factory,
                                             dterm_dict_factory, tmp_path):
        """A one-row file, the storage form of a track-constant leakage, round-trips."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        ct.dterms = dterm_dict_factory(list(ct.data))
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))

        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        for site in ct.dterms:
            assert len(loaded.dterms[site]) == 1
            np.testing.assert_allclose(loaded.dterms[site]['dr'],
                                       ct.dterms[site]['dr'], rtol=GAIN_RTOL)

    def test_dterm_file_has_version_header(self, obs_direct,
                                           injected_gain_caltable_factory,
                                           dterm_dict_factory, tmp_path):
        """The D-term file leads with its version line."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        site = _first_sites(obs_direct, 1)[0]
        ct.dterms = dterm_dict_factory([site])
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))

        path = tmp_path / f"{ct.source}_{site}{eh.caltable.DTERM_FILE_SUFFIX}"
        first_line = path.read_text().splitlines()[0]
        assert first_line == eh.caltable.DTERM_FILE_HEADER

    def test_gains_only_dir_has_no_dterm_files(self, obs_direct,
                                               injected_gain_caltable_factory,
                                               tmp_path):
        """A table with no leakage writes exactly what it always did, and loads back empty."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        assert ct.dterms == {}
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))

        assert not list(tmp_path.glob("*" + eh.caltable.DTERM_FILE_SUFFIX))
        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        assert loaded.dterms == {}

    def test_sqrt_gains_does_not_touch_dterms(self, obs_direct,
                                              injected_gain_caltable_factory,
                                              dterm_dict_factory, tmp_path):
        """sqrt_gains is a gain-side convention; leakage is written and read unchanged."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        site = _first_sites(obs_direct, 1)[0]
        ct.dterms = dterm_dict_factory([site])
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path),
                                  sqrt_gains=True)

        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path),
                                           sqrt_gains=True)
        np.testing.assert_allclose(loaded.dterms[site]['dr'],
                                   ct.dterms[site]['dr'], rtol=GAIN_RTOL)

    def test_dterm_files_without_gains_returns_false(self, obs_direct,
                                                     injected_gain_caltable_factory,
                                                     dterm_dict_factory, tmp_path):
        """The directory gate is unchanged: no gain files still means no table."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        ct.dterms = dterm_dict_factory(list(ct.data))
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))
        for gain_file in tmp_path.glob(f"{ct.source}_*.txt"):
            if not gain_file.name.endswith(eh.caltable.DTERM_FILE_SUFFIX):
                gain_file.unlink()

        assert eh.caltable.load_caltable(obs_direct, str(tmp_path)) is False

    def test_gains_only_save_dir_byte_identical_to_pre_split(self, obs_direct,
                                                             tmp_path):
        """The gain files keep their historic headerless five-column layout.

        Every cal directory anyone already has on disk is in this format, so the
        split must leave it alone byte for byte. The times here land on whole
        MJDs and the gains on exact binary fractions, which makes the expected
        bytes something this test can spell out rather than recompute.
        """
        site = _first_sites(obs_direct, 1)[0]
        table = np.zeros(2, dtype=DTCAL)
        table['time'] = [0.0, 24.0]              # mjd exactly, then mjd + 1
        table['rscale'] = 2.0 + 0j
        table['lscale'] = 0.5 + 0j
        ct = eh.caltable.Caltable(
            obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
            {site: table}, obs_direct.tarr, source=obs_direct.source,
            mjd=obs_direct.mjd, timetype=obs_direct.timetype)
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))

        mjd = float(obs_direct.mjd)
        written = (tmp_path / f"{obs_direct.source}_{site}.txt").read_text()
        assert written == (f"{mjd} 2.0 0.0 0.5 0.0\n"
                           f"{mjd + 1.0} 2.0 0.0 0.5 0.0\n")
        # and a leakage-free table grows no D-term sidecar
        assert not list(tmp_path.glob("*" + eh.caltable.DTERM_FILE_SUFFIX))


class TestSaveOverwriteGuard:
    """save_caltable refuses to clobber an existing caltable unless told to."""

    def test_resave_raises_without_overwrite(self, obs_direct,
                                             injected_gain_caltable_factory,
                                             tmp_path):
        """A second save into the same directory raises by default."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))
        with pytest.raises(Exception, match="overwrite=True"):
            eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))

    def test_resave_with_overwrite_replaces(self, obs_direct,
                                            injected_gain_caltable_factory,
                                            tmp_path):
        """overwrite=True re-saves, and the directory reflects the new gains."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))
        site = _first_sites(obs_direct, 1)[0]
        ct.gains[site]['rscale'] *= 2
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path),
                                  overwrite=True)
        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        np.testing.assert_allclose(loaded.gains[site]['rscale'],
                                   ct.gains[site]['rscale'], rtol=GAIN_RTOL)

    def test_stale_gain_file_removed_on_resave(self, obs_direct,
                                               injected_gain_caltable_factory,
                                               tmp_path):
        """A site dropped from the table loses its file, same as D-terms do."""
        ct = injected_gain_caltable_factory(seed=SEED_DTERM_ROUNDTRIP)
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path))
        site = _first_sites(obs_direct, 1)[0]
        gainfile = tmp_path / f"{ct.source}_{site}.txt"
        assert gainfile.exists()

        ct.gains.pop(site)
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path),
                                  overwrite=True)

        assert not gainfile.exists()
        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        assert site not in loaded.gains


class TestLoadSingleRowAndLegacyGainFiles:
    """Regressions for the gain loader: one-row files used to fail with
    "format unknown" because a 1-D loadtxt result iterates as characters."""

    def test_single_row_gain_file_loads(self, obs_direct, tmp_path):
        """A one-row gain file loads.

        It used to fail with "format unknown": a 1-D loadtxt result iterates as
        characters, so len(row) measured a string length instead of a column count.
        """
        site = _first_sites(obs_direct, 1)[0]
        time_mjd = obs_direct.mjd + SINGLE_ROW_TIME_HR / 24.0
        path = tmp_path / f"{obs_direct.source}_{site}.txt"
        path.write_text(f"{time_mjd} 1.5 0.25 2.5 -0.5\n")

        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        assert len(loaded.data[site]) == 1
        np.testing.assert_allclose(loaded.data[site]['rscale'][0], 1.5 + 0.25j)
        np.testing.assert_allclose(loaded.data[site]['lscale'][0], 2.5 - 0.5j)
        np.testing.assert_allclose(loaded.data[site]['time'][0],
                                   SINGLE_ROW_TIME_HR, atol=TIME_ATOL)

    def test_load_legacy_three_column_real_gains(self, obs_direct, tmp_path):
        """The oldest on-disk vintage, three columns of real-valued gains, still loads."""
        site = _first_sites(obs_direct, 1)[0]
        t0 = obs_direct.mjd + SINGLE_ROW_TIME_HR / 24.0
        t1 = obs_direct.mjd + (SINGLE_ROW_TIME_HR + 1.0) / 24.0
        path = tmp_path / f"{obs_direct.source}_{site}.txt"
        path.write_text(f"{t0} 1.5 2.5\n{t1} 3.5 4.5\n")

        loaded = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        np.testing.assert_allclose(loaded.data[site]['rscale'], [1.5, 3.5])
        np.testing.assert_allclose(loaded.data[site]['lscale'], [2.5, 4.5])


class TestApplycalWarnsOnDterms:
    """applycal corrects gains only. If the table carries leakage, say so
    rather than letting it look like the data came back fully calibrated."""

    def test_applycal_warns_on_unapplied_dterms(self, obs_direct,
                                                constant_gain_caltable_factory,
                                                dterm_dict_factory):
        """A table carrying leakage says so, naming the sites it did not correct."""
        ct = constant_gain_caltable_factory(APPLYCAL_WARN_GAIN)
        site = _first_sites(obs_direct, 1)[0]
        ct.dterms = dterm_dict_factory([site])

        with pytest.warns(MixedPolConventionWarning, match=site):
            ct.applycal(obs_direct)

    def test_applycal_silent_without_dterms(self, obs_direct,
                                            constant_gain_caltable_factory):
        """A gains-only table calibrates without complaint."""
        ct = constant_gain_caltable_factory(APPLYCAL_WARN_GAIN)
        assert ct.dterms == {}

        # Match the D-term warning itself: applycal's polrep conversion emits a
        # once-per-session warning of the same class, so escalating the whole
        # category would make this depend on test order.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ct.applycal(obs_direct)

        assert not [w for w in caught if "carries D-terms" in str(w.message)]

    def test_warning_does_not_change_the_output(self, obs_direct,
                                                constant_gain_caltable_factory,
                                                dterm_dict_factory):
        """The warning is advisory: the data returned is the same gains-only result."""
        ct_plain = constant_gain_caltable_factory(APPLYCAL_WARN_GAIN)
        ct_leaky = constant_gain_caltable_factory(APPLYCAL_WARN_GAIN)
        ct_leaky.dterms = dterm_dict_factory(list(ct_leaky.data))

        out_plain = ct_plain.applycal(obs_direct)
        with pytest.warns(MixedPolConventionWarning):
            out_leaky = ct_leaky.applycal(obs_direct)

        for field in ('vis', 'sigma'):
            np.testing.assert_array_equal(out_plain.data[field], out_leaky.data[field])


class TestPlottingWithDterms:
    """The gain plot is unaffected by leakage riding along in the same table."""

    def test_plot_gains_smoke_with_dterms_present(self, obs_direct,
                                                 constant_gain_caltable_factory,
                                                 dterm_dict_factory):
        import matplotlib.pyplot as plt

        ct = constant_gain_caltable_factory(CONST_REAL_GAIN)
        ct.dterms = dterm_dict_factory(_first_sites(obs_direct, 1))

        original_backend = plt.get_backend()
        plt.switch_backend('Agg')                 # never open a window in CI
        try:
            axis = ct.plot_gains(_first_sites(obs_direct, 2), show=False)
            assert axis is not None
            assert len(axis.get_lines()) > 0
        finally:
            plt.close('all')
            plt.switch_backend(original_backend)


class TestTransformsCarryDterms:
    """pad_scans / scan_avg / merge resample gains; the leakage table rides
    along on its own time grid instead of being silently dropped."""

    def test_pad_scans_forwards_dterms_deepcopy(self, obs_direct, dterm_dict_factory):
        """Padding the gain grid carries the leakage through without resampling it."""
        site = _first_sites(obs_direct, 1)[0]
        dterms = dterm_dict_factory([site], dr=SPLIT_DR, dl=SPLIT_DL)
        ct = _multi_scan_caltable(obs_direct, n_scans=len(PAD_SCAN_MEDIAN_GAINS),
                                  rscale=PAD_SCAN_ENDVAL_GAIN,
                                  lscale=PAD_SCAN_ENDVAL_GAIN,
                                  dterms=dterms)
        out = ct.pad_scans(maxdiff=PAD_SCAN_MAXDIFF_SEC, padtype='endval')

        np.testing.assert_array_equal(out.dterms[site]['dr'], SPLIT_DR)
        # padding the gain grid must not resample leakage: one row in, one out
        assert len(out.dterms[site]) == 1
        # forwarded as a deep copy, so the output does not share the input's array
        out.dterms[site]['dr'] *= 10
        np.testing.assert_array_equal(ct.dterms[site]['dr'], SPLIT_DR)

    def test_scan_avg_forwards_dterms(self, obs_direct, dterm_dict_factory):
        """Averaging gains per scan leaves the leakage table intact."""
        site = _first_sites(obs_direct, 1)[0]
        dterms = dterm_dict_factory([site], dr=SPLIT_DR, dl=SPLIT_DL)
        ct = _scan_aligned_caltable(obs_direct, np.array(SCAN_COH_GAINS),
                                    dterms=dterms)
        out = ct.scan_avg(obs_direct, incoherent=False)

        np.testing.assert_array_equal(out.dterms[site]['dr'], SPLIT_DR)
        assert len(out.dterms[site]) == 1
        out.dterms[site]['dr'] *= 10
        np.testing.assert_array_equal(ct.dterms[site]['dr'], SPLIT_DR)

    def test_merge_forwards_one_sided_dterms_no_aliasing(
            self, obs_direct, constant_gain_caltable_factory, dterm_dict_factory):
        """Leakage from one side is copied into the merged table, not aliased to it."""
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        site = _first_sites(obs_direct, 1)[0]
        ct_b.dterms = dterm_dict_factory([site], dr=SPLIT_DR, dl=SPLIT_DL)

        out = ct_a.merge([ct_b])

        np.testing.assert_array_equal(out.dterms[site]['dr'], SPLIT_DR)
        assert out.dterms[site] is not ct_b.dterms[site]
        out.dterms[site]['dr'] *= 10
        np.testing.assert_array_equal(ct_b.dterms[site]['dr'], SPLIT_DR)

    def test_merge_one_sided_dterms_leave_gains_alone(
            self, obs_direct, constant_gain_caltable_factory, dterm_dict_factory):
        """Carrying leakage across a merge does not disturb the gain multiplication."""
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        ct_b.dterms = dterm_dict_factory(_first_sites(obs_direct, 1),
                                         dr=SPLIT_DR, dl=SPLIT_DL)
        out = ct_a.merge([ct_b])
        out_r, out_l = _stack_gains(out)
        np.testing.assert_allclose(out_r, MERGE_GAIN_A * MERGE_GAIN_B,
                                   rtol=INTERP_RTOL)
        np.testing.assert_allclose(out_l, MERGE_GAIN_A * MERGE_GAIN_B,
                                   rtol=INTERP_RTOL)

    def test_merge_both_sides_dterms_raises(
            self, obs_direct, constant_gain_caltable_factory, dterm_dict_factory):
        """Two leakage solutions for one site refuse to merge.

        They do compose, since J = G(I+D) is closed under multiplication, but not
        the way gains do and not commutatively. Raising beats a quietly wrong table.
        """
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        sites = _first_sites(obs_direct, 1)
        ct_a.dterms = dterm_dict_factory(sites, dr=SPLIT_DR, dl=SPLIT_DL)
        ct_b.dterms = dterm_dict_factory(sites, dr=SPLIT_DL, dl=SPLIT_DR)

        with pytest.raises(NotImplementedError, match="D-terms"):
            ct_a.merge([ct_b])

    def test_merge_disjoint_dterm_sites_both_kept(
            self, obs_direct, constant_gain_caltable_factory, dterm_dict_factory):
        """Leakage for different sites on either side is unioned."""
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        site_a, site_b = _first_sites(obs_direct, 2)
        ct_a.dterms = dterm_dict_factory([site_a], dr=SPLIT_DR, dl=SPLIT_DL)
        ct_b.dterms = dterm_dict_factory([site_b], dr=SPLIT_DL, dl=SPLIT_DR)

        out = ct_a.merge([ct_b])

        assert set(out.dterms) == {site_a, site_b}
        np.testing.assert_array_equal(out.dterms[site_a]['dr'], SPLIT_DR)
        np.testing.assert_array_equal(out.dterms[site_b]['dr'], SPLIT_DL)

    def test_merge_keeps_tarr_row_for_dterm_only_site(
            self, obs_direct, constant_gain_caltable_factory, dterm_dict_factory):
        # A site can carry leakage with no gain rows. Its array row has to come
        # along, or save_caltable -- which walks tarr -- drops the solved
        # leakage without a word.
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)

        foreign = np.zeros(1, dtype=DTARR)
        foreign['site'] = ['NEWSITE']
        foreign['feed_type'] = ['rl']
        ct_b.tarr = np.append(ct_b.tarr, foreign)
        ct_b.tkey = {s: i for i, s in enumerate(ct_b.tarr['site'])}
        ct_b.dterms = dterm_dict_factory(['NEWSITE'], dr=SPLIT_DR, dl=SPLIT_DL)

        out = ct_a.merge([ct_b])

        assert 'NEWSITE' in out.dterms
        assert 'NEWSITE' in list(out.tarr['site'])
        assert 'NEWSITE' not in out.gains          # leakage only, no gains
        # exactly one row, i.e. the gain loop did not append it a second time
        assert list(out.tarr['site']).count('NEWSITE') == 1

    def test_merge_dterm_site_absent_from_both_tarrs_is_tolerated(
            self, obs_direct, constant_gain_caltable_factory, dterm_dict_factory):
        # No array row exists to copy, so merge cannot invent one; it must not
        # raise either. Persisting such a site is a separate problem.
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        ct_b.dterms = dterm_dict_factory(['GHOST'], dr=SPLIT_DR, dl=SPLIT_DL)

        out = ct_a.merge([ct_b])

        assert 'GHOST' in out.dterms
        assert 'GHOST' not in list(out.tarr['site'])

    def test_merge_disjoint_site_gains_not_aliased(
            self, obs_direct, constant_gain_caltable_factory):
        """A gain array adopted from the other table is copied, so it cannot be mutated back."""
        ct_a = constant_gain_caltable_factory(MERGE_GAIN_A)
        ct_b = constant_gain_caltable_factory(MERGE_GAIN_B)
        site = _first_sites(obs_direct, 1)[0]
        ct_a.data.pop(site)

        out = ct_a.merge([ct_b])

        assert out.data[site] is not ct_b.data[site]
        out.data[site]['rscale'] *= 10
        np.testing.assert_allclose(ct_b.data[site]['rscale'], MERGE_GAIN_B)


# ---------------------------------------------------------------------------
# Section 12: Each site's tables follow its feed_type
# ---------------------------------------------------------------------------

def _tarr_with_feeds(obs, feeds):
    """Copy of obs.tarr with feed_type set per site from a {site: feed_type} dict."""
    tarr = obs.tarr.copy()
    for site, feed in feeds.items():
        tarr['feed_type'][tarr['site'] == site] = feed
    return tarr


def _gain_table(times, dtype=DTCAL):
    """A per-site gain table with constant GAIN_P1/P2 gains."""
    table = np.zeros(len(times), dtype=dtype)
    table['time'] = times
    table['p1scale'] = GAIN_P1
    table['p2scale'] = GAIN_P2
    return table


def _caltable(obs, gains, tarr, dterms=None):
    return eh.caltable.Caltable(obs.ra, obs.dec, obs.rf, obs.bw, gains, tarr,
                                dtermdict=dterms, source=obs.source, mjd=obs.mjd)


class TestBasisDispatch:
    """Each site's tables take the dtype of that site's feed_type."""

    def test_circular_table_on_linear_site_is_relabelled_view(self, obs_direct):
        site = _first_sites(obs_direct, 1)[0]
        table = _gain_table([0.0, 1.0])
        ct = _caltable(obs_direct, {site: table},
                       _tarr_with_feeds(obs_direct, {site: 'xy'}))
        assert ct.gains[site].dtype == np.dtype(ehc.DTCAL_LIN)
        assert np.shares_memory(ct.gains[site], table)
        np.testing.assert_array_equal(ct.gains[site]['xscale'], GAIN_P1)
        np.testing.assert_array_equal(ct.gains[site]['yscale'], GAIN_P2)

    def test_mixed_array_types_each_site(self, obs_direct):
        lin_site, circ_site = _first_sites(obs_direct, 2)
        tarr = _tarr_with_feeds(obs_direct, {lin_site: 'xy', circ_site: 'rl'})
        ct = _caltable(obs_direct, {lin_site: _gain_table([0.0]),
                                    circ_site: _gain_table([0.0])}, tarr)
        assert ct.gains[lin_site].dtype == np.dtype(ehc.DTCAL_LIN)
        assert ct.gains[circ_site].dtype == np.dtype(ehc.DTCAL_CIRC)

    @pytest.mark.parametrize('feed', ['rx', 'lr', '??'])
    def test_unsupported_feed_type_raises(self, obs_direct, feed):
        site = _first_sites(obs_direct, 1)[0]
        with pytest.raises(NotImplementedError, match='feed_type'):
            _caltable(obs_direct, {site: _gain_table([0.0])},
                      _tarr_with_feeds(obs_direct, {site: feed}))

    def test_linear_table_on_circular_site_raises(self, obs_direct):
        site = _first_sites(obs_direct, 1)[0]
        with pytest.raises(Exception, match='feed_type'):
            _caltable(obs_direct, {site: _gain_table([0.0], dtype=ehc.DTCAL_LIN)},
                      obs_direct.tarr)

    def test_site_missing_from_tarr_keeps_its_dtype(self, obs_direct):
        ct = _caltable(obs_direct, {'GHOST': _gain_table([0.0], dtype=ehc.DTCAL_LIN)},
                       obs_direct.tarr)
        assert ct.gains['GHOST'].dtype == np.dtype(ehc.DTCAL_LIN)

    def test_dterms_typed_from_feed_type(self, obs_direct):
        site = _first_sites(obs_direct, 1)[0]
        dterms = np.zeros(1, dtype=ehc.DTDTERM)
        dterms['dr'] = SPLIT_DR
        ct = _caltable(obs_direct, {site: _gain_table([0.0])},
                       _tarr_with_feeds(obs_direct, {site: 'xy'}), dterms={site: dterms})
        assert ct.dterms[site].dtype == np.dtype(ehc.DTDTERM_LIN)
        np.testing.assert_array_equal(ct.dterms[site]['dx'], SPLIT_DR)

    def test_data_setter_dispatches(self, obs_direct):
        site = _first_sites(obs_direct, 1)[0]
        ct = _caltable(obs_direct, {site: _gain_table([0.0])},
                       _tarr_with_feeds(obs_direct, {site: 'xy'}))
        ct.data = {site: _gain_table([0.0, 2.0])}
        assert ct.gains[site].dtype == np.dtype(ehc.DTCAL_LIN)


class TestLinearPersistence:
    """Linear tables survive save/load; the basis is read back from array.txt."""

    def test_mixed_array_roundtrip(self, obs_direct, tmp_path):
        lin_site, circ_site = _first_sites(obs_direct, 2)
        tarr = _tarr_with_feeds(obs_direct, {lin_site: 'xy', circ_site: 'rl'})
        dterms = np.zeros(1, dtype=ehc.DTDTERM_LIN)
        dterms['time'] = SINGLE_ROW_TIME_HR
        dterms['dx'] = SPLIT_DR
        dterms['dy'] = SPLIT_DL
        ct = _caltable(obs_direct, {lin_site: _gain_table([0.0, 1.0]),
                                    circ_site: _gain_table([0.0, 1.0])},
                       tarr, dterms={lin_site: dterms})

        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path), overwrite=True)
        back = eh.caltable.load_caltable(obs_direct, str(tmp_path))

        assert back.gains[lin_site].dtype == np.dtype(ehc.DTCAL_LIN)
        assert back.gains[circ_site].dtype == np.dtype(ehc.DTCAL_CIRC)
        assert back.dterms[lin_site].dtype == np.dtype(ehc.DTDTERM_LIN)
        np.testing.assert_allclose(back.gains[lin_site]['xscale'], GAIN_P1, rtol=GAIN_RTOL)
        np.testing.assert_allclose(back.gains[lin_site]['yscale'], GAIN_P2, rtol=GAIN_RTOL)
        np.testing.assert_allclose(back.dterms[lin_site]['dy'], SPLIT_DL, rtol=GAIN_RTOL)


class TestMergeFeedTypes:

    def test_disjoint_circular_and_linear_sites_merge(self, obs_direct):
        lin_site, circ_site = _first_sites(obs_direct, 2)
        tarr = _tarr_with_feeds(obs_direct, {lin_site: 'xy'})
        ct_lin = _caltable(obs_direct, {lin_site: _gain_table([0.0, 1.0])}, tarr)
        ct_circ = _caltable(obs_direct, {circ_site: _gain_table([0.0, 1.0])}, tarr)

        out = ct_lin.merge([ct_circ])

        assert out.gains[lin_site].dtype == np.dtype(ehc.DTCAL_LIN)
        assert out.gains[circ_site].dtype == np.dtype(ehc.DTCAL_CIRC)

    def test_same_site_with_different_feed_types_raises(self, obs_direct):
        site = _first_sites(obs_direct, 1)[0]
        ct_lin = _caltable(obs_direct, {site: _gain_table([0.0, 1.0])},
                           _tarr_with_feeds(obs_direct, {site: 'xy'}))
        ct_circ = _caltable(obs_direct, {site: _gain_table([0.0, 1.0])}, obs_direct.tarr)
        with pytest.raises(Exception, match='feed_type'):
            ct_lin.merge([ct_circ])


class TestGainPlotPol:
    """plot_gains and plot_compare_gains take R, L, X, Y, p1 or p2."""

    @pytest.fixture
    def linear_caltable(self, obs_direct):
        sites = _first_sites(obs_direct, 2)
        times = [obs_direct.data['time'].min(), obs_direct.data['time'].max()]
        return _caltable(obs_direct, {s: _gain_table(times) for s in sites},
                         _tarr_with_feeds(obs_direct, {s: 'xy' for s in sites}))

    @pytest.mark.parametrize('pol', ['R', 'L', 'p1', 'p2'])
    def test_circular_site_pols(self, obs_direct, unity_caltable, pol):
        site = _first_sites(obs_direct, 1)[0]
        assert unity_caltable.plot_gains([site], pol=pol, show=False) is not None
        plt.close('all')

    def test_wrong_basis_pol_raises(self, obs_direct, unity_caltable):
        site = _first_sites(obs_direct, 1)[0]
        with pytest.raises(ValueError, match='xscale'):
            unity_caltable.plot_gains([site], pol='X', show=False)
        plt.close('all')

    def test_unknown_pol_raises(self, obs_direct, unity_caltable):
        site = _first_sites(obs_direct, 1)[0]
        with pytest.raises(Exception, match='pol must be'):
            unity_caltable.plot_gains([site], pol='Q', show=False)
        plt.close('all')

    def test_pol_both_labels_each_feed(self, obs_direct, unity_caltable):
        site = _first_sites(obs_direct, 1)[0]
        ax = unity_caltable.plot_gains([site], pol='both', show=False)
        labels = [line.get_label() for line in ax.get_lines()]
        assert f'{site} R' in labels and f'{site} L' in labels
        plt.close('all')

    def test_linear_caltable_plots(self, obs_direct, linear_caltable):
        assert linear_caltable.plot_gains([], show=False) is not None
        assert linear_caltable.plot_gains([], pol='X', show=False) is not None
        ax = eh.caltable.plot_compare_gains(linear_caltable, linear_caltable, obs_direct,
                                            sites=list(linear_caltable.gains),
                                            scan_avg=False, show=False)
        assert ax is not None
        plt.close('all')

    def test_yrange_comes_from_gains_not_times(self, obs_direct):
        """tmins and gmins used to be one list, so times leaked into the y-range."""
        site = _first_sites(obs_direct, 1)[0]
        times = np.array([0.0, 20.0])
        ct = _caltable(obs_direct, {site: _gain_table(times)}, obs_direct.tarr)
        ax = ct.plot_gains([site], yscale='lin', show=False)
        assert ax.get_ylim()[1] < times.max()
        plt.close('all')


def test_caltable_to_gains_on_linear_site(obs_direct):
    from ehtim.modeling.modeling_utils import caltable_to_gains
    site = _first_sites(obs_direct, 1)[0]
    ct = _caltable(obs_direct, {site: _gain_table([0.0, 1.0])},
                   _tarr_with_feeds(obs_direct, {site: 'xy'}))
    np.testing.assert_allclose(caltable_to_gains(ct, [(0.0, site)]), [abs(GAIN_P1) - 1.0])


# ---------------------------------------------------------------------------
# Section 13: D-term tables are copied into the tarr
# ---------------------------------------------------------------------------

def _dterm_table(times, d_p1, d_p2):
    table = np.zeros(len(times), dtype=ehc.DTDTERM)
    table['time'] = times
    table['d_p1'] = d_p1
    table['d_p2'] = d_p2
    return table


class TestDtermMirror:

    def test_one_row_table_is_copied_into_tarr(self, obs_direct):
        site, other = _first_sites(obs_direct, 2)
        tarr_before = obs_direct.tarr.copy()
        ct = _caltable(obs_direct, {site: _gain_table([0.0])}, obs_direct.tarr,
                       dterms={site: _dterm_table([0.0], SPLIT_DR, SPLIT_DL)})
        row = ct.tarr[ct.tkey[site]]
        assert row['d_p1'] == SPLIT_DR
        assert row['d_p2'] == SPLIT_DL
        # sites without a table keep their tarr D-terms, and the caller's tarr is untouched
        assert ct.tarr[ct.tkey[other]]['d_p1'] == obs_direct.tarr[ct.tkey[other]]['d_p1']
        np.testing.assert_array_equal(obs_direct.tarr, tarr_before)

    def test_multi_row_table_reduces_to_median(self, obs_direct):
        # the outlier row moves the mean but not the median of each part
        site = _first_sites(obs_direct, 1)[0]
        ct = _caltable(obs_direct, {site: _gain_table([0.0])}, obs_direct.tarr,
                       dterms={site: _dterm_table(*DTERM_OUTLIER_ROWS)})
        np.testing.assert_allclose(ct.tarr[ct.tkey[site]]['d_p1'], 0.02 + 0.01j)
        np.testing.assert_allclose(ct.tarr[ct.tkey[site]]['d_p2'], 0.01j)

    def test_mean_reduce_method(self, obs_direct):
        site = _first_sites(obs_direct, 1)[0]
        ct = eh.caltable.Caltable(obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
                                  {site: _gain_table([0.0])}, obs_direct.tarr,
                                  dtermdict={site: _dterm_table(*DTERM_OUTLIER_ROWS)},
                                  dterm_reduce_method='mean')
        np.testing.assert_allclose(ct.tarr[ct.tkey[site]]['d_p1'],
                                   np.mean(DTERM_OUTLIER_ROWS[1]))

    def test_unknown_reduce_method_raises(self, obs_direct):
        with pytest.raises(ValueError, match='dterm_reduce_method'):
            eh.caltable.Caltable(obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
                                 {}, obs_direct.tarr, dterm_reduce_method='mode')

    def test_reduce_method_carried_through_transforms(self, obs_direct):
        site = _first_sites(obs_direct, 1)[0]
        times = [obs_direct.data['time'].min(), obs_direct.data['time'].max()]
        ct = eh.caltable.Caltable(obs_direct.ra, obs_direct.dec, obs_direct.rf, obs_direct.bw,
                                  {site: _gain_table(times)}, obs_direct.tarr,
                                  dtermdict={site: _dterm_table(*DTERM_OUTLIER_ROWS)},
                                  dterm_reduce_method='mean', mjd=obs_direct.mjd)
        assert ct.pad_scans().dterm_reduce_method == 'mean'
        assert ct.copy().dterm_reduce_method == 'mean'

    def test_mirror_survives_save_and_load(self, obs_direct, tmp_path):
        site = _first_sites(obs_direct, 1)[0]
        ct = _caltable(obs_direct, {site: _gain_table([0.0])}, obs_direct.tarr,
                       dterms={site: _dterm_table([0.0], SPLIT_DR, SPLIT_DL)})
        eh.caltable.save_caltable(ct, obs_direct, datadir=str(tmp_path), overwrite=True)
        back = eh.caltable.load_caltable(obs_direct, str(tmp_path))
        np.testing.assert_allclose(back.tarr[back.tkey[site]]['d_p1'], SPLIT_DR)

    def test_applycal_allows_tarr_that_differs_only_in_dterms(self, obs_direct):
        site = _first_sites(obs_direct, 1)[0]
        times = [obs_direct.data['time'].min(), obs_direct.data['time'].max()]
        ct = _caltable(obs_direct, {site: _gain_table(times)}, obs_direct.tarr,
                       dterms={site: _dterm_table([0.0], SPLIT_DR, SPLIT_DL)})
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ct.applycal(obs_direct)

    def test_applycal_still_rejects_a_different_array(self, obs_direct, unity_caltable):
        obs = obs_direct.copy()
        obs.tarr = obs.tarr.copy()
        obs.tarr['x'][0] += 1.0
        with pytest.raises(Exception, match='not the same'):
            unity_caltable.applycal(obs)


# ---------------------------------------------------------------------------
# Section 14: applycal works in each array's feed basis
# ---------------------------------------------------------------------------

def _random_site_gains(sites):
    """{site: (g_p1, g_p2)} with random amplitudes and phases."""
    rng = np.random.default_rng(SEED_FEED_BASIS_GAINS)
    return {s: rng.lognormal(0, 0.2, 2) * np.exp(1j * rng.uniform(-np.pi, np.pi, 2))
            for s in sites}


def _scale_caltable(obs, scales, tarr):
    """A caltable holding the given (p1scale, p2scale) for each site, constant in time."""
    times = [obs.data['time'].min() - 1.0, obs.data['time'].max() + 1.0]
    tables = {}
    for site, (s1, s2) in scales.items():
        table = np.zeros(2, dtype=DTCAL)
        table['time'] = times
        table['p1scale'] = s1
        table['p2scale'] = s2
        tables[site] = table
    return _caltable(obs, tables, tarr)


def _apply_row_jones(obs, j1, j2):
    """Apply V -> J1 V J2^H with one Jones matrix per data row, using pol_conventions."""
    out = obs.copy()
    d = out.data
    vis = np.stack([[d['p1p1vis'], d['p1p2vis']],
                    [d['p2p1vis'], d['p2p2vis']]]).transpose(2, 0, 1)
    vis = pol_conventions.apply_jones_to_coherency(vis, j1, j2)
    d['p1p1vis'], d['p1p2vis'] = vis[:, 0, 0], vis[:, 0, 1]
    d['p2p1vis'], d['p2p2vis'] = vis[:, 1, 0], vis[:, 1, 1]
    return out


def _corrupt_with_jones(obs, gains):
    """Apply V -> J1 V J2^H with diagonal gain Jones matrices."""
    j1 = np.array([pol_conventions.jones_matrix(*gains[t]) for t in obs.data['t1']])
    j2 = np.array([pol_conventions.jones_matrix(*gains[t]) for t in obs.data['t2']])
    return _apply_row_jones(obs, j1, j2)


def _linear_obs(obs):
    """obs on an all-'xy' copy of its array, in the linear polrep."""
    out = obs.copy()
    out.tarr = _tarr_with_feeds(obs, {s: 'xy' for s in obs.tarr['site']})
    return out.switch_polrep('lin')


def _mixed_obs(obs, xy_sites):
    """obs's circular data relabelled as mixed, with xy_sites made linear.

    The numbers are not a physical linear-feed observation; gain application
    does not care, it only needs each slot to belong to the right feeds.
    """
    circ = obs.switch_polrep('circ')
    data = np.zeros(len(circ.data), dtype=ehc.DTPOL_MIXED)
    for name in data.dtype.names:
        if name != 'polbasis':
            data[name] = circ.data[name]
    tarr = _tarr_with_feeds(circ, {s: 'xy' for s in xy_sites})
    return eh.obsdata.Obsdata(circ.ra, circ.dec, circ.rf, circ.bw, data, tarr,
                              polrep='mixed', source=circ.source, mjd=circ.mjd,
                              timetype=circ.timetype)


class TestApplycalFeedBasis:

    def test_circular_matches_hand_written_products(self, obs_pol_direct):
        """Each circular slot is scaled by s_i * conj(s_j) for its two feeds."""
        obs = obs_pol_direct.switch_polrep('circ')
        scales = _random_site_gains(obs.tarr['site'])
        out = _scale_caltable(obs, scales, obs.tarr).applycal(obs, interp='nearest')

        d = obs.data
        r1 = np.array([scales[t][0] for t in d['t1']])
        l1 = np.array([scales[t][1] for t in d['t1']])
        r2 = np.array([scales[t][0] for t in d['t2']])
        l2 = np.array([scales[t][1] for t in d['t2']])
        expected = {'rr': r1 * r2.conj(), 'll': l1 * l2.conj(),
                    'rl': r1 * l2.conj(), 'lr': l1 * r2.conj()}
        for pol, scale in expected.items():
            np.testing.assert_allclose(out.data[pol + 'vis'], d[pol + 'vis'] * scale,
                                       rtol=BIT_CLEAN_RTOL, atol=BIT_CLEAN_ATOL)
            np.testing.assert_allclose(out.data[pol + 'sigma'], d[pol + 'sigma'] * np.abs(scale),
                                       rtol=BIT_CLEAN_RTOL, atol=BIT_CLEAN_ATOL)

    def test_linear_undoes_jones_gains(self, obs_pol_direct):
        obs = _linear_obs(obs_pol_direct)
        gains = _random_site_gains(obs.tarr['site'])
        corrupted = _corrupt_with_jones(obs, gains)
        ct = _scale_caltable(obs, {s: 1 / g for s, g in gains.items()}, obs.tarr)

        out = ct.applycal(corrupted, interp='nearest')

        assert out.polrep == 'lin'
        for pol in ('xx', 'yy', 'xy', 'yx'):
            np.testing.assert_allclose(out.data[pol + 'vis'], obs.data[pol + 'vis'],
                                       rtol=JONES_RTOL, atol=BIT_CLEAN_ATOL)

    def test_mixed_undoes_jones_gains(self, obs_pol_direct):
        obs = _mixed_obs(obs_pol_direct, _first_sites(obs_pol_direct, 2))
        gains = _random_site_gains(obs.tarr['site'])
        corrupted = _corrupt_with_jones(obs, gains)
        ct = _scale_caltable(obs, {s: 1 / g for s, g in gains.items()}, obs.tarr)

        out = ct.applycal(corrupted, interp='nearest')

        assert out.polrep == 'mixed'
        assert {'rlxy', 'xyrl'} & set(out.data['polbasis'])  # has rl-xy baselines
        for slot in ('p1p1', 'p2p2', 'p1p2', 'p2p1'):
            np.testing.assert_allclose(out.data[slot + 'vis'], obs.data[slot + 'vis'],
                                       rtol=JONES_RTOL, atol=BIT_CLEAN_ATOL)

    def test_stokes_on_linear_array_is_calibrated_in_lin(self, obs_pol_direct):
        """X/Y gains differ, so going through circ instead would not recover the truth."""
        obs = _linear_obs(obs_pol_direct)
        gains = _random_site_gains(obs.tarr['site'])
        corrupted = _corrupt_with_jones(obs, gains).switch_polrep('stokes')
        ct = _scale_caltable(obs, {s: 1 / g for s, g in gains.items()}, obs.tarr)

        out = ct.applycal(corrupted, interp='nearest')

        assert out.polrep == 'stokes'
        truth = obs.switch_polrep('stokes')
        for f in ('vis', 'qvis', 'uvis', 'vvis'):
            np.testing.assert_allclose(out.data[f], truth.data[f],
                                       rtol=JONES_RTOL, atol=BIT_CLEAN_ATOL)

    def test_circ_data_on_linear_array_is_calibrated_in_lin(self, obs_pol_direct):
        """Circular data from linear feeds is calibrated with its X/Y gains, in lin."""
        obs = _linear_obs(obs_pol_direct)
        gains = _random_site_gains(obs.tarr['site'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # circ data on an all-'xy' tarr warns
            corrupted = _corrupt_with_jones(obs, gains).switch_polrep('circ')
            truth = obs.switch_polrep('circ')
        ct = _scale_caltable(obs, {s: 1 / g for s, g in gains.items()}, obs.tarr)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = ct.applycal(corrupted, interp='nearest')

        assert out.polrep == 'circ'
        for pol in ('rr', 'll', 'rl', 'lr'):
            np.testing.assert_allclose(out.data[pol + 'vis'], truth.data[pol + 'vis'],
                                       rtol=JONES_RTOL, atol=BIT_CLEAN_ATOL)

    def test_calibration_flags_pass_through(self, obs_direct, unity_caltable):
        obs = obs_direct.copy()
        flags = ('ampcal', 'phasecal', 'opacitycal', 'dcal', 'frcal')
        for flag in flags:
            setattr(obs, flag, not getattr(obs_direct, flag))
        out = unity_caltable.applycal(obs, interp='nearest')
        for flag in flags:
            assert getattr(out, flag) == getattr(obs, flag), flag

    @pytest.mark.parametrize('polrep', ['circ', 'stokes', 'lin'])
    def test_non_mixed_data_on_mixed_array_raises(self, obs_pol_direct, polrep):
        """The error names the linear station that makes the array mixed."""
        linear_site = _first_sites(obs_pol_direct, 1)[0]
        obs = _mixed_obs(obs_pol_direct, [linear_site])
        ct = _scale_caltable(obs, {}, obs.tarr)
        obs_other = obs_pol_direct.switch_polrep(polrep)
        obs_other.tarr = obs.tarr
        with pytest.raises(ValueError, match=f"mixed-feed.*{linear_site}"):
            ct.applycal(obs_other)


class TestApplycalFrcalWarning:
    """Unequal X/Y gains on frcal=True linear data only approximate the corruption."""

    @staticmethod
    def _applycal(obs, scales, **kwargs):
        ct = _scale_caltable(obs, scales, obs.tarr)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ct.applycal(obs, interp='nearest', **kwargs)
        return [str(w.message) for w in caught if 'frcal' in str(w.message)]

    @pytest.mark.parametrize('array', ['linear', 'mixed'])
    def test_warns_naming_linear_sites(self, obs_pol_direct, array):
        if array == 'linear':
            obs = _linear_obs(obs_pol_direct)
            linear = list(obs.tarr['site'])
        else:
            linear = _first_sites(obs_pol_direct, 2)
            obs = _mixed_obs(obs_pol_direct, linear)
        obs.frcal = True
        messages = self._applycal(obs, _random_site_gains(obs.tarr['site']))
        assert len(messages) == 1
        for site in linear:
            assert site in messages[0]
        circular = set(obs.tarr['site']) - set(linear)
        assert not any(site in messages[0] for site in circular)

    def test_silent_when_frcal_false(self, obs_pol_direct):
        obs = _linear_obs(obs_pol_direct)
        obs.frcal = False
        assert not self._applycal(obs, _random_site_gains(obs.tarr['site']))

    def test_silent_with_equal_gains(self, obs_pol_direct):
        obs = _linear_obs(obs_pol_direct)
        obs.frcal = True
        gains = _random_site_gains(obs.tarr['site'])
        assert not self._applycal(obs, {s: (g[0], g[0]) for s, g in gains.items()})

    def test_silent_with_force_singlepol(self, obs_pol_direct):
        obs = _linear_obs(obs_pol_direct)
        obs.frcal = True
        assert not self._applycal(obs, _random_site_gains(obs.tarr['site']),
                                  force_singlepol='X')

    def test_silent_on_circular_array(self, obs_pol_direct):
        obs = obs_pol_direct.switch_polrep('circ')
        obs.frcal = True
        assert not self._applycal(obs, _random_site_gains(obs.tarr['site']))


class TestApplycalForceSinglepol:

    @pytest.mark.parametrize('hand, generic', [('R', 'p1'), ('L', 'p2')])
    def test_circular_hand_names(self, obs_pol_direct, hand, generic):
        obs = obs_pol_direct.switch_polrep('circ')
        ct = _scale_caltable(obs, _random_site_gains(obs.tarr['site']), obs.tarr)
        a = ct.applycal(obs, interp='nearest', force_singlepol=hand)
        b = ct.applycal(obs, interp='nearest', force_singlepol=generic)
        _assert_same_calibration(a, b)

    @pytest.mark.parametrize('hand, generic', [('X', 'p1'), ('Y', 'p2')])
    def test_linear_hand_names(self, obs_pol_direct, hand, generic):
        obs = _linear_obs(obs_pol_direct)
        ct = _scale_caltable(obs, _random_site_gains(obs.tarr['site']), obs.tarr)
        a = ct.applycal(obs, interp='nearest', force_singlepol=hand)
        b = ct.applycal(obs, interp='nearest', force_singlepol=generic)
        _assert_same_calibration(a, b)

    @pytest.mark.parametrize('array', ['linear', 'mixed'])
    @pytest.mark.parametrize('pol, feed', [('p1', 0), ('p2', 1)])
    def test_uses_one_feed_gain_for_both(self, obs_pol_direct, array, pol, feed):
        if array == 'linear':
            obs = _linear_obs(obs_pol_direct)
        else:
            obs = _mixed_obs(obs_pol_direct, _first_sites(obs_pol_direct, 2))
        scales = _random_site_gains(obs.tarr['site'])
        ct = _scale_caltable(obs, scales, obs.tarr)
        ct_one = _scale_caltable(obs, {s: (g[feed], g[feed]) for s, g in scales.items()},
                                 obs.tarr)
        _assert_same_calibration(ct.applycal(obs, interp='nearest', force_singlepol=pol),
                                 ct_one.applycal(obs, interp='nearest'))

    @pytest.mark.parametrize('pol', ['R', 'L'])
    def test_circular_name_on_linear_array_raises(self, obs_pol_direct, pol):
        obs = _linear_obs(obs_pol_direct)
        with pytest.raises(ValueError, match='feed_types'):
            _scale_caltable(obs, {}, obs.tarr).applycal(obs, force_singlepol=pol)

    def test_unknown_value_raises(self, obs_direct, unity_caltable):
        with pytest.raises(ValueError, match='force_singlepol must be'):
            unity_caltable.applycal(obs_direct, force_singlepol='Q')


# ---------------------------------------------------------------------------
# Section 15: applycal(apply_dterms=True) removes the leakage
# ---------------------------------------------------------------------------

def _random_site_dterms(sites, seed=SEED_DTERMS):
    """{site: (d_p1, d_p2)} with complex D-terms of a few percent."""
    rng = np.random.default_rng(seed)
    return {s: DTERM_SCALE * (rng.normal(size=2) + 1j * rng.normal(size=2)) for s in sites}


def _with_dterms(obs, dterms, frcal):
    """Copy of obs with the given D-terms in its tarr, flagged dcal=False."""
    out = obs.copy()
    out.tarr = obs.tarr.copy()
    for site, (d1, d2) in dterms.items():
        out.tarr['d_p1'][out.tarr['site'] == site] = d1
        out.tarr['d_p2'][out.tarr['site'] == site] = d2
    out.dcal = False
    out.frcal = frcal
    return out


def _leak(obs, frcal):
    """obs with its tarr leakage, and field rotation if frcal is False, applied by the simulator."""
    out = obs.copy()
    out.data = simobs.add_jones_and_noise(obs, add_th_noise=False, dcal=False, frcal=frcal,
                                          dterm_offset=0, verbose=False)
    return out


def _dterm_caltable(obs, scales, dterms):
    """_scale_caltable plus a one-row D-term table for each site."""
    gains = _scale_caltable(obs, scales, obs.tarr).gains
    tables = {s: _dterm_table([0.0], d1, d2) for s, (d1, d2) in dterms.items()}
    return _caltable(obs, gains, obs.tarr, tables)


def _sorted(data):
    return data[np.lexsort((data['t2'], data['t1'], data['time']))]


def _assert_vis_close(data, expected):
    data, expected = _sorted(data), _sorted(expected)
    for slot in ('p1p1', 'p2p2', 'p1p2', 'p2p1'):
        np.testing.assert_allclose(data[slot + 'vis'], expected[slot + 'vis'],
                                   rtol=JONES_RTOL, atol=JONES_ATOL)


def _test_obs(obs_pol_direct, array):
    if array == 'circular':
        return obs_pol_direct.switch_polrep('circ')
    if array == 'linear':
        return _linear_obs(obs_pol_direct)
    # linear LMT and SMA sit on either side of baselines, so all four feed pairs occur
    obs = _mixed_obs(obs_pol_direct, MIXED_XY_SITES)
    feed = dict(zip(obs.tarr['site'], obs.tarr['feed_type']))
    pairs = {feed[a] + feed[b] for a, b in zip(obs.data['t1'], obs.data['t2'])}
    assert pairs == {'rlrl', 'rlxy', 'xyrl', 'xyxy'}
    return obs


class TestApplycalDterms:
    """apply_dterms=True removes J = G(I+D) at each station."""

    @pytest.mark.parametrize('frcal', [True, False])
    def test_matches_apply_jones_inverse(self, obs_pol_direct, frcal):
        """applycal and the simulator's inverse remove the same leakage."""
        obs = obs_pol_direct.switch_polrep('circ')
        dterms = _random_site_dterms(obs.tarr['site'])
        leaked = _leak(_with_dterms(obs, dterms, frcal), frcal)
        unit = {s: (1.0, 1.0) for s in obs.tarr['site']}

        out = _dterm_caltable(leaked, unit, dterms).applycal(leaked, apply_dterms=True)
        expected = simobs.apply_jones_inverse(leaked, dcal=False, frcal=frcal, verbose=False)
        if not frcal:  # the reference also removes the field rotation
            out.data = simobs.apply_jones_inverse(out, dcal=True, frcal=False, verbose=False)
        _assert_vis_close(out.data, expected)

    @pytest.mark.parametrize('array, frcal', [('circular', True), ('circular', False),
                                              ('linear', False), ('mixed', False)])
    def test_recovers_truth_under_gains(self, obs_pol_direct, array, frcal):
        truth = _test_obs(obs_pol_direct, array)
        dterms = _random_site_dterms(truth.tarr['site'])
        truth = _with_dterms(truth, dterms, frcal)
        gains = _random_site_gains(truth.tarr['site'])
        corrupted = _corrupt_with_jones(_leak(truth, frcal), gains)

        scales = {s: (1 / g1, 1 / g2) for s, (g1, g2) in gains.items()}
        out = _dterm_caltable(corrupted, scales, dterms).applycal(
            corrupted, interp='nearest', apply_dterms=True)
        if not frcal:
            out.data = simobs.apply_jones_inverse(out, dcal=True, frcal=False, verbose=False)
        _assert_vis_close(out.data, truth.data)

    def test_one_row_by_hand(self, obs_pol_direct):
        """One output row against the inverse Jones written out slot by slot."""
        obs = _with_dterms(obs_pol_direct.switch_polrep('circ'), {}, frcal=False)
        dterms = _random_site_dterms(obs.tarr['site'])
        gains = _random_site_gains(obs.tarr['site'])
        out = _dterm_caltable(obs, gains, dterms).applycal(obs, interp='nearest',
                                                           apply_dterms=True)

        row = _sorted(obs.data)[0]
        out_row = _sorted(out.data)[0]
        a1, a2 = (np.linalg.inv(pol_conventions.jones_matrix(1 / gains[t][0], 1 / gains[t][1],
                                                             *dterms[t]))
                  for t in (row['t1'], row['t2']))
        slots = [['p1p1', 'p1p2'], ['p2p1', 'p2p2']]
        for i in range(2):
            for j in range(2):
                vis = sum(a1[i, k] * row[slots[k][m] + 'vis'] * np.conj(a2[j, m])
                          for k in range(2) for m in range(2))
                var = sum(abs(a1[i, k])**2 * row[slots[k][m] + 'sigma']**2 * abs(a2[j, m])**2
                          for k in range(2) for m in range(2))
                np.testing.assert_allclose(out_row[slots[i][j] + 'vis'], vis, rtol=JONES_RTOL)
                np.testing.assert_allclose(out_row[slots[i][j] + 'sigma'], np.sqrt(var),
                                           rtol=JONES_RTOL)

    @pytest.mark.parametrize('array', ['circular', 'linear', 'mixed'])
    def test_zero_dterms_match_gains_only(self, obs_pol_direct, array):
        obs = _with_dterms(_test_obs(obs_pol_direct, array), {}, frcal=False)
        ct = _scale_caltable(obs, _random_site_gains(obs.tarr['site']), obs.tarr)
        gains_only = _sorted(ct.applycal(obs, interp='nearest').data)
        full = _sorted(ct.applycal(obs, interp='nearest', apply_dterms=True).data)
        for slot in ('p1p1', 'p2p2', 'p1p2', 'p2p1'):
            for field in ('vis', 'sigma'):
                np.testing.assert_allclose(full[slot + field], gains_only[slot + field],
                                           rtol=BIT_CLEAN_RTOL, atol=BIT_CLEAN_ATOL)

    def test_interpolates_time_varying_table(self, obs_pol_direct):
        """D-terms linear in time, sampled at the two ends of the track."""
        obs = _with_dterms(obs_pol_direct.switch_polrep('circ'), {}, frcal=False)
        sites = obs.tarr['site']
        d0 = _random_site_dterms(sites)
        d1 = _random_site_dterms(sites, seed=SEED_DTERMS + 1)
        t0, t1 = obs.data['time'].min(), obs.data['time'].max()

        def dterms_at(site, t):
            return d0[site] + (t - t0) / (t1 - t0) * (d1[site] - d0[site])

        d = obs.data
        j1, j2 = (np.array([pol_conventions.jones_matrix(1, 1, *dterms_at(s, t))
                            for s, t in zip(d[key], d['time'])]) for key in ('t1', 't2'))
        corrupted = _apply_row_jones(obs, j1, j2)

        unit = {s: (1.0, 1.0) for s in sites}
        tables = {s: _dterm_table([t0, t1], *zip(d0[s], d1[s])) for s in sites}
        ct = _caltable(obs, _scale_caltable(obs, unit, obs.tarr).gains, obs.tarr, tables)
        _assert_vis_close(ct.applycal(corrupted, apply_dterms=True).data, obs.data)

    def test_one_row_table_holds_over_whole_track(self, obs_pol_direct):
        """A one-row table far from the data still applies everywhere, with no NaNs."""
        obs = _with_dterms(obs_pol_direct.switch_polrep('circ'), {}, frcal=False)
        dterms = _random_site_dterms(obs.tarr['site'])
        unit = {s: (1.0, 1.0) for s in obs.tarr['site']}
        gains = _scale_caltable(obs, unit, obs.tarr).gains
        far = {s: _dterm_table([-100.0], *d) for s, d in dterms.items()}

        out = _caltable(obs, gains, obs.tarr, far).applycal(obs, apply_dterms=True)
        near = _dterm_caltable(obs, unit, dterms).applycal(obs, apply_dterms=True)
        assert not np.any(np.isnan(out.data['p1p1vis']))
        np.testing.assert_array_equal(_sorted(out.data), _sorted(near.data))

    @pytest.mark.parametrize('extrapolate', [None, True])
    def test_multi_row_table_holds_end_values(self, obs_pol_direct, extrapolate):
        """Outside a table that covers only the middle of the track, its end rows apply."""
        obs = _with_dterms(obs_pol_direct.switch_polrep('circ'), {}, frcal=False)
        sites = obs.tarr['site']
        d0 = _random_site_dterms(sites)
        d1 = _random_site_dterms(sites, seed=SEED_DTERMS + 1)
        t0, t1 = obs.data['time'].min(), obs.data['time'].max()
        ta, tb = t0 + 0.3 * (t1 - t0), t0 + 0.7 * (t1 - t0)
        unit = {s: (1.0, 1.0) for s in sites}
        tables = {s: _dterm_table([ta, tb], *zip(d0[s], d1[s])) for s in sites}
        ct = _caltable(obs, _scale_caltable(obs, unit, obs.tarr).gains, obs.tarr, tables)

        out = _sorted(ct.applycal(obs, extrapolate=extrapolate, apply_dterms=True).data)
        assert not np.any(np.isnan(out['p1p1vis']))
        for dterms, side in ((d0, out['time'] < ta), (d1, out['time'] > tb)):
            assert np.any(side)
            held = _sorted(_dterm_caltable(obs, unit, dterms).applycal(
                obs, apply_dterms=True).data)
            _assert_vis_close(out[side], held[side])

    def test_site_without_table_uses_tarr(self, obs_pol_direct):
        obs = obs_pol_direct.switch_polrep('circ')
        dterms = _random_site_dterms(obs.tarr['site'])
        obs = _with_dterms(obs, dterms, frcal=False)
        unit = {s: (1.0, 1.0) for s in obs.tarr['site']}

        from_tarr = _scale_caltable(obs, unit, obs.tarr).applycal(obs, apply_dterms=True)
        from_tables = _dterm_caltable(obs, unit, dterms).applycal(obs, apply_dterms=True)
        np.testing.assert_array_equal(_sorted(from_tarr.data), _sorted(from_tables.data))

    @pytest.mark.parametrize('array, frcal', [('circular', True), ('linear', False)])
    def test_stokes_input_matches_feed_basis(self, obs_pol_direct, array, frcal):
        obs = _test_obs(obs_pol_direct, array)
        dterms = _random_site_dterms(obs.tarr['site'])
        leaked = _leak(_with_dterms(obs, dterms, frcal), frcal)
        ct = _dterm_caltable(leaked, {s: (1.0, 1.0) for s in obs.tarr['site']}, dterms)

        from_basis = ct.applycal(leaked, apply_dterms=True)
        from_stokes = ct.applycal(leaked.switch_polrep('stokes'), apply_dterms=True)
        assert from_stokes.polrep == 'stokes'
        _assert_vis_close(from_stokes.switch_polrep(obs.polrep).data, from_basis.data)

    @pytest.mark.parametrize('apply_dterms, dcal_in, dcal_out',
                             [(False, False, False), (False, True, True), (True, False, True)])
    def test_output_dcal(self, obs_pol_direct, apply_dterms, dcal_in, dcal_out):
        obs = _with_dterms(obs_pol_direct.switch_polrep('circ'), {}, frcal=True)
        obs.dcal = dcal_in
        ct = _scale_caltable(obs, {s: (1.0, 1.0) for s in obs.tarr['site']}, obs.tarr)
        assert ct.applycal(obs, apply_dterms=apply_dterms).dcal is dcal_out

    def test_raises_when_dcal_already_true(self, obs_pol_direct):
        obs = obs_pol_direct.switch_polrep('circ')
        assert obs.dcal
        ct = _scale_caltable(obs, {}, obs.tarr)
        with pytest.raises(ValueError, match='set obs.dcal = False'):
            ct.applycal(obs, apply_dterms=True)

    @pytest.mark.parametrize('array', ['linear', 'mixed'])
    def test_frcal_on_linear_feeds_raises(self, obs_pol_direct, array):
        obs = _with_dterms(_test_obs(obs_pol_direct, array), {}, frcal=True)
        ct = _scale_caltable(obs, {}, obs.tarr)
        with pytest.raises(NotImplementedError, match='applycal: .*circular feeds'):
            ct.applycal(obs, apply_dterms=True)

    def test_no_leakage_warning_when_applied(self, obs_pol_direct):
        obs = _with_dterms(obs_pol_direct.switch_polrep('circ'), {}, frcal=False)
        dterms = _random_site_dterms(obs.tarr['site'])
        ct = _dterm_caltable(obs, {s: (1.0, 1.0) for s in obs.tarr['site']}, dterms)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ct.applycal(obs, apply_dterms=True)
        assert not [w for w in caught if 'apply_dterms is False' in str(w.message)]


SLOTS = ('p1p1', 'p1p2', 'p2p1', 'p2p2')


class TestApplycalMissingSlots:
    """apply_dterms=True treats missing values as zero and drops only what needed them."""

    @staticmethod
    def _apply(obs):
        ct = _dterm_caltable(obs, {s: (1.0, 1.0) for s in obs.tarr['site']},
                             _random_site_dterms(obs.tarr['site']))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            out = ct.applycal(obs, apply_dterms=True)
        messages = [str(w.message) for w in caught if 'correlations missing' in str(w.message)]
        return _sorted(out.data), messages

    @staticmethod
    def _with_slots(obs, rows, slots, value, sigma):
        out = obs.copy()
        data = _sorted(obs.data).copy()
        for slot in slots:
            data[slot + 'vis'][rows] = value
            data[slot + 'sigma'][rows] = sigma
        out.data = data
        return out

    @pytest.mark.parametrize('array, pair, missing, kept', [
        ('circular', 'rlrl', ('p1p2', 'p2p1'), ('p1p1', 'p2p2')),  # no cross-hands
        ('circular', 'rlrl', ('p1p2',), ('p1p1', 'p2p1', 'p2p2')),
        ('circular', 'rlrl', ('p1p1',), ('p2p2',)),  # RL and LR need RR
        ('mixed', 'xyxy', ('p1p2',), ('p1p1', 'p2p1', 'p2p2')),
        ('mixed', 'rlxy', ('p1p2',), ('p2p1',)),  # RX and LY need RY
        ('mixed', 'xyrl', ('p1p1',), ('p2p2',)),
    ])
    def test_missing_values_count_as_zero(self, obs_pol_direct, array, pair, missing, kept):
        obs = _with_dterms(_test_obs(obs_pol_direct, array), {}, frcal=False)
        data = _sorted(obs.data)
        feed = dict(zip(obs.tarr['site'], obs.tarr['feed_type']))
        rows = np.array([feed[a] + feed[b] == pair for a, b in zip(data['t1'], data['t2'])])
        assert np.any(rows)

        out, _ = self._apply(self._with_slots(obs, rows, missing, np.nan, np.nan))
        zeroed, _ = self._apply(self._with_slots(obs, rows, missing, 0.0, 0.0))
        for slot in SLOTS:
            for field in ('vis', 'sigma'):
                got, expected = out[slot + field], zeroed[slot + field]
                if slot in kept:
                    np.testing.assert_allclose(got, expected, rtol=BIT_CLEAN_RTOL,
                                               atol=BIT_CLEAN_ATOL)
                else:
                    assert np.all(np.isnan(got[rows]))
                    np.testing.assert_allclose(got[~rows], expected[~rows],
                                               rtol=BIT_CLEAN_RTOL, atol=BIT_CLEAN_ATOL)

    @pytest.mark.parametrize('nan_vis, nan_sigma', [(np.nan, np.nan), (1.0, np.nan)])
    def test_warns_with_counts(self, obs_pol_direct, nan_vis, nan_sigma):
        """A value is missing if its vis or its sigma is NaN."""
        obs = _with_dterms(obs_pol_direct.switch_polrep('circ'), {}, frcal=False)
        n = len(obs.data)
        obs = self._with_slots(obs, np.arange(n) < 5, ('p1p1',), nan_vis, nan_sigma)
        # fully missing rows are not counted: nothing in them is lost
        obs = self._with_slots(obs, (np.arange(n) >= 5) & (np.arange(n) < 8), SLOTS,
                               np.nan, np.nan)

        _, messages = self._apply(obs)
        assert len(messages) == 1
        assert f'5 of {n} rows' in messages[0]
        assert '10 values' in messages[0]  # RL and LR in each of the 5 rows

    def test_silent_without_missing_values(self, obs_pol_direct):
        obs = _with_dterms(obs_pol_direct.switch_polrep('circ'), {}, frcal=False)
        assert self._apply(obs)[1] == []


class TestApplycalIgnoredTarrDterms:
    """apply_dterms=True warns when the obs tarr holds other D-terms than the cal table's."""

    @staticmethod
    def _ignored_warnings(obs, ct):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ct.applycal(obs, apply_dterms=True)
        return [str(w.message) for w in caught if 'are ignored' in str(w.message)]

    def test_warns_naming_sites_that_differ(self, obs_pol_direct):
        obs = obs_pol_direct.switch_polrep('circ')
        sites = list(obs.tarr['site'])
        table_dterms = _random_site_dterms(sites)
        obs_dterms = _random_site_dterms(sites[:2], seed=SEED_DTERMS + 1)
        obs = _with_dterms(obs, obs_dterms, frcal=False)
        ct = _dterm_caltable(obs, {s: (1.0, 1.0) for s in sites}, table_dterms)

        messages = self._ignored_warnings(obs, ct)
        assert len(messages) == 1
        assert ', '.join(sorted(sites[:2])) in messages[0]

    @pytest.mark.parametrize('obs_has_dterms', [False, True])
    def test_silent_when_zero_or_equal(self, obs_pol_direct, obs_has_dterms):
        obs = obs_pol_direct.switch_polrep('circ')
        dterms = _random_site_dterms(obs.tarr['site'])
        obs = _with_dterms(obs, dterms if obs_has_dterms else {}, frcal=False)
        ct = _dterm_caltable(obs, {s: (1.0, 1.0) for s in obs.tarr['site']}, dterms)
        assert self._ignored_warnings(obs, ct) == []
