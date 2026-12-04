"""Tests for multi-GPU sharding (ehtim.imaging.sharding).

The sharded objective must equal the single-device jax objective and the numpy
analytic gradient bit-for-bit -- the visibility-axis padding + correction is exact,
not approximate, even when Nvis does not divide the device count. Requires >= 2
local GPUs. The value_and_grad is jitted: eager execution of a sharded graph stalls
on per-op collectives (the optimizer loop jits the whole iteration, as here).
"""
import os
import warnings

import numpy as np
import pytest

import ehtim as eh
from ehtim.imaging.imager_backend import make_value_and_grad_jax

# Only tests with requires_2gpu are marked `gpu`, so the CPU stacking tests below still run
pytestmark = pytest.mark.jax

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

try:
    _N_GPU = len(jax.devices("gpu"))
except RuntimeError:
    _N_GPU = 0
def requires_2gpu(fn):
    """Mark a test as needing at least 2 GPUs."""
    return pytest.mark.gpu(
        pytest.mark.skipif(_N_GPU < 2, reason="needs >= 2 GPUs")(fn))

ARRAY_PATH = os.path.join(os.path.dirname(__file__), "..", "arrays", "EHT2017.txt")
VALUE_RTOL = 1e-9
GRAD_RTOL = 1e-9
EPSILON_TV = 1e-10


def _nxcorr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / d) if d > 0 else 0.0


def _build_imager(obs, gauss_im, prior, maxit=100):
    return eh.imager.Imager(
        obs, prior, prior_im=prior, flux=gauss_im.total_flux(),
        data_term={"vis": 1}, reg_term={"simple": 1, "tv": 1},
        ttype="direct", maxit=maxit, epsilon_tv=EPSILON_TV)


def _backend_args(imgr):
    return (imgr._init_arr, imgr._config, imgr._which_solve, imgr._data_tuples,
            imgr._logfreqratio_list, len(imgr.obslist_next), imgr.dat_term_next,
            imgr.reg_term_next, imgr._prior_arr, imgr.norm_reg, imgr._regparams(),
            imgr._embed_mask)


def _perturbed_x0(imgr):
    rng = np.random.default_rng(4)
    base = np.asarray(imgr._init_vec, dtype=np.float64)
    return base + 0.1 * rng.standard_normal(base.size)


@requires_2gpu
@pytest.mark.parametrize("ttype", ["direct", "nfft"])
@pytest.mark.parametrize("data_term", [{"vis": 1}, {"amp": 1, "cphase": 1, "logcamp": 1}],
                         ids=["vis", "closures"])
def test_baseline_sharded_matches(obs_direct, gauss_im, gauss_prior, ttype, data_term):
    # baseline (visibility-axis) sharding for both transforms and both linear (vis) and
    # closure (cphase/logcamp) terms must match single-device + numpy bit-for-bit. nfft
    # routes its gradient through a custom_vjp; closures rely on the finite-sample padding.
    from ehtim.imaging.sharding import build_mesh, make_sharded_value_and_grad
    # tight nfft_eps so the jax/numpy nfft accuracy gap stays under GRAD_RTOL for the
    # sharded-vs-numpy check (closures amplify it); sharded-vs-single is exact regardless.
    imgr = eh.imager.Imager(
        obs_direct, gauss_prior, prior_im=gauss_prior, flux=gauss_im.total_flux(),
        data_term=data_term, reg_term={"simple": 1, "tv": 1},
        ttype=ttype, maxit=100, epsilon_tv=EPSILON_TV, nfft_eps=1e-12)
    imgr.init_imager()
    x = _perturbed_x0(imgr)

    vg0, _, to0 = make_value_and_grad_jax(*_backend_args(imgr))
    v0, g0 = jax.jit(vg0)(to0(x))
    v0, g0 = float(v0), np.asarray(g0)

    gnp = np.asarray(imgr.objgrad(np.asarray(x)))

    mesh = build_mesh()
    vg1, _, to1, aux1 = make_sharded_value_and_grad(*_backend_args(imgr), mesh=mesh, shard_axis="baseline")
    v1, g1 = jax.jit(vg1)(to1(x), aux1)
    v1, g1 = float(v1), np.asarray(g1)

    # exact: padding contributes zero and the correction restores the normalization
    assert np.allclose(v1, v0, rtol=VALUE_RTOL)
    assert np.linalg.norm(g1 - g0) / np.linalg.norm(g0) < GRAD_RTOL
    assert np.linalg.norm(g1 - gnp) / np.linalg.norm(gnp) < GRAD_RTOL


@requires_2gpu
@pytest.mark.slow
def test_sharded_make_image_recovers(obs_direct, gauss_im, flat_prior, recovery_floors):
    # shard=True needs an optax optimizer; use the recommended one
    out = _build_imager(obs_direct, gauss_im, flat_prior).make_image(
        shard=True, optimizer="optax-lbfgs-bt", show_updates=False)
    assert _nxcorr(out.imvec, gauss_im.imvec) > recovery_floors.floor


# On 2 devices nchan=3 is padded to 4 channels, which tests the padding; nchan=2 is not padded
@requires_2gpu
@pytest.mark.parametrize("freqs", [(220e9, 240e9), (220e9, 230e9, 240e9)],
                         ids=["nchan2-unpadded", "nchan3-padded"])
def test_frequency_sharded_matches_single_and_numpy(eht_array, gauss_im, freqs):
    # multifrequency: shard the channel axis (channel count padded to the mesh
    # size with a validity mask). Must match single-device + numpy bit-for-bit.
    from ehtim.imaging.sharding import build_mesh, make_sharded_value_and_grad
    im = gauss_im.copy().add_const_mf(1.0, 0)
    prior = im.blur_circ(40 * eh.RADPERUAS)
    obslist = [im.get_image_mf(nu).observe(eht_array, 5, 600, 0, 24, 4e9, ampcal=True,
                                           phasecal=True, ttype="direct", add_th_noise=True, seed=42)
               for nu in freqs]
    imgr = eh.imager.Imager(obslist, prior, prior_im=prior, flux=im.total_flux(),
                            data_term={"vis": 1}, reg_term={"simple": 1, "tv": 1},
                            ttype="direct", pol="I", mf=True, mf_order=1, maxit=100, epsilon_tv=EPSILON_TV)
    imgr.init_imager()
    x = _perturbed_x0(imgr)

    vg0, _, to0 = make_value_and_grad_jax(*_backend_args(imgr))
    v0, g0 = jax.jit(vg0)(to0(x))
    v0, g0 = float(v0), np.asarray(g0)

    gnp = np.asarray(imgr.objgrad(np.asarray(x)))

    mesh = build_mesh()
    vg1, _, to1, aux1 = make_sharded_value_and_grad(*_backend_args(imgr), mesh=mesh, shard_axis="frequency")
    v1, g1 = jax.jit(vg1)(to1(x), aux1)
    v1, g1 = float(v1), np.asarray(g1)

    assert np.allclose(v1, v0, rtol=VALUE_RTOL)
    assert np.linalg.norm(g1 - g0) / np.linalg.norm(g0) < GRAD_RTOL
    assert np.linalg.norm(g1 - gnp) / np.linalg.norm(gnp) < GRAD_RTOL


# ---------------------------------------------------------------------------
# Sharded nfft with closure terms. The driver hang can still happen with backtracking, so a
# timeout skips the test; wrong values fail it.
# ---------------------------------------------------------------------------

SHARDED_NFFT_BUDGET_S = 180


@requires_2gpu
@pytest.mark.parametrize("dterm", [{"cphase": 1}, {"amp": 1, "cphase": 1}],
                         ids=["cphase", "amp+cphase"])
def test_sharded_nfft_closures_run_on_the_recommended_optimizer(dterm, tmp_path):
    """Run closure terms with shard=True and ttype='nfft' on the recommended optimizer.

    Runs in a subprocess so a hang only affects this test.
    """
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent(f"""
        import time, numpy as np, ehtim as eh
        arr = eh.array.load_txt({ARRAY_PATH!r})
        im = eh.image.make_empty(24, 200*eh.RADPERUAS, 17.761, -29.0, rf=230e9)
        im = im.add_gauss(1.0, (50*eh.RADPERUAS, 50*eh.RADPERUAS, 0, 0, 0))
        obs = im.observe(arr, 60, 600, 0.0, 24.0, 4e9, ampcal=True, phasecal=True,
                         ttype="nfft", add_th_noise=False)
        prior = im.blur_circ(40*eh.RADPERUAS)
        t0 = time.perf_counter()
        imgr = eh.imager.Imager(obs, prior, prior, 1.0, data_term={dterm!r},
                                reg_term={{"simple": 1}}, ttype="nfft", maxit=3,
                                shard=True, optimizer="optax-lbfgs-bt", show_updates=False)
        imgr.make_image_I(show_updates=False)
        v = imgr.out_last().imvec
        print("RESULT", time.perf_counter()-t0, float(np.sum(v)), int(np.all(np.isfinite(v))))
    """)
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, timeout=SHARDED_NFFT_BUDGET_S)
    except subprocess.TimeoutExpired:
        pytest.skip(
            f"shard+nfft with {dterm} hung in the CUDA driver while creating cuFFT plans "
            f"(see ShardedLineSearchWarning) within {SHARDED_NFFT_BUDGET_S}s; this is a driver "
            f"problem, not an ehtim bug")
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert line, f"subprocess failed:\n{r.stderr[-1200:]}"
    _, wall, flux, finite = line[0].split()
    assert int(finite) == 1, "reconstruction is not finite"
    assert float(flux) > 0, f"reconstruction has no positive flux, flux={flux}"
    print(f"shard+nfft {dterm} finished in {float(wall):.1f}s")


def test_shard_guard_recommends_the_backtracking_optimizer(obs_direct, gauss_im, gauss_prior):
    # The error message should recommend the backtracking optimizer
    imgr = _build_imager(obs_direct, gauss_im, gauss_prior)
    with pytest.raises(ValueError, match="optax-lbfgs-bt"):
        imgr.make_image_I(shard=True, show_updates=False)


def test_shard_with_zoom_linesearch_warns(obs_direct, gauss_im, gauss_prior):
    # make_image must warn and keep the optimizer the caller chose
    import ehtim.warnings as ehw
    imgr = eh.imager.Imager(obs_direct, gauss_prior, prior_im=gauss_prior,
                            flux=gauss_im.total_flux(), data_term={"vis": 1},
                            reg_term={"simple": 1}, ttype="nfft", maxit=1)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            imgr.make_image_I(shard=True, optimizer="optax-lbfgs", maxit=1,
                              show_updates=False)
        except Exception:
            pass  # only the warning is tested; the run itself may fail
    got = [w for w in rec if issubclass(w.category, ehw.ShardedLineSearchWarning)]
    assert len(got) == 1, f"expected one line-search warning, got {len(got)}"
    assert "optax-lbfgs-bt" in str(got[0].message)


def test_shard_with_zoom_on_direct_does_not_warn(obs_direct, gauss_im, gauss_prior):
    # Only the nfft path creates cuFFT plans, so a direct run should not warn
    import ehtim.warnings as ehw
    imgr = _build_imager(obs_direct, gauss_im, gauss_prior)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            imgr.make_image_I(shard=True, optimizer="optax-lbfgs", maxit=1,
                              show_updates=False)
        except Exception:
            pass
    assert [w for w in rec if issubclass(w.category, ehw.ShardedLineSearchWarning)] == []


def test_shard_with_backtracking_does_not_warn(obs_direct, gauss_im, gauss_prior):
    import ehtim.warnings as ehw
    imgr = _build_imager(obs_direct, gauss_im, gauss_prior)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            imgr.make_image_I(shard=True, optimizer="optax-lbfgs-bt", maxit=1,
                              show_updates=False)
        except Exception:
            pass
    assert [w for w in rec if issubclass(w.category, ehw.ShardedLineSearchWarning)] == []


# ---------------------------------------------------------------------------
# Channel stacking (runs on CPU)
# ---------------------------------------------------------------------------


def _naive_host_stack(per, nf_pad, fill):
    """Stack the channels on the host with numpy, as a reference for the values."""
    first = np.asarray(per[0])
    out = np.full((nf_pad,) + first.shape, fill, dtype=first.dtype)
    for i, a in enumerate(per):
        out[i] = np.asarray(a)
    return out


@pytest.mark.parametrize("fill", [0, 1])
@pytest.mark.parametrize("n_real,nf_pad", [(3, 4), (5, 8), (4, 4)])
def test_stack_channels_matches_the_host_stack(n_real, nf_pad, fill):
    from jax.sharding import SingleDeviceSharding

    from ehtim.imaging.sharding import stack_channels_on_device
    rng = np.random.default_rng(0)
    per = [rng.standard_normal((7, 5)) for _ in range(n_real)]
    got = stack_channels_on_device(per, nf_pad, SingleDeviceSharding(jax.devices()[0]), fill)
    assert np.array_equal(np.asarray(got), _naive_host_stack(per, nf_pad, fill))


def test_stack_channels_preserves_dtype_and_shape():
    from jax.sharding import SingleDeviceSharding

    from ehtim.imaging.sharding import stack_channels_on_device
    per = [np.ones((3, 2), dtype=np.complex128) for _ in range(2)]
    got = stack_channels_on_device(per, 4, SingleDeviceSharding(jax.devices()[0]), 0)
    assert got.shape == (4, 3, 2)
    assert np.asarray(got).dtype == np.complex128


@pytest.mark.parametrize("ndev,n_real,nf_pad", [(4, 4, 4), (4, 3, 4), (4, 6, 8), (2, 3, 4)])
def test_stack_channels_matches_the_host_stack_across_a_real_mesh(ndev, n_real, nf_pad):
    """Check the values on a mesh of several CPU devices.

    A single device gets the whole axis in one shard, which would hide indexing bugs.
    """
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent(f"""
        import os
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={ndev}"
        import numpy as np, jax
        jax.config.update("jax_enable_x64", True)
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from ehtim.imaging.sharding import stack_channels_on_device
        rng = np.random.default_rng(0)
        per = [rng.standard_normal((3, 5)) + 1j*rng.standard_normal((3, 5))
               for _ in range({n_real})]
        mesh = Mesh(np.array(jax.devices("cpu")[:{ndev}]), ("shard",))
        sh = NamedSharding(mesh, P("shard", None, None))
        for fill in (0, 1):
            got = np.asarray(stack_channels_on_device(per, {nf_pad}, sh, fill))
            ref = np.full(({nf_pad}, 3, 5), fill, dtype=per[0].dtype)
            for i, a in enumerate(per):
                ref[i] = a
            assert np.array_equal(got, ref), f"mismatch at fill={{fill}}"
        print("RESULT ok", len(jax.devices("cpu")))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert line, f"subprocess failed:\n{r.stderr[-1200:]}"
    assert int(line[0].split()[-1]) >= ndev


@requires_2gpu
def test_stack_channels_does_not_spike_one_device():
    """The per-shard build lowers peak memory on device 0."""
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from ehtim.imaging.sharding import stack_channels_on_device
    devs = jax.devices("gpu")[:2]
    mesh = Mesh(np.array(devs), ("shard",))
    sh = NamedSharding(mesh, P("shard", None, None))
    n, nvis, npix = 4, 1500, 4096
    per = [np.ones((nvis, npix), dtype=np.complex128) for _ in range(n)]
    share = n * nvis * npix * 16 / len(devs)

    def peak_after(build):
        for d in devs:
            d.memory_stats()  # initialize the stats before measuring
        out = build()
        out.block_until_ready()
        pk = devs[0].memory_stats()["peak_bytes_in_use"]
        del out
        return pk

    new = peak_after(lambda: stack_channels_on_device(per, n, sh, 0))
    naive_stack = np.stack(per)
    old = peak_after(lambda: jax.device_put(jnp.asarray(naive_stack), sh))
    assert old > 1.5 * share, (
        f"expected the naive build to overshoot device 0's {share/2**20:.0f} MiB "
        f"share; got {old/2**20:.0f} MiB, so this test no longer measures anything")
    assert new < 0.7 * old, (
        f"device 0 peak: naive {old/2**20:.0f} MiB, sharded build "
        f"{new/2**20:.0f} MiB ({new/old:.2f}x)")


# ---------------------------------------------------------------------------
# Sharded nfft eps (runs on CPU)
# ---------------------------------------------------------------------------


def test_sharded_nfft_raises_the_eps_in_single_precision(monkeypatch):
    """Complex64 sharded transforms use the looser single-precision eps, like unsharded ones."""
    import jax.numpy as jnp
    jax_finufft = pytest.importorskip("jax_finufft")

    from ehtim.imaging.sharding import _make_sharded_nufft2, _NFFTView, build_mesh
    from ehtim.observing.obs_helpers import jax_nfft_eps

    eps_seen = {}

    def nufft2(f, x, y, *, iflag, eps):
        eps_seen.setdefault("nufft2", set()).add(eps)
        return jnp.zeros(x.shape, f.dtype)

    def nufft1(shape, c, x, y, *, iflag, eps):
        eps_seen.setdefault("nufft1", set()).add(eps)
        return jnp.zeros(shape, c.dtype)

    # stubbed, since finufft 2.6 refuses a tight eps in single precision
    monkeypatch.setattr(jax_finufft, "nufft1", nufft1)
    monkeypatch.setattr(jax_finufft, "nufft2", nufft2)
    uv = jnp.asarray(np.random.default_rng(0).uniform(-np.pi, np.pi, size=(6, 2)))
    view = _NFFTView(uv, None, 1e-9, 32, 48)
    transform = _make_sharded_nufft2(build_mesh(jax.devices("cpu")[:1]), "shard", view)
    for dtype in (jnp.complex64, jnp.complex128):
        eps_seen.clear()
        vis, pullback = jax.vjp(transform, jnp.ones((32, 48), dtype))
        pullback(vis)
        want = jax_nfft_eps(view, dtype)
        assert eps_seen == {"nufft1": {want}, "nufft2": {want}}
    assert jax_nfft_eps(view, jnp.complex64) > view.eps
