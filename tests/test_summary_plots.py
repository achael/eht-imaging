"""Tests for ehtim.plotting.summary_plots."""

import matplotlib
import matplotlib.pyplot as plt
import pytest

from ehtim.plotting import summary_plots


def test_imgsum_pol_reports_the_pvis_chisq(monkeypatch, capsys, tmp_path, gauss_im_pol,
                                           obs_pol_direct):
    """imgsum_pol reports the pvis chi^2 for both data sets, not the m chi^2."""
    model = gauss_im_pol.copy()
    model.add_qu(0.05 * model.imarr(), 0.10 * model.imarr())  # wrong Q and U, so chi^2 is not 0

    # imgsum_pol turns on LaTeX text, which CI doesn't have
    rc = plt.rc
    monkeypatch.setattr(plt, "rc", lambda group, **kw: None if group == "text" else rc(group, **kw))
    with matplotlib.rc_context():
        summary_plots.imgsum_pol(model, obs_pol_direct, obs_pol_direct,
                                 str(tmp_path / "imgsum_pol.pdf"), dtermplots=False,
                                 mplots=False, pplots=False, qplots=False, uplots=False)
    plt.close("all")

    printed = dict(line.split(":", 1) for line in capsys.readouterr().out.splitlines()
                   if line.startswith("chi^2"))
    want = obs_pol_direct.polchisq(model, dtype="pvis", ttype="nfft", systematic_noise=0)
    chi2m = obs_pol_direct.polchisq(model, dtype="m", ttype="nfft", systematic_noise=0)
    assert abs(want - chi2m) > 0.05
    calibrated, uncalibrated = (float(x) for x in printed["chi^2 pvis"].split())
    assert calibrated == pytest.approx(want, abs=0.006)
    assert uncalibrated == pytest.approx(want, abs=0.006)


@pytest.mark.parametrize("pol", [False, True])
def test_summary_pdf_goes_into_outdir(monkeypatch, tmp_path, gauss_im, obs_direct, gauss_im_pol,
                                      obs_pol_direct, pol):
    """imgsum and imgsum_pol write the PDF into outdir, not the working directory."""
    rc = plt.rc
    monkeypatch.setattr(plt, "rc", lambda group, **kw: None if group == "text" else rc(group, **kw))
    outdir, cwd = tmp_path / "out", tmp_path / "cwd"
    outdir.mkdir()
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    with matplotlib.rc_context():
        if pol:
            summary_plots.imgsum_pol(gauss_im_pol, obs_pol_direct, obs_pol_direct, "summary.pdf",
                                     outdir=str(outdir), dtermplots=False, mplots=False,
                                     pplots=False, qplots=False, uplots=False)
        else:
            summary_plots.imgsum(gauss_im, obs_direct, obs_direct, "summary.pdf", outdir=str(outdir),
                                 gainplots=False, ampplots=False, cphaseplots=False,
                                 campplots=False)
    plt.close("all")
    assert (outdir / "summary.pdf").exists()
    assert not (cwd / "summary.pdf").exists()
