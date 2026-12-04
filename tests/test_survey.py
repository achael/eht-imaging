"""Tests for ehtim.survey."""

import importlib
import sys

import pytest

import ehtim.survey


def test_import_without_paramsurvey_prints_nothing(monkeypatch, capsys):
    """Importing ehtim.survey without paramsurvey installed prints nothing."""
    monkeypatch.setitem(sys.modules, "paramsurvey", None)
    monkeypatch.setitem(sys.modules, "paramsurvey.params", None)
    try:
        importlib.reload(ehtim.survey)
        assert capsys.readouterr().out == ""
        assert ehtim.survey.paramsurvey is None
    finally:
        monkeypatch.undo()
        importlib.reload(ehtim.survey)


def test_survey_functions_without_paramsurvey_raise(monkeypatch):
    """run_survey and create_survey_psets say to install paramsurvey when it is missing."""
    monkeypatch.setattr(ehtim.survey, "paramsurvey", None)
    with pytest.raises(ImportError, match="pip install paramsurvey"):
        ehtim.survey.run_survey(None, {})
    with pytest.raises(ImportError, match="pip install paramsurvey"):
        ehtim.survey.create_survey_psets()
