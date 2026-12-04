"""Tests for ehtim/vex.py."""
import ehtim as eh


def test_get_sefd_reads_the_site_table_shipped_with_the_package():
    """get_SEFD finds a station in the SITES.txt that is installed with ehtim."""
    vex = object.__new__(eh.vex.Vex)  # get_SEFD doesn't need a parsed schedule
    assert vex.get_SEFD("SMT") == 11900.0
    assert vex.get_SEFD("ALMA") == 220.0
