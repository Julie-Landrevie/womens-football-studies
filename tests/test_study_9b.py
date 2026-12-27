"""Tests for study 9, part 2 (is a defensive measure right?), on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from studies import validity as V  # noqa: E402


def test_zones_and_mirror():
    assert V.zone(0, 0) == 0 and V.zone(120, 80) == V.NX * V.NY - 1
    assert V.MIRROR[V.zone(50, 5)] == V.zone(50, 75) and V.MIRROR[V.zone(50, 40)] == V.zone(50, 40)
    assert V.position_side("Right Center Back") == ("Center Back", True) and V.position_side("Center Forward") == ("Center Forward", False)


def test_expected_actions_leave_out_her_own_team():
    nz = V.NX * V.NY
    E = np.full((4, nz), 10.0)
    A = np.zeros((4, nz))
    A[:2, 0], A[2:, 0] = 5, 1                       # team a: 50% of the balls in zone 0, team b: 10%
    r = V.zone_rates(A, E, ["Back"] * 4, ["a", "a", "b", "b"])
    assert r[0, 0] == pytest.approx(0.1) and r[2, 0] == pytest.approx(0.5) and r[:, 1:].sum() == 0


def players(gap, club=0.0, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    group, strength = rng.integers(0, 20, n), rng.normal(size=n)
    selected = rng.random(n) < 1 / (1 + np.exp(1.5 - 1.5 * strength))
    z = group + gap * selected + club * strength + rng.normal(size=n)
    return z[:, None], selected, group, strength[:, None]


def test_selection_gap_within_groups():
    z, s, g, _ = players(0.5)
    assert V.selection_gap(z, s, g)[0] == pytest.approx(0.5, abs=0.08)
    w = np.random.default_rng(1).integers(0, 3, len(z)).astype(float)
    keep = np.repeat(np.arange(len(z)), w.astype(int))
    assert V.selection_gap(z, s, g, None, w)[0] == pytest.approx(V.selection_gap(z[keep], s[keep], g[keep])[0])


def test_a_club_effect_can_look_like_a_good_measure():
    z, s, g, club = players(0.0, club=1.0)
    assert V.selection_gap(z, s, g)[0] > 0.5
    assert abs(V.selection_gap(z, s, g, club)[0]) < 0.12


def test_holm():
    assert V.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert V.holm([0.9, 0.8]) == pytest.approx([1, 1])
