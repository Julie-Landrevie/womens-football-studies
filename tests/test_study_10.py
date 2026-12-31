"""Tests for study 10 (which statistics follow a player), on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from studies import portability as P  # noqa: E402
from studies.reliability import STATS  # noqa: E402


def world(system, recruits=0.0, teams=60, squad=14, games=20, noise=1.0, seed=0):
    """Two seasons; every player changes team. Level = player + system of the team; recruits: teams made of
    similar players, whose level is their own."""
    rng = np.random.default_rng(seed)
    n = teams * squad
    home = np.repeat(np.arange(teams), squad)
    own = rng.normal(size=n) + recruits * rng.normal(size=teams)[home]
    new = rng.permutation(home)
    S = system * rng.normal(size=(2, teams))
    rows = []
    for s, t in enumerate((home, new)):
        for g in range(games):
            rows.append((np.arange(n) + s * n, t + s * teams, (t + s * teams) * games + g, own + S[s, t] + noise * rng.normal(size=n)))
    unit, team, match, x = (np.concatenate([r[j] for r in rows]) for j in range(4))
    y = np.column_stack([x, x])
    m = P.moments(P.split_levels(y, np.ones_like(y), unit, team, match, 20), np.arange(n), np.arange(n) + n)
    return m, np.ones(n)


def test_share_taken_is_one_when_the_system_makes_the_gap():
    m, w = world(system=0.7, noise=2.0)
    assert P.share_taken(m, w, [[0, 1]]) == pytest.approx([1, 1, 1], abs=0.12)


def test_share_taken_is_zero_when_teams_only_recruit_similar_players():
    m, w = world(system=0.0, recruits=1.0, noise=2.0)
    assert abs(P.share_taken(m, w, [[0, 1]])[0]) < 0.12


def test_repeat_is_freed_from_match_noise():
    m, w = world(system=0.0, noise=4.0)
    assert P.repeat(m, w, [[0, 1]])[0] == pytest.approx(1, abs=0.1)
    m, w = world(system=1.0, noise=4.0)
    assert P.repeat(m, w, [[0, 1]])[0] == pytest.approx(0.5, abs=0.15)      # half of the level stays behind


def test_time_gaps_are_matched():
    years, left = np.array([1, 1, 1, 1, 3, 3, 3]), np.array([0, 0, 0, 1, 0, 1, 1], bool)
    w = P.match_weights(years, left)
    assert w[:3].sum() == pytest.approx(1) and w[4] == pytest.approx(2) and (w[left] == 1).all()


def test_gaps_are_centred_by_cell_and_families_cover_the_24_statistics():
    rng = np.random.default_rng(0)
    den = rng.uniform(0.5, 1, (400, 1))
    cell, unit = np.repeat([0, 1], 200), np.arange(400) // 4
    num = den * (3 + 2 * cell[:, None] + rng.normal(size=(400, 1)))
    g, _ = P.standard_gaps(num, den, cell, np.zeros(400, int), unit, np.ones(100, bool))
    assert g[:200].sum() == pytest.approx(0, abs=1e-8) and g[200:].sum() == pytest.approx(0, abs=1e-8)
    assert sorted(s for f in P.FAMILIES.values() for s in f) == sorted(STATS)
