"""Tests for study 8, part 4 (from one season to the next), on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import study8d_seasons as D  # noqa: E402


def seasons(memory, n=300, years=(2017, 2018, 2019), seed=0):
    """`memory`: correlation between a team’s true level from one season to the next; the league average moves."""
    rng, rows = np.random.default_rng(seed), []
    v = rng.normal(0, 1, n)
    for y in years:
        rows += [{"season": y, "team_id": t, "num": 10 * (y - 2016) + v[t], "den": 1} for t in range(n)]
        v = memory * v + np.sqrt(1 - memory ** 2) * rng.normal(0, 1, n)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("memory", [0.0, 0.6])
def test_year_to_year_finds_the_memory(memory):
    r = D.year_to_year(D.pairs(seasons(memory), "num", "den"), 100)
    assert r["r"] == pytest.approx(memory, abs=0.09) and r["pairs"] == 600 and r["low"] < r["r"] < r["high"]


def test_a_missing_season_makes_no_pair():
    d = seasons(0.5, 20, (2019, 2021, 2022))
    p = D.pairs(d, "num", "den")
    assert set(p.season) == {2021} and len(p) == 20
    assert set(D.pairs(d, "num", "den", 2).season) == {2019}


def test_beyond_level_removes_the_team_level():
    d = seasons(0.8, 400, (2017, 2018))
    rng = np.random.default_rng(1)
    d = d.assign(one=1, other=d.num, corner=d.num + rng.normal(0, 1, len(d)))
    assert D.year_to_year(D.pairs(d, "corner", "one"), 50)["r"] > 0.3
    assert abs(D.beyond_level(d, "corner", "other", 50)["r"]) < 0.12


def test_load_asa_splits_corners_from_the_rest(tmp_path):
    v = dict(shots_against=0, goals_against=0, xgoals_against=0.0)
    pd.DataFrame([dict(season=2024, shots=s, team="POR", game_id="g", team_id="a", shots_for=n, goals_for=g, xgoals_for=x, **v)
                  for s, n, g, x in (("all", 12, 2, 1.5), ("corner", 3, 1, 0.4))]).to_csv(tmp_path / "f.csv", index=False)
    r = D.load_asa(tmp_path / "f.csv").iloc[0]
    assert (r.shots_for, r.goals_for) == (3, 1) and r.other_for == pytest.approx(1.1)
