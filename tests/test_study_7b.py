"""Tests for study 7, part 2 (after the big stadium), on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from studies import afterglow as A  # noqa: E402

CLUBS = [f"Club {i}" for i in range(12)]


def league(effect=0.0, trend=0.0, seed=0):
    """Six clubs play their sixth home match in the big stadium; the crowd at the usual ground may change afterwards."""
    rng, rows = np.random.default_rng(seed), []
    for s in (2022, 2023, 2024):
        for i, c in enumerate(CLUBS):
            for k, a in enumerate(x for x in CLUBS if x != c):
                big = i < 6 and k == 5
                crowd = 2000 * (1 + i / 10) * np.exp(trend * k + effect * (i < 6 and k > 5) + rng.normal(0, 0.15)) * (8 if big else 1)
                rows.append({"season": s, "home": c, "away": a, "date": f"{s}-09-01", "k": k, "stadium": f"{'Big' if big else 'Usual'} {c}",
                             "attendance": crowd, "big": big})
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d.date) + pd.to_timedelta(18 * d.k, unit="D")
    return d


def test_position_around_the_big_match():
    u = A.usual_ground(league())
    g = u[u.cs == "Club 02022"]
    assert g["rank"].tolist() == [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5] and g.after.sum() == 5
    assert not u.big.any() and A.informative(u)[u.home == "Club 0"].all() and not A.informative(u)[u.home == "Club 8"].any()


@pytest.mark.parametrize("effect", [0.0, 0.3])
def test_finds_the_effect_even_when_crowds_rise_everywhere(effect):
    u = A.usual_ground(league(effect, trend=0.05))
    assert np.log(A.after_effect(u)["effect"]) == pytest.approx(effect, abs=0.07)
    assert np.log(A.imputed_effect(u, 20)["effect"]) == pytest.approx(effect, abs=0.09)


def test_shape_sees_nothing_before():
    r = {x["moment"]: x for x in A.shape(A.usual_ground(league(0.3)))}
    assert r["last match before"]["low"] < 1 < r["last match before"]["high"] and r["first match after"]["low"] > 1


def test_closed_doors_and_unknown_crowds_are_left_out():
    d = league()
    d.loc[d.season == 2022, "season"] = 2020
    d.loc[d.index[-1], "attendance"] = np.nan
    u = A.usual_ground(d)
    assert set(u.season) == {2023, 2024} and u.attendance.notna().all()
