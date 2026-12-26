"""Tests for study 8 (corners), on synthetic events."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from studies import corners as C  # noqa: E402

A, D = 1, 2      # attacking and defending team


def ev(t, team, kind, x=110, y=40, player=None, **detail):
    names = {k: {"name": v} for k, v in detail.items() if k in ("type", "outcome", "height")}
    rest = {k: v for k, v in detail.items() if k not in names and k != "out"}
    e = {"id": str(t), "period": 1, "minute": 10, "timestamp": f"00:10:{t:06.3f}", "team": {"id": team, "name": f"T{team}"},
         "type": {"name": kind}, "location": [x, y], "player": {"id": player or team * 10}, "play_pattern": {"name": "From Corner"}}
    e[{"Ball Receipt*": "ball_receipt", "Goal Keeper": "goalkeeper"}.get(kind, kind.lower().replace(" ", "_"))] = names | rest
    if detail.get("out"):
        e["out"] = True
    return e


def corner(length=35, height="High Pass", end=(112, 40), **k):
    return ev(0, A, "Pass", 120, 0, type="Corner", height=height, length=length, end_location=list(end), **k)


def shot(t, xg=0.1, outcome="Saved", team=A):
    return ev(t, team, "Shot", type="Open Play", outcome=outcome, statsbomb_xg=xg, end_location=[120, 40])


def test_family():
    assert C.family(corner()) == "direct"
    assert C.family(corner(length=10, height="Ground Pass", end=(115, 5))) == "worked"
    assert C.family(corner(length=30, height="Ground Pass", end=(110, 40))) == "low"


def test_first_contact_ignores_lost_duels_and_failed_receptions():
    r = C.read_corner([corner(), ev(1, A, "Duel"), ev(1, A, "Ball Receipt*", outcome="Incomplete"), ev(1.1, D, "Clearance"), ev(3, A, "Ball Recovery")])
    assert (r["first"], r["second_played"], r["second"]) == ("defence", True, "attack")


@pytest.mark.parametrize("touch", [ev(1, D, "Clearance", out=True), ev(1, D, "Goal Keeper", type="Collected"),
                                   ev(1, D, "Goal Keeper", type="Punch", outcome="Punched out")])
def test_no_second_ball_when_the_ball_is_dead(touch):
    r = C.read_corner([corner(), touch, ev(2, A, "Ball Recovery")])
    assert r["first"] == "defence" and not r["second_played"]


def test_punch_leaves_a_second_ball_and_a_header_by_the_attack_does_not():
    assert C.read_corner([corner(), ev(1, D, "Goal Keeper", type="Punch", outcome="In Play Safe"), ev(2, D, "Clearance", player=21)])["second"] == "defence"
    assert not C.read_corner([corner(), ev(1, A, "Pass", type="Recovery", outcome="Incomplete"), ev(2, D, "Clearance")])["second_played"]


def test_second_ball_has_eight_seconds():
    assert C.read_corner([corner(), ev(1, D, "Clearance"), ev(9.5, A, "Ball Recovery")])["second"] is None


def test_shot_window_and_combined_xg():
    r = C.read_corner([corner(), ev(1, D, "Clearance"), shot(4, 0.2), shot(5, 0.5, "Goal"), shot(12, 0.3)])
    assert (r["shot_8"], r["goal_8"]) == (1, 1) and r["xg_8"] == pytest.approx(1 - 0.8 * 0.5)
    assert r["xg_12"] == pytest.approx(1 - 0.8 * 0.5 * 0.7)


def test_play_stops_at_a_restart_or_a_foul():
    for stop in (ev(3, A, "Pass", type="Throw-in"), ev(3, D, "Foul Committed")):
        assert C.read_corner([corner(), ev(1, D, "Clearance"), stop, shot(4)])["shot_8"] == 0


def test_own_goal_counts():
    assert C.read_corner([corner(), ev(1, D, "Own Goal Against")])["goal_8"] == 1


def worked(*events):
    return C.read_worked([corner(length=8, height="Ground Pass", end=(115, 5)), *events])


def test_worked_corner_first_ball_starts_after_the_cross():
    r = worked(ev(1, A, "Ball Receipt*", 115, 5), ev(3, A, "Pass", 112, 8, length=30, end_location=[112, 40], outcome="Incomplete"),
               ev(4, D, "Clearance"), ev(6, A, "Ball Recovery"), shot(7))
    assert (r["entry"], r["first"], r["second"], r["shot_8"]) == ("pass", "defence", "attack", 1)


def test_worked_corner_lost_carried_or_late():
    late = ev(13, A, "Pass", 112, 8, length=30, end_location=[112, 40])
    assert worked(ev(2, D, "Interception", type="x", outcome="Won"))["entry"] == "lost"
    assert worked(ev(2, A, "Carry", 112, 10, end_location=[110, 25]))["entry"] == "carry"
    assert worked(late)["entry"] == "none"
    assert worked(shot(3))["entry"] == "shot"


def test_purpose():
    assert C.purpose({"lead": 1, "minute": 86}) == "keep"
    assert C.purpose({"lead": 0, "minute": 90}) == C.purpose({"lead": 2, "minute": 84}) == "attack"


def test_reliability_finds_a_known_value():
    rng, teams, games = np.random.default_rng(0), 400, 20
    p = rng.normal(0, 1, teams)
    unit = np.repeat(np.arange(teams), games)
    y = p[unit] + rng.normal(0, np.sqrt(20), teams * games)      # expected reliability over 20 matches: 0.5
    a, b, _ = C.half_rates(y, np.ones(len(y)), unit, 50)
    assert C.project(C.split_correlation(a, b, np.zeros(teams)), 10, 20) == pytest.approx(0.5, abs=0.08)


def test_league_gaps_do_not_count_as_reliability():
    rng, unit = np.random.default_rng(1), np.repeat(np.arange(200), 20)
    league = np.repeat([0, 1], 100)
    a, b, _ = C.half_rates(10 * league[unit] + rng.normal(0, 1, len(unit)), np.ones(len(unit)), unit, 50)
    assert abs(C.split_correlation(a, b, league)) < 0.2


def test_matches_needed():
    assert C.matches_needed(0.7, 10) == pytest.approx(10)
    assert C.matches_needed(0, 10) == float("inf")


def test_team_table_keeps_matches_without_a_corner():
    m = pd.DataFrame({"league": "L", "match": [1, 1, 2, 2], "team_id": [A, D, A, D]})
    row = {"match": 1, "attack_id": A, "defence_id": D, **C.read_corner([corner(), ev(1, D, "Clearance"), shot(3)])}
    t = C.team_match_table(pd.DataFrame([row]), m)
    assert len(t) == 8 and t["corners"].sum() == 2
    assert t[(t["side"] == "defence") & (t["team_id"] == D)]["won_first"].sum() == 1
