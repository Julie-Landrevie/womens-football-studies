"""Tests for study 9 (value of defensive actions), on small synthetic matches."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from studies import defending as D  # noqa: E402

A, B = {"id": 1, "name": "A"}, {"id": 2, "name": "B"}


def ev(kind, team, s, xy=(60, 40), possession=1, player=10, **more):
    return {"type": {"name": kind}, "team": team, "period": 1, "timestamp": f"00:00:{s:06.3f}", "possession": possession,
            "possession_team": team, "location": list(xy), "player": {"id": player}, **more}


def match():
    return [ev("Pass", A, 1, (100, 40), pass_={}), ev("Interception", B, 2, (20, 40), player=20),
            ev("Carry", B, 3, (20, 40), 2), ev("Pass", B, 5, (30, 40), 2),
            ev("Ball Recovery", B, 6, (40, 40), 2, player=21), ev("Shot", B, 8, (110, 40), 2, shot={"statsbomb_xg": 0.4, "outcome": {"name": "Goal"}}),
            ev("Block", A, 8.1, (10, 40), 2, player=11)]


def test_states_look_ahead_for_both_teams():
    s = D.ball_states(match())
    assert len(s) == 4
    assert s[0]["concede_xg"] == pytest.approx(0.4) and s[0]["score_xg"] == 0 and s[0]["concede_goal"] == 1
    assert s[1]["score_xg"] == pytest.approx(0.4) and s[1]["score_goal"] == 1
    assert s[1]["x"] == 20 and s[0]["distance"] == pytest.approx(20)


def test_actions_know_who_had_the_ball_before():
    ev_ = match()
    a = {r["type"]: r for r in D.defensive_actions(ev_, D.ball_states(ev_))}
    assert a["interception"]["before_own"] is False and a["interception"]["after_own"] is True
    assert a["recovery"]["before_own"] is True                       # loose ball of her own team: left out of the study
    assert a["block"]["before_own"] is False and a["block"]["after"] is None


def test_value_of_an_action():
    # opponent: 10% to score, 1% to concede; then own team on the ball: 2% to score, 0.5% to concede
    danger, net = D.value_actions([0.10], [0.01], [False], [0.02], [0.005], [True])
    assert danger[0] == pytest.approx(0.10) and net[0] == pytest.approx((0.02 - 0.005) - (0.01 - 0.10))
    danger, net = D.value_actions([0.10], [0.01], [False], [np.nan], [np.nan], [False])     # end of the half
    assert net[0] == pytest.approx(0.09)


def test_opponent_time_ignores_stoppages():
    t = D.opponent_time(D.ball_states([ev("Pass", A, 0), ev("Pass", B, 6), ev("Pass", B, 40), ev("Pass", B, 43)]))
    assert t[2] == pytest.approx(0.1) and t[1] == pytest.approx(3 / 60)


def season(spread, n=400, games=20, seed=0):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n), games)
    group = np.arange(n) % 4
    level = 10 * group + spread * rng.normal(size=n)
    return unit, (level[unit] + rng.normal(0, np.sqrt(games), len(unit)))[:, None], np.ones((len(unit), 1)), group


def test_reliability_compares_players_with_the_same_role():
    u, num, den, g = season(1.0)                 # true spread = noise over a season: 0.5
    r = D.half_rates(u, num, den, 60)
    assert D.season_reliability(r, [g])[0] == pytest.approx(0.5, abs=0.09)
    assert D.season_reliability(r, [np.zeros(len(g), int)])[0] > 0.95      # role levels would look like reliability
    u, num, den, g = season(0.0)
    assert abs(D.season_reliability(D.half_rates(u, num, den, 60), [g])[0]) < 0.2


def test_minutes_for():
    assert D.minutes_for(0.7, 1500) == pytest.approx(1500) and D.minutes_for(0.5, 900) == pytest.approx(2100)
    assert D.minutes_for(-0.1, 900) == np.inf


def test_roles():
    assert [D.role(p) for p in ("Left Center Back", "Right Wing Back", "Center Attacking Midfield", "Left Wing", "Goalkeeper", None)] == \
        ["centre-back", "full-back", "midfielder", "forward", None, None]
