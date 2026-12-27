"""Study 9 — Does valuing defensive actions make them reliable sooner than counting them?

1. Ball states. Every pass, carry, dribble and shot is a "state": where the ball is, how it got there.
   A model gives the chance that the team on the ball scores, and that it concedes, within the
   next 10 ball actions.
2. Defensive actions: tackle, interception, ball recovery, clearance, block. For each one, the
   last state before it and the first state after it, whoever has the ball.
3. Value of an action:
   - danger stopped: the opponent’s chance of scoring in the state before;
   - net value: change in (chance of scoring − chance of conceding) for the defending team.
"""
from __future__ import annotations

import numpy as np

BALL = {"Pass", "Carry", "Dribble", "Shot"}
HORIZON = 10
RESTARTS = {"Corner": 1, "Free Kick": 2, "Throw-in": 3, "Goal Kick": 4, "Kick Off": 5, "Penalty": 6}
FEATURES = ["x", "y_abs", "distance", "angle", "restart", "in_possession_s", "new_possession", "dx", "dy", "dt",
            "same_team", "under_pressure", "x2", "high_ball"]


def seconds(e) -> float:
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def geometry(x: float, y: float) -> tuple[float, float]:
    """Distance to the centre of the goal and angle under which the goal is seen."""
    a, b = np.array([120 - x, 36 - y]), np.array([120 - x, 44 - y])
    cos = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
    return float(np.hypot(120 - x, 40 - y)), float(np.arccos(np.clip(cos, -1, 1)))


def defensive_type(e) -> str | None:
    t = e["type"]["name"]
    if t == "Duel":
        return "tackle" if e.get("duel", {}).get("type", {}).get("name") == "Tackle" else None
    if t == "Ball Recovery":
        return None if e.get("ball_recovery", {}).get("recovery_failure") else "recovery"
    if t == "Block":
        return None if e.get("block", {}).get("offensive") else "block"
    return {"Interception": "interception", "Clearance": "clearance"}.get(t)


def ball_states(events: list[dict]) -> list[dict]:
    """One row per pass, carry, dribble or shot, seen from the team on the ball."""
    out, start, prev = [], {}, None
    for i, e in enumerate(events):
        if e["period"] > 4:
            break
        t = seconds(e)
        start.setdefault((e["period"], e["possession"]), t)
        if e["type"]["name"] not in BALL or not e.get("location"):
            continue
        x, y = e["location"][:2]
        team = e["team"]["id"]
        kind = e.get(e["type"]["name"].lower(), {})
        d, a = geometry(x, y)
        p = prev if prev and prev["period"] == e["period"] else None
        same = p is not None and p["team"] == team
        px, py = (p["x"], p["y"]) if p else (x, y)
        if p and not same:
            px, py = 120 - px, 80 - py
        p2x = p["dx_from"] if same else px
        r = {"i": i, "period": e["period"], "t": t, "team": team, "x": x, "y": y, "y_abs": abs(y - 40),
             "distance": d, "angle": a, "restart": RESTARTS.get(kind.get("type", {}).get("name"), 0),
             "in_possession_s": t - start[(e["period"], e["possession"])],
             "new_possession": int(e["possession_team"]["id"] != team or not same),
             "dx": x - px, "dy": abs(y - py), "dt": t - p["t"] if p else 0.0, "same_team": int(same),
             "under_pressure": int(bool(e.get("under_pressure"))), "x2": x - p2x, "dx_from": px,
             "high_ball": int(bool(p and p["was_high"])),
             "was_high": e["type"]["name"] == "Pass" and kind.get("height", {}).get("name") == "High Pass",
             "xg": (kind.get("statsbomb_xg") or 0.0) if e["type"]["name"] == "Shot" else 0.0,
             "goal": int(e["type"]["name"] == "Shot" and kind.get("outcome", {}).get("name") == "Goal")}
        out.append(r)
        prev = r
    n = len(out)
    for k, r in enumerate(out):                         # what happens in the next HORIZON ball actions
        no_goal, no_conc, g, c = 1.0, 1.0, 0, 0
        for q in out[k:min(n, k + HORIZON)]:
            if q["period"] != r["period"]:
                break
            if q["team"] == r["team"]:
                no_goal *= 1 - q["xg"]; g |= q["goal"]
            else:
                no_conc *= 1 - q["xg"]; c |= q["goal"]
            if q["goal"]:
                break
        r.update(score_xg=1 - no_goal, concede_xg=1 - no_conc, score_goal=g, concede_goal=c)
    return out


def defensive_actions(events: list[dict], states: list[dict]) -> list[dict]:
    """One row per defensive action, with the index of the state before and after (None if there is none)."""
    idx = np.array([s["i"] for s in states])
    out = []
    for i, e in enumerate(events):
        if e["period"] > 4:
            break
        kind = defensive_type(e)
        if not kind or "player" not in e:
            continue
        team, k = e["team"]["id"], int(np.searchsorted(idx, i))
        before = k - 1 if k and states[k - 1]["period"] == e["period"] else None
        after = k if k < len(states) and states[k]["period"] == e["period"] else None
        out.append({"i": i, "type": kind, "player_id": e["player"]["id"], "team": team, "period": e["period"],
                    "t": seconds(e), "x": (e.get("location") or [np.nan])[0], "before": before, "after": after,
                    "lag": seconds(e) - states[before]["t"] if before is not None else np.nan,
                    "before_own": None if before is None else states[before]["team"] == team,
                    "after_own": None if after is None else states[after]["team"] == team})
    return out


def opponent_time(states: list[dict], cap: float = 15.0) -> dict[int, float]:
    """Minutes each team spends without the ball. The time between two ball actions goes to the team
    that made the first one; gaps above `cap` seconds (stoppages) are not counted."""
    on_ball: dict[int, float] = {}
    for a, b in zip(states, states[1:]):
        gap = b["t"] - a["t"]
        on_ball.setdefault(a["team"], 0.0)
        if a["period"] == b["period"] and 0 <= gap <= cap:
            on_ball[a["team"]] += gap / 60
    total = sum(on_ball.values())
    return {t: total - v for t, v in on_ball.items()}


def value_actions(before_score, before_concede, before_own, after_score, after_concede, after_own):
    """Danger stopped and net value, from the chances of the team on the ball before and after.
    No state after (end of the half): nothing can be scored any more."""
    before_own, after_own = np.asarray(before_own, bool), np.asarray(after_own, bool)
    a_s, a_c = np.nan_to_num(after_score), np.nan_to_num(after_concede)
    own0, opp0 = np.where(before_own, before_score, before_concede), np.where(before_own, before_concede, before_score)
    own1, opp1 = np.where(after_own, a_s, a_c), np.where(after_own, a_c, a_s)
    return opp0, (own1 - opp1) - (own0 - opp0)


def role(position: str | None) -> str | None:
    if not isinstance(position, str) or position == "Goalkeeper":
        return None
    if "Center Back" in position:
        return "centre-back"
    if "Back" in position:
        return "full-back"
    return "midfielder" if "Midfield" in position else "forward"


# --- Reliability --------------------------------------------------------------------------------

def half_rates(unit, num, den, n_splits=200, seed=1):
    """Rates in two random halves of each player’s matches.
    unit: index of the player-season of each row; num, den: rows × measures.
    Returns an array splits × units × 2 halves × measures."""
    rng, n = np.random.default_rng(seed), unit.max() + 1
    size = np.bincount(unit, minlength=n)
    first = np.concatenate([[0], np.cumsum(size)[:-1]])
    out = np.empty((n_splits, n, 2, num.shape[1]))
    for s in range(n_splits):
        order = np.lexsort((rng.random(len(unit)), unit))
        rank = np.empty(len(unit), int)
        rank[order] = np.arange(len(unit))
        half = (rank - first[unit] >= size[unit] // 2).astype(int)
        cell = unit * 2 + half
        for k in range(num.shape[1]):
            a = np.bincount(cell, num[:, k], 2 * n)
            b = np.bincount(cell, den[:, k], 2 * n)
            out[s, :, :, k] = np.divide(a, b, out=np.zeros_like(a), where=b > 0).reshape(n, 2)
    return out


def centre(rates, group, w):
    """Gap to the (weighted) mean of the player’s group: same role, same league and season."""
    G = np.zeros((group.max() + 1, len(group)))
    G[group, np.arange(len(group))] = w
    tot = G.sum(1)
    mean = np.einsum("gu,su...->sg...", G, rates) / np.maximum(tot, 1e-12)[(None, slice(None)) + (None,) * (rates.ndim - 2)]
    return rates - mean[:, group]


def season_reliability(rates, groups, w=None):
    """Median over the splits of the correlation between halves, brought to a full season."""
    w = np.ones(rates.shape[1]) if w is None else w
    for g in groups:
        rates = centre(rates, g, w)
    a, b = rates[:, :, 0], rates[:, :, 1]
    mean = lambda v: np.einsum("u,suk->sk", w, v) / w.sum()
    ma, mb = mean(a), mean(b)
    r = (mean(a * b) - ma * mb) / np.sqrt((mean(a * a) - ma ** 2) * (mean(b * b) - mb ** 2))
    r = np.median(r, axis=0)
    return 2 * r / (1 + r)


def minutes_for(reliability, minutes, target=0.7):
    """Minutes needed to reach `target`, from the reliability over `minutes` (Spearman-Brown)."""
    reliability = np.asarray(reliability, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(reliability > 0, target * (1 - reliability) / (reliability * (1 - target)) * minutes, np.inf)
