"""Study 8 — reading a corner step by step from StatsBomb events.

Nothing in the data is labelled “first contact” or “second ball”: both are read from the
order of events. Definitions, written before any team result was looked at (the 8-second window
and the short-corner rule follow J. Oriol Goicoechea, “After the First Touch”, 2026):
- direct corner: in the air and at least 15 yards long; otherwise the corner is played short;
- first contact: the first real touch within 8 seconds of the kick. Lost aerial duels, failed
  receptions and fouls are not touches; a punch or a catch by the goalkeeper is a defensive touch;
- second ball: only when the defence touches the ball first and it stays in play. It goes to the
  team of the next player to touch it, within 8 seconds;
- worked corner: played short and not straight into the box. Its first pass is not contested, so
  the steps start later: does the ball enter the box within 12 seconds (pass, cross or carry)?
  The first ball is then the first touch after that pass, and the second ball follows from it;
- low corner: played along the ground straight into the box, read like a direct corner;
- shot, xG, goal: attacking team, within 8 seconds of the first contact, before play stops. The
  xG of several shots is combined (1 − product of misses); own goals count as goals.
"""
from __future__ import annotations

WINDOW = 8.0
WINDOWS = (5, 8, 12)
MIN_LENGTH = 15
ENTRY_WINDOW = 12.0     # a worked corner must bring the ball into the box within 12 seconds
RISK = (20, 30)         # what the corner costs: opponent’s chances in the seconds after the kick, before play stops
FIXED = (12, 20)        # check: same clock for every corner, from the kick
RESTARTS = {"Corner", "Throw-in", "Goal Kick", "Free Kick", "Kick Off"}
LOOSE = {"Clearance", "Block", "Goal Keeper", "Interception", "Miscontrol", "Pass"}


def _t(e) -> float:
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _name(e, *keys):
    for k in keys:
        e = e.get(k, {})
    return e.get("name")


def is_corner(e) -> bool:
    t = e["type"]["name"]
    return e["period"] <= 4 and ((t == "Pass" and _name(e, "pass", "type") == "Corner")
                                 or (t == "Shot" and _name(e, "shot", "type") == "Corner"))


def is_short(e) -> bool:
    return e["type"]["name"] == "Pass" and (_name(e, "pass", "height") == "Ground Pass" or e["pass"]["length"] < MIN_LENGTH)


def in_box(p) -> bool:
    return p[0] >= 102 and 18 <= p[1] <= 62


def family(kick) -> str:
    if not is_short(kick):
        return "direct"
    return "low" if in_box(kick["pass"]["end_location"]) else "worked"


def is_restart(e) -> bool:
    t = e["type"]["name"]
    return (t in {"Half End", "Referee Ball-Drop"} or (t == "Pass" and _name(e, "pass", "type") in RESTARTS)
            or (t == "Shot" and _name(e, "shot", "type") in {"Penalty", "Free Kick", "Corner"}))


def is_touch(e) -> bool:
    t = e["type"]["name"]
    if t in {"Pass", "Shot", "Clearance", "Block", "Miscontrol", "Carry", "Dribble", "Interception", "Own Goal Against"}:
        return True
    if t == "Ball Recovery":
        return not e.get("ball_recovery", {}).get("recovery_failure", False)
    if t == "Ball Receipt*":
        return "outcome" not in e.get("ball_receipt", {})
    if t == "Goal Keeper":
        return (_name(e, "goalkeeper", "type") not in {"Shot Faced", "Goal Conceded", "Penalty Conceded"}
                and _name(e, "goalkeeper", "outcome") not in {"Fail", "No Touch"})
    return False


def _dead(e) -> bool:
    """The touch ends the contest: ball out, or in the goalkeeper’s hands."""
    t, kind, out = e["type"]["name"], _name(e, "goalkeeper", "type"), _name(e, "goalkeeper", "outcome")
    if e.get("out"):
        return True
    if t == "Goal Keeper":
        return kind == "Collected" or out in {"Claim", "Collected Twice", "Punched out", "Touched Out"}
    return t == "Interception" and _name(e, "interception", "outcome") in {"Lost Out", "Success Out"}


def _loose(e) -> bool:
    """A defender’s touch that leaves the ball live and unclaimed."""
    t = e["type"]["name"]
    return t in LOOSE and not _dead(e) and not (t == "Pass" and _name(e, "pass", "outcome") in {None, "Out"})


def _play(events: list[dict]) -> list[dict]:
    """Events that follow the kick, until play stops."""
    out = []
    for e in events:
        if is_restart(e) or e["type"]["name"] in {"Foul Committed", "Offside"}:
            break
        out.append(e)
    return out


def _from_contact(contact, play, team) -> dict:
    """Second ball, shots, xG and goals after the first contact."""
    t1, r = _t(contact), {"second_played": False, "second": None}
    if contact["team"]["id"] != team and _loose(contact):
        r["second_played"] = True
        for e in play[play.index(contact) + 1:]:
            if _t(e) - t1 > WINDOW:
                break
            if is_touch(e) and e.get("player", {}).get("id") != contact.get("player", {}).get("id"):
                r["second"] = "attack" if e["team"]["id"] == team else "defence"
                break
    seq = play if contact in play else [contact, *play]
    for w in WINDOWS:
        n, miss, goal = 0, 1.0, 0
        for e in seq:
            if not 0 <= _t(e) - t1 <= w:
                continue
            if e["type"]["name"] == "Shot" and e["team"]["id"] == team:
                n, miss = n + 1, miss * (1 - (e["shot"].get("statsbomb_xg") or 0))
                goal |= _name(e, "shot", "outcome") == "Goal"
            elif e["type"]["name"] == "Own Goal Against" and e["team"]["id"] != team:
                goal = 1
        r |= {f"shot_{w}": int(n > 0), f"xg_{w}": 1 - miss, f"goal_{w}": int(goal)}
    return r


def read_corner(events: list[dict]) -> dict:
    """`events`: the corner, then the events that follow it in the same period."""
    kick, team, t0 = events[0], events[0]["team"]["id"], _t(events[0])
    play = _play(events[1:])
    r = {"short": is_short(kick), "first": None, "second_played": False, "second": None}
    r |= {f"{k}_{w}": 0 for w in WINDOWS for k in ("shot", "xg", "goal")}
    contact = kick if kick["type"]["name"] == "Shot" else next(
        (e for e in play if is_touch(e) and _t(e) - t0 <= WINDOW), None)
    if contact is None:
        return r
    return r | {"first": "attack" if contact["team"]["id"] == team else "defence"} | _from_contact(contact, play, team)


def _chances(play, team, t0, t1) -> tuple[int, float, int]:
    """Shot (0/1), combined xG and goal (0/1) of `team` between two times."""
    n, miss, goal = 0, 1.0, 0
    for e in play:
        if not t0 <= _t(e) <= t1:
            continue
        if e["type"]["name"] == "Shot" and e["team"]["id"] == team:
            n, miss = n + 1, miss * (1 - (e["shot"].get("statsbomb_xg") or 0))
            goal |= _name(e, "shot", "outcome") == "Goal"
        elif e["type"]["name"] == "Own Goal Against" and e["team"]["id"] != team:
            goal = 1
    return int(n > 0), 1 - miss, int(goal)


def find_entry(play, team, t0):
    """How a worked corner reaches the box: (kind, event). Kinds: pass, carry, shot (before any entry),
    lost (the defence takes the ball first), none (12 seconds without an entry, or play stops)."""
    for e in play:
        if _t(e) - t0 > ENTRY_WINDOW:
            break
        t = e["type"]["name"]
        if e["team"]["id"] != team:
            if is_touch(e) and t not in {"Block", "Miscontrol"}:
                return "lost", e
        elif t == "Shot":
            return "shot", e
        elif t in {"Pass", "Carry"} and not in_box(e["location"]) and in_box(e[t.lower()]["end_location"]):
            return t.lower(), e
    return "none", None


def read_worked(events: list[dict]) -> dict:
    """Same steps as `read_corner`, counted from the ball that enters the box."""
    kick, team, t0 = events[0], events[0]["team"]["id"], _t(events[0])
    play = _play(events[1:])
    kind, entry = find_entry(play, team, t0)
    r = {"entry": kind, "first": None, "second_played": False, "second": None}
    end = t0 + ENTRY_WINDOW
    if kind == "carry":
        end = _t(entry) + WINDOW
    elif kind == "pass":
        after = play[play.index(entry) + 1:]
        contact = next((e for e in after if is_touch(e) and _t(e) - _t(entry) <= WINDOW), None)
        end = _t(contact or entry) + (WINDOW if contact else 0)
        if contact:
            c = _from_contact(contact, after, team)
            r |= {"first": "attack" if contact["team"]["id"] == team else "defence",
                  "second_played": c["second_played"], "second": c["second"]}
    r["shot_8"], r["xg_8"], r["goal_8"] = _chances(play, team, t0, end)
    return r


def match_corners(events: list[dict]) -> list[dict]:
    """One row per corner of the match."""
    teams = {e["team"]["id"]: e["team"]["name"] for e in events if e["type"]["name"] == "Starting XI"}
    rows, score = [], dict.fromkeys(teams, 0)
    for i, e in enumerate(events):
        if e["type"]["name"] == "Own Goal For" or (e["type"]["name"] == "Shot" and e["period"] <= 4 and _name(e, "shot", "outcome") == "Goal"):
            score[e["team"]["id"]] += 1
        if is_corner(e):
            seq = [x for x in events[i:i + 120] if x["period"] == e["period"] and _t(x) - _t(e) <= 40]
            opp = next(t for t in teams if t != e["team"]["id"])
            rows.append({"corner": e["id"], "period": e["period"], "minute": e["minute"], "attack_id": e["team"]["id"],
                         "attack": teams[e["team"]["id"]], "defence_id": opp, "defence": teams[opp], "family": family(e),
                         "lead": score[e["team"]["id"]] - score[opp], **read_corner(seq)})
            if rows[-1]["family"] == "worked":
                rows[-1] |= read_worked(seq)
            for w in FIXED:
                s_, x_, g_ = _chances([e, *_play(seq[1:])], e["team"]["id"], _t(e), _t(e) + w)
                rows[-1] |= {f"kick_shot_{w}": s_, f"kick_xg_{w}": x_, f"kick_goal_{w}": g_}
            for w in RISK:
                s_, x_, g_ = _chances(_play(seq[1:]), opp, _t(e), _t(e) + w)
                rows[-1] |= {f"risk_shot_{w}": s_, f"risk_xg_{w}": x_, f"risk_goal_{w}": g_}
    return rows


def purpose(row) -> str:
    """Corners taken when leading after the 85th minute are often meant to keep the ball: read apart."""
    return "keep" if row["lead"] > 0 and row["minute"] >= 85 else "attack"


def other_xg(events: list[dict]) -> dict:
    """Team id → xG outside corner possessions and penalties."""
    out = {e["team"]["id"]: 0.0 for e in events if e["type"]["name"] == "Starting XI"}
    for e in events:
        if e["type"]["name"] == "Shot" and e["period"] <= 4 and _name(e, "shot", "type") != "Penalty" \
                and e["play_pattern"]["name"] != "From Corner":
            out[e["team"]["id"]] += e["shot"].get("statsbomb_xg") or 0
    return out


# ---------------------------------------------------------------- team tables and reliability
MEASURES = {   # name: (numerator, denominator), counted per team and match
    "first_contact": ("won_first", "corners"),
    "second_ball": ("won_second", "second_played"),
    "shot": ("shot", "corners"),
    "xg": ("xg", "corners"),
    "goal": ("goal", "corners"),
}


def team_match_table(corners, matches, window: int = 8):
    """Two rows per team and match (attack, defence), matches without a corner included.
    `matches`: one row per team and match (league, match, team_id, team, opponent_id).
    In defence, a “won” ball is a ball won by the defending team; shots, xG and goals are conceded."""
    import pandas as pd
    out = []
    for side, other in (("attack", "defence"), ("defence", "attack")):
        c = corners.assign(corners=1, won_first=(corners["first"] == side).astype(int),
                           won_second=(corners["second"] == side).astype(int), second_played=corners["second_played"].astype(int),
                           shot=corners[f"shot_{window}"], xg=corners[f"xg_{window}"], goal=corners[f"goal_{window}"])
        cols = ["corners", "won_first", "won_second", "second_played", "shot", "xg", "goal"]
        g = c.groupby(["match", f"{side}_id"])[cols].sum().reset_index().rename(columns={f"{side}_id": "team_id"})
        out.append(matches.merge(g, on=["match", "team_id"], how="left").fillna({k: 0 for k in cols}).assign(side=side))
    return pd.concat(out, ignore_index=True)


def half_rates(num, den, unit, n_splits: int = 200, seed: int = 1):
    """Matches of each unit split at random into two halves, `n_splits` times.
    Returns two arrays (splits × units) of rates, and the units, in order."""
    import numpy as np
    rng = np.random.default_rng(seed)
    num, den, unit = np.asarray(num, float), np.asarray(den, float), np.asarray(unit)
    units = np.unique(unit)
    a, b = np.full((n_splits, len(units)), np.nan), np.full((n_splits, len(units)), np.nan)
    for j, u in enumerate(units):
        i = np.flatnonzero(unit == u)
        order = rng.permuted(np.tile(i, (n_splits, 1)), axis=1)
        for half, target in ((order[:, :len(i) // 2], a), (order[:, len(i) // 2:], b)):
            d = den[half].sum(axis=1)
            target[:, j] = np.divide(num[half].sum(axis=1), d, out=np.full(n_splits, np.nan), where=d > 0)
    return a, b, units


def split_correlation(a, b, group, weights=None) -> float:
    """Median over splits of the correlation between halves, once each half is measured as a gap to
    its league-season average (so that differences between leagues do not count as reliability)."""
    import numpy as np
    w = np.ones(a.shape[1]) if weights is None else np.asarray(weights, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    w = ok * w
    a, b = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
    onehot = (np.asarray(group)[:, None] == np.unique(group)[None, :]).astype(float)
    tot = w @ onehot
    with np.errstate(invalid="ignore", divide="ignore"):
        a = a - np.where(tot > 0, (w * a) @ onehot / tot, 0) @ onehot.T
        b = b - np.where(tot > 0, (w * b) @ onehot / tot, 0) @ onehot.T
        r = (w * a * b).sum(1) / np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1))
    return float(np.nanmedian(r))


def project(r: float, matches_from: float, matches_to: float) -> float:
    """Spearman-Brown: reliability over `matches_to` matches, from a correlation between two samples of `matches_from`."""
    k = matches_to / matches_from
    return k * r / (1 + (k - 1) * r)


def matches_needed(r: float, matches_from: float, target: float = 0.7) -> float:
    return float("inf") if r <= 0 else target * (1 - r) / (r * (1 - target)) * matches_from
