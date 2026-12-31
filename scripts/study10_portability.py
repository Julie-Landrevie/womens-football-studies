"""Study 10 — When a player changes team, which statistics follow her?

Women’s competitions of StatsBomb Open Data: 9 league seasons and 4 tournaments. No open event data
for the French league. Definitions set before looking at the results:
- 24 statistics of study 1 and five defensive measures of study 9; gap to the same role (centre-back,
  full-back, midfielder, forward) in the same competition; at least 600 minutes in each club season;
- main test: share of the gap between her old and new teammates found in her own numbers;
- second test: stayed against left, same time gaps, by family;
- third test: club season (900 minutes) against the tournament that follows (180 minutes);
- five families, Holm correction; announced beforehand: passing and carrying follow the player better
  than defending does;
- 95% intervals by bootstrap over players.
Outputs: results/study10_*.csv
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import study9_defensive_value as S9  # noqa: E402
from studies import defending as D, portability as P, validity as V  # noqa: E402
from studies.data import BASE, CACHE, _get_json, matches  # noqa: E402
from studies.reliability import STATS, player_match_table  # noqa: E402

CLUB = {"NWSL 2018": (49, 3), "WSL 2018/19": (37, 4), "WSL 2019/20": (37, 42), "WSL 2020/21": (37, 90), "NWSL 2023": (49, 107),
        "WSL 2023/24": (37, 281), "Frauen-Bundesliga 2023/24": (135, 281), "Liga F 2023/24": (182, 281), "Serie A 2023/24": (131, 281)}
COUNTRY = {"World Cup 2019": (72, 30), "Euro 2022": (53, 106), "World Cup 2023": (72, 107), "Euro 2025": (53, 315)}
COMP = {**CLUB, **COUNTRY}
WHEN = {"NWSL 2018": 2018.5, "WSL 2018/19": 2019, "WSL 2019/20": 2020, "WSL 2020/21": 2021, "NWSL 2023": 2023.6}      # others: 2024
NEXT = {"WSL 2018/19": "World Cup 2019", "WSL 2020/21": "Euro 2022", "NWSL 2023": "World Cup 2023", "WSL 2023/24": "Euro 2025",
        "Frauen-Bundesliga 2023/24": "Euro 2025", "Liga F 2023/24": "Euro 2025", "Serie A 2023/24": "Euro 2025"}
EXTRA = ["number", "number, possession", "danger stopped", "net value", "actions against expected"]
NAMES = list(STATS) + EXTRA
FAM = [[NAMES.index(s) for s in f] for f in P.FAMILIES.values()]
ALL = NAMES + ["family: " + f for f in P.FAMILIES]
STATE = D.FEATURES + ["y", "team_id", "period", "k", "match_id", "score_xg", "concede_xg"]


def one_match(job):
    """Everything the study needs from one match; the events themselves are not kept."""
    comp, mid = job
    f = CACHE / "study10" / f"{mid}.pkl"
    if f.exists():
        return
    ev = _get_json(f"{BASE}/events/{mid}.json")
    st = D.ball_states(ev)
    ac, pm, opp = D.defensive_actions(ev, st), player_match_table(ev), D.opponent_time(st)
    ids = {e["team"]["name"]: e["team"]["id"] for e in ev[:2]}
    length = max(r["minutes"] for r in pm)
    for r in pm:
        r.update(team_id=ids[r["team"]], opponent_minutes=opp[ids[r["team"]]] * r["minutes"] / length, comp=comp, match_id=mid)
    for k, r in enumerate(st):
        r.update(k=k, team_id=r["team"], match_id=mid)
    for a in ac:
        a.update(match_id=mid, comp=comp, y=(ev[a["i"]].get("location") or [np.nan, np.nan])[1])
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((pd.DataFrame(st)[STATE].astype({c: "float32" for c in D.FEATURES}).assign(comp=comp), pd.DataFrame(ac), pd.DataFrame(pm)), f)


def tables():
    f = CACHE / "study10_player_matches.pkl"
    if f.exists():
        return pd.read_pickle(f)
    jobs = [(c, m["match_id"]) for c, k in COMP.items() for m in matches(*k)]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(one_match, jobs, chunksize=4))
    T = [pd.read_pickle(CACHE / "study10" / f"{m}.pkl") for _, m in jobs]
    states, actions, players = (pd.concat([t[j] for t in T], ignore_index=True) for j in range(3))
    states["comp"] = states.comp.astype("category").astype(str)
    actions = actions[~actions.before_own.astype("boolean").fillna(True).to_numpy(bool)]
    a = S9.value(actions, states, S9.predict(states))
    p = players[players.position_group != "goalkeeper"].dropna(subset=["position"]).reset_index(drop=True)
    s = a.assign(number=1.0).groupby(["match_id", "player_id"])[["number", "danger", "net"]].sum()
    p = p.merge(s.reset_index(), on=["match_id", "player_id"], how="left").fillna({"number": 0, "danger": 0, "net": 0})
    p = against_expected(p, states, actions)
    p.to_pickle(f)
    return p


def against_expected(t, states, actions):
    """Actions seen and expected from the opponent balls in her zones (measure of study 9, part 2)."""
    nz = V.NX * V.NY
    grid = lambda g: g.size().unstack(fill_value=0).reindex(columns=range(nz), fill_value=0)
    balls = grid(states.assign(zone=V.zone(120 - states.x, 80 - states.y)).groupby(["match_id", "team_id", "zone"]))
    a = actions.dropna(subset=["x", "y"])
    a = grid(a.assign(zone=V.zone(a.x, a.y)).groupby(["match_id", "player_id", "zone"]))
    pairs = t[["match_id", "team_id"]].drop_duplicates()
    other = pairs.merge(pairs, on="match_id").query("team_id_x != team_id_y").set_index(["match_id", "team_id_x"]).team_id_y
    opp = other.loc[pd.MultiIndex.from_frame(t[["match_id", "team_id"]])].to_numpy()
    E = balls.loc[pd.MultiIndex.from_arrays([t.match_id, opp])].to_numpy() * (t.minutes / t.groupby("match_id").minutes.transform("max")).to_numpy()[:, None]
    A = a.reindex(pd.MultiIndex.from_frame(t[["match_id", "player_id"]]), fill_value=0).to_numpy(float).copy()
    side = [V.position_side(q) for q in t.position]
    right = np.array([m for _, m in side])
    for M in (E, A):
        M[right] = M[right][:, V.MIRROR]
    rate = V.zone_rates(A, E, t.comp + "|" + pd.Series([q for q, _ in side]), t.team_id.astype(str))
    return t.assign(seen=A.sum(1), expected=(rate * E).sum(1))


def prepare(t):
    """Rows (player-matches) in standard gaps, and the table of player-seasons."""
    t = t.copy()
    t["key"] = t.comp + "|" + t.team_id.astype(str) + "|" + t.player_id.astype(str)
    unit, u = pd.factorize(t.key)
    t["role_match"] = t.position.map(D.role)
    main = t.groupby(["key", "role_match"]).minutes.sum().reset_index().sort_values(["minutes", "role_match"]).drop_duplicates("key", keep="last")
    t["role"] = t.key.map(main.set_index("key").role_match)
    U = t.drop_duplicates("key").set_index("key").loc[u, ["player_id", "player", "comp", "team_id", "role"]].reset_index(drop=True)
    U["minutes"], U["when"] = np.bincount(unit, t.minutes), U.comp.map(WHEN).fillna(2024)
    U["club"] = U.comp.isin(CLUB)
    m, o = t.minutes / 90, t.opponent_minutes / 30
    num = np.column_stack([t[list(STATS)], t.number, t.number, t.danger, t.net, t.seen]).astype(float)
    den = np.column_stack([m] * len(STATS) + [m, o, m, m, t.expected]).astype(float)
    cell, role = pd.factorize(t.comp + t.role)[0], pd.factorize(t.role, sort=True)[0]
    gap, sd = P.standard_gaps(num, den, cell, role, unit, (U.club & (U.minutes >= 600)).to_numpy())
    team = pd.factorize(t.comp + t.team_id.astype(str))[0]
    match = pd.factorize(t.match_id.astype(str) + "|" + t.team_id.astype(str))[0]
    return gap, den, unit, team, match, U, sd


def season_pairs(U, minimum):
    k, rows = U[U.club & (U.minutes >= minimum)], []
    for _, g in k.groupby("player_id"):
        for a, b in itertools.combinations(g.sort_values("when", kind="stable").index, 2):
            rows.append((a, b, U.player_id[a], U.when[b] - U.when[a], U.team_id[a] == U.team_id[b], U.role[a] == U.role[b],
                         U.comp[a].rsplit(" ", 1)[0] == U.comp[b].rsplit(" ", 1)[0], min(U.minutes[a], U.minutes[b])))
    return pd.DataFrame(rows, columns="a b player_id years same_club same_role same_league minutes".split())


def country_pairs(U, club_minutes, country_minutes):
    a = U[U.club & (U.minutes >= club_minutes) & U.comp.isin(NEXT)].reset_index(names="a").assign(cup=lambda d: d.comp.map(NEXT))
    b = U[~U.club & (U.minutes >= country_minutes)].reset_index(names="b")
    j = a.merge(b, left_on=["player_id", "cup"], right_on=["player_id", "comp"], suffixes=("", "_b"))
    j = j.sort_values(["when", "minutes"]).drop_duplicates(["player_id", "cup"], keep="last").reset_index(drop=True)
    return j.assign(same_role=j.role == j.role_b)[["a", "b", "player_id", "same_role", "minutes_b"]]


def boot(f, pairs, n_boot=2000, seed=5):
    ids, who = pd.factorize(pairs.player_id)
    rng = np.random.default_rng(seed)
    return np.array([f(np.bincount(rng.integers(0, len(who), len(who)), minlength=len(who))[ids].astype(float)) for _ in range(n_boot)])


def table(est, B, **more):
    lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
    p = np.array([erfc(abs(e / s) / sqrt(2)) for e, s in zip(est, np.nanstd(B, 0))])
    h = np.full(len(p), np.nan)
    h[-len(FAM):] = V.holm(p[-len(FAM):])
    return pd.DataFrame({"statistic": ALL, "estimate": est, "low": lo, "high": hi, "p": p, "p_holm": h, **more})


def difference(est, B, label):
    """Announced beforehand: defending against passing and carrying together."""
    n = len(NAMES)
    d = lambda v: v[..., n + 3] - (v[..., n] + v[..., n + 1]) / 2
    lo, hi = np.nanpercentile(d(B), [2.5, 97.5])
    return {"test": label, "defending_minus_passing_and_carrying": d(est), "low": lo, "high": hi}


def main(n_splits=100):
    gap, den, unit, team, match, U, sd = prepare(tables())
    splits = lambda: P.split_levels(gap, den, unit, team, match, n_splits)
    pairs, cup = season_pairs(U, 450), country_pairs(U, 600, 180)
    keep = list(splits())
    m, mc = P.moments(keep, pairs.a, pairs.b), P.moments(keep, cup.a, cup.b)
    rng = np.random.default_rng(9)
    pick = lambda M, i: {k: v[i] for k, v in M.items()}
    base = pairs.minutes >= 600
    out, extra = [], []

    # 1. share taken from the new team
    left = ~pairs.same_club & base
    cases = {"main": left, "same role": left & pairs.same_role, "same league": left & pairs.same_league, "other league": left & ~pairs.same_league,
             "900 minutes": left & (pairs.minutes >= 900), "450 minutes": ~pairs.same_club, "3 years at most": left & (pairs.years <= 3),
             "one move per player": left & ~pairs[left].sort_values("years").duplicated("player_id").reindex(pairs.index, fill_value=True)}
    cases["added later: stayed, the team changed"] = pairs.same_club & base & (pairs.years >= 1)
    for name, i in cases.items():
        q, M = pairs[i], pick(m, i.to_numpy())
        f = lambda w: P.share_taken(M, w, FAM)
        e, B = f(np.ones(len(q))), boot(f, q, 2000 if name == "main" else 500)
        # the share only means something if teammates share a level: gap between the teams above zero
        level = boot(lambda w: P.team_gap(M, w, FAM), q, 500)
        out.append(table(e, B, test=name, pairs=len(q), players=q.player_id.nunique(), team_gap=P.team_gap(M, np.ones(len(q)), FAM),
                         readable=np.percentile(level, 2.5, axis=0) > 0))
        extra.append(difference(e, B, name))
    # placebo: both of her clubs replaced by clubs drawn from the same league seasons (0 expected)
    q, f0 = pairs[left].reset_index(drop=True), []
    first_of = U.reset_index().groupby(["comp", "team_id"])["index"].first().reset_index()
    draw = lambda k: rng.choice(first_of[(first_of.comp == U.comp[k]) & (first_of.team_id != U.team_id[k])]["index"].to_numpy())
    for _ in range(40):
        fake = np.array([[draw(a), draw(b)] for a, b in zip(q.a, q.b)])
        M, one = placebo(keep[:20], q.a.to_numpy(), q.b.to_numpy(), fake), np.ones(len(q))
        f0.append(P.share_taken(M, one, FAM))
    pd.concat(out).to_csv(ROOT / "results" / "study10_share_taken.csv", index=False)
    pd.DataFrame({"statistic": ALL, "average": np.mean(f0, 0), "low": np.percentile(f0, 5, 0), "high": np.percentile(f0, 95, 0)}).to_csv(ROOT / "results" / "study10_placebo.csv", index=False)

    # 2. stayed against left, same time gaps
    rows, wsl = [], U.comp[pairs.a].str.startswith("WSL").to_numpy() & U.comp[pairs.b].str.startswith("WSL").to_numpy()
    for name, i in {"main": base & (pairs.years >= 1), "same role": base & (pairs.years >= 1) & pairs.same_role,
                    "added later: WSL only": base & (pairs.years >= 1) & wsl}.items():
        q, M = pairs[i].reset_index(drop=True), pick(m, i.to_numpy())
        gone = ~q.same_club.to_numpy()
        w0 = P.match_weights(np.minimum(q.years.astype(int), 4).to_numpy(), gone)
        s = lambda w: P.repeat(M, w * w0 * ~gone, FAM)
        l = lambda w: P.repeat(M, w * w0 * gone, FAM)
        both = lambda w: np.concatenate([s(w), l(w), s(w) - l(w)])
        e, B, n = both(np.ones(len(q))), boot(both, q), len(ALL)
        for j, what in enumerate(["stayed", "left", "stayed minus left"]):
            v = slice(j * n, (j + 1) * n)
            rows.append(table(e[v], B[:, v], group=what, test=name, pairs=int((~gone).sum() if j == 0 else gone.sum() if j == 1 else len(q))))
        extra.append(difference(e[n:2 * n], B[:, n:2 * n], f"left, {name}"))
    pd.concat(rows).to_csv(ROOT / "results" / "study10_stayed_left.csv", index=False)

    # 3. club against national team
    club, rows = U.minutes.to_numpy()[cup.a] >= 900, []
    for name, i in {"main": club, "270 minutes": club & (cup.minutes_b >= 270), "same role": club & cup.same_role, "600 club minutes": club | True}.items():
        q, M = cup[i], pick(mc, np.asarray(i))
        f = lambda w: P.repeat(M, w, FAM)
        e, B = f(np.ones(len(q))), boot(f, q, 2000 if name == "main" else 500)
        rows.append(table(e, B, test=name, pairs=len(q), players=q.player_id.nunique()))
        extra.append(difference(e, B, f"national team, {name}"))
    pd.concat(rows).to_csv(ROOT / "results" / "study10_national_team.csv", index=False)
    pd.DataFrame(extra).to_csv(ROOT / "results" / "study10_announced.csv", index=False)

    # in plain numbers: movers in three groups, by the change of level between their teams
    q, rows = pairs[left], []
    raw = P.divide(P.total(unit, gap, len(U)), P.total(unit, den, len(U))) * sd[pd.factorize(U.role, sort=True)[0]]
    for s in ["passes_completed", "carries", "progressive_passes", "tackles", "dribbles"]:
        k = NAMES.index(s)
        third = pd.qcut(m["dT"][left.to_numpy(), k], 3, labels=["weaker team", "similar team", "stronger team"])
        d = pd.DataFrame({"third": third, "team": m["dT"][left.to_numpy(), k], "player": raw[q.b, k] - raw[q.a, k]})
        g = d.groupby("third", observed=True).agg(pairs=("player", "size"), player_change_per_90=("player", "mean"), went_up=("player", lambda v: (v > 0).mean()))
        rows.append(g.reset_index().assign(statistic=s))
    pd.concat(rows).to_csv(ROOT / "results" / "study10_thirds.csv", index=False)

    # how much teammates look alike, against true differences between players
    k = (U.club & (U.minutes >= 600)).to_numpy()
    like = np.mean([np.nanmean([T[k, 0, h] * T[k, 1, 1 - h] for h in (0, 1)], (0, 1)) for _, T in keep], 0)
    true = np.mean([np.nanmean(y[k, 0] * y[k, 1], 0) for y, _ in keep], 0)
    f = lambda v: np.append(v, [v[g].sum() for g in FAM])
    pd.DataFrame({"statistic": ALL, "teammates_alike": f(like) / f(true), "true_variance": f(true), "player_seasons": int(k.sum())}).to_csv(
        ROOT / "results" / "study10_team_level.csv", index=False)
    pairs[base].assign(gap=lambda d: np.minimum(d.years.astype(int), 4)).groupby(["gap", "same_club"]).size().unstack(fill_value=0).rename(
        columns={True: "stayed", False: "left"}).to_csv(ROOT / "results" / "study10_pairs.csv")


def placebo(splits, a, b, fake):
    """Moments of the main test, her own numbers kept and her teammates taken from other clubs."""
    n = len(a)
    out = [P.moments([(np.concatenate([y[a], y[b]]), np.concatenate([T[fake[:, 0]], T[fake[:, 1]]]))], np.arange(n), np.arange(n) + n) for y, T in splits]
    return {k: np.nanmean([o[k] for o in out], 0) for k in out[0]}


if __name__ == "__main__":
    main()
