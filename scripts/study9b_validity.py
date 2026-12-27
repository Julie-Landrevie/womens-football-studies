"""Study 9, part 2 — Which defensive measure is right, not only reliable?

No perfect reference exists, so two criteria are used. Everything below was set before looking at
the results.
1. Selection: among centre-backs and full-backs from countries that qualified for the next
   tournament (World Cup 2019 and 2023, Euro 2022 and 2025), do the players who were selected have a
   better measure? Same country, tournament and role; minutes taken into account. Second reading
   with the strength of the club removed.
2. Team: does the average measure of a team’s players in half of the matches announce less xG
   conceded in the other half? Same league and season, opponent possession taken into account.
Positive control on selection: progressive passes per 90.
Rule: a measure is called right if it points the right way on both criteria, clearly on at least one
(95%, Holm correction over the seven measures), and in most leagues.
xG conceded while a player is on the pitch was tried first and dropped: once her team is taken into
account, nothing repeats from one half of the matches to the other.
Run after scripts/study9_defensive_value.py. Data: StatsBomb Open Data. Outputs: results/study9b_*.csv
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import study9_defensive_value as S9  # noqa: E402
from studies import defending as D, validity as V  # noqa: E402
from studies.data import BASE, CACHE, _cached, _get_json, matches  # noqa: E402

LEAGUES = [c for c in S9.COMP if c != "World Cup 2023"]
TOURNAMENTS = {"World Cup 2019": (72, 30), "Euro 2022": (53, 106), "World Cup 2023": (72, 107), "Euro 2025": (53, 315)}
NEXT = {"WSL 2018/19": "World Cup 2019", "WSL 2019/20": "Euro 2022", "WSL 2020/21": "Euro 2022", "NWSL 2023": "World Cup 2023"}
MEASURES = ["number", "number, possession", "danger stopped", "net value", "actions against expected", "dribbled past", "danger allowed in her zone"]
CONTROL = "progressive passes"
GOOD = np.array([1, 1, 1, 1, 1, -1, -1, 1])       # direction in which a better defender should go


def zones_of_match(job):
    comp, mid = job
    f = CACHE / "events" / f"{mid}.json"
    ev = json.loads(f.read_text(encoding="utf-8")) if f.exists() else _get_json(f"{BASE}/events/{mid}.json")
    st = D.ball_states(ev)
    actions = [(mid, a["player_id"], a["team"], ev[a["i"]]["location"][0], ev[a["i"]]["location"][1])
               for a in D.defensive_actions(ev, st) if a["before_own"] is False and ev[a["i"]].get("location")]
    past = [(mid, e["player"]["id"]) for e in ev if e["type"]["name"] == "Dribbled Past" and "player" in e]
    names = {e["team"]["name"]: e["team"]["id"] for e in ev[:2]}
    shots = [(mid, e["team"]["id"], e["shot"].get("statsbomb_xg", 0.0)) for e in ev
             if e["type"]["name"] == "Shot" and e["shot"]["type"]["name"] != "Penalty" and e["period"] <= 4]
    return [(mid, k, s["team"], s["x"], s["y"], s["period"]) for k, s in enumerate(st)], actions, past, shots, [(mid, n, i) for n, i in names.items()]


def load():
    f = CACHE / "study9b_raw.pkl"
    if not f.exists():
        jobs = [(c, m["match_id"]) for c in LEAGUES for m in matches(*S9.COMP[c])]
        with ProcessPoolExecutor() as ex:
            out = list(ex.map(zones_of_match, jobs, chunksize=8))
        cols = [["match_id", "k", "team_id", "x", "y", "period"], ["match_id", "player_id", "team_id", "x", "y"], ["match_id", "player_id"],
                ["match_id", "team_id", "xg"], ["match_id", "team", "team_id"]]
        T = [pd.DataFrame([r for o in out for r in o[j]], columns=c) for j, c in enumerate(cols)]
        states = pd.read_pickle(CACHE / "study9_states.pkl")
        p = S9.predict(states)
        T[0] = T[0].merge(pd.concat([states[["match_id", "k"]], p], axis=1), on=["match_id", "k"])
        pd.to_pickle(T, f)
    return pd.read_pickle(f)


def new_measures(t, states, actions, past):
    """Adds, for each player and match, the sums needed by the three new measures."""
    nz = V.NX * V.NY
    s = states.copy()
    s["zone"] = V.zone(120 - s.x, 80 - s.y)                    # seen by the defending team
    nxt = s.shift(-1)
    kept = (nxt.match_id == s.match_id) & (nxt.period == s.period) & (nxt.team_id == s.team_id)
    s["gain"] = np.where(kept, np.maximum(nxt.score - s.score, 0), 0.0)
    comp = t.drop_duplicates("match_id").set_index("match_id").comp
    s["comp"] = s.match_id.map(comp)
    s["excess"] = s.gain - s.groupby(["comp", "zone"]).gain.transform("mean")
    g = s.groupby(["match_id", "team_id", "zone"]).agg(balls=("k", "size"), excess=("excess", "sum"))
    balls, excess = (g[c].unstack(fill_value=0).reindex(columns=range(nz), fill_value=0) for c in ("balls", "excess"))
    a = actions.assign(zone=V.zone(actions.x, actions.y)).groupby(["match_id", "player_id", "zone"]).size().unstack(fill_value=0).reindex(columns=range(nz), fill_value=0)

    t = t.reset_index(drop=True)
    pairs = t[["match_id", "team_id"]].drop_duplicates()
    other = pairs.merge(pairs, on="match_id").query("team_id_x != team_id_y").set_index(["match_id", "team_id_x"]).team_id_y
    opp = other.loc[pd.MultiIndex.from_frame(t[["match_id", "team_id"]])].to_numpy()
    key = pd.MultiIndex.from_arrays([t.match_id, opp])
    share = (t.minutes / t.groupby("match_id").minutes.transform("max")).to_numpy()[:, None]
    E, X = balls.loc[key].to_numpy() * share, excess.loc[key].to_numpy() * share
    A = a.reindex(pd.MultiIndex.from_frame(t[["match_id", "player_id"]]), fill_value=0).to_numpy().astype(float)
    side = [V.position_side(p) for p in t.position]
    right = np.array([m for _, m in side])
    for M in (E, X, A):
        M[right] = M[right][:, V.MIRROR]
    pos = t.comp + "|" + pd.Series([p for p, _ in side])
    rate = V.zone_rates(A, E, pos, t.team)
    t["expected"] = (rate * E).sum(1)
    t["seen"] = A.sum(1)
    t["zone_excess"], t["zone_balls"] = (rate * X).sum(1), (rate * E).sum(1)
    n = past.groupby(["match_id", "player_id"]).size()
    t["past"] = n.reindex(pd.MultiIndex.from_frame(t[["match_id", "player_id"]]), fill_value=0).to_numpy()
    return t


def sums(t):
    m, o = t.minutes / 90, t.opponent_minutes / 30
    num = np.column_stack([t.n, t.n, t.danger, t.net, t.seen, t.past, t.zone_excess, t.progressive_passes]).astype(float)
    den = np.column_stack([m, o, m, m, t.expected, o, t.zone_balls, m]).astype(float)
    return num, den


def ratio(num, den, unit, n, w=None):
    f = lambda v: np.stack([np.bincount(unit, v[:, k] if w is None else v[:, k] * w, n) for k in range(v.shape[1])], 1)
    d = f(den)
    return np.divide(f(num), d, out=np.zeros_like(d), where=d > 0)


def summary(est, B, names):
    se = np.nanstd(B, 0, ddof=1)
    p = np.array([erfc(abs(e / s) / sqrt(2)) for e, s in zip(est, se)])
    k = len(MEASURES)
    h = np.append(V.holm(p[:k]), p[k:])
    lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
    return pd.DataFrame({"measure": names, "estimate": est, "low": lo, "high": hi, "p": p, "p_holm": h, "right_way": np.sign(est) == GOOD[:len(est)]})


def lineups(pairs):
    ids = [(m["match_id"]) for c in pairs for m in matches(*c)]
    with ThreadPoolExecutor(8) as ex:
        L = ex.map(lambda i: _cached(CACHE / "lineups" / f"{i}.json", f"{BASE}/lineups/{i}.json"), ids)
        return {(p["player_id"], p.get("country", {}).get("name")) for l in L for q in l for p in q["lineup"]}


def selection(t, xgd, n_boot=2000):
    unit, u = pd.factorize(t.player_season)
    P = t.drop_duplicates("player_season").set_index("player_season").loc[u].reset_index()
    z = ratio(*sums(t), unit, len(u))
    P["season_minutes"] = np.bincount(unit, t.minutes)
    ok = (P.season_minutes >= 900).to_numpy()
    P, z = P[ok].reset_index(drop=True), z[ok]
    cell = pd.factorize(P.comp + P.role)[0]
    z = V.residual(z, cell)
    z = z / np.sqrt(np.stack([np.bincount(cell, z[:, k] ** 2) / np.bincount(cell) for k in range(z.shape[1])], 1))[cell]
    squads = {k: lineups([v]) for k, v in TOURNAMENTS.items()}
    country = {i: str(n) for i, n in sorted(lineups([S9.COMP[c] for c in LEAGUES]), key=str)}
    for k in TOURNAMENTS:                                       # two countries in the files: the one she played for
        country.update({i: n for i, n in squads[k]})
    P["tournament"] = P.comp.map(lambda c: NEXT.get(c, "Euro 2025"))
    P["country"] = P.player_id.map(country)
    P["eligible"] = [n in {c for _, c in squads[k]} for n, k in zip(P.country, P.tournament)]
    P["selected"] = [i in {q for q, _ in squads[k]} for i, k in zip(P.player_id, P.tournament)]
    P["club"] = [xgd[(c, x)] for c, x in zip(P.comp, P.team)]
    rows = []

    def test(mask, label, club=False, names=MEASURES + [CONTROL], n_boot=n_boot, same_club=False):
        q, v = P[mask], z[mask.to_numpy()]
        g = pd.factorize(q.comp + q.team + q.role if same_club else q.tournament + q.country + q.role)[0]
        cov = q[["season_minutes"] + (["club"] if club else [])].to_numpy(float)
        cov = (cov - cov.mean(0)) / cov.std(0)
        s = q.selected.to_numpy()
        ids, who = pd.factorize(q.player_id)
        rng, B = np.random.default_rng(5), []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, len(who), len(who)), minlength=len(who))[ids].astype(float)
            B.append(V.selection_gap(v, s, g, cov, w))
        useful = pd.Series(s).groupby(g).transform("mean").between(1e-9, 1 - 1e-9)
        rows.append(summary(V.selection_gap(v, s, g, cov), np.array(B), names).assign(test=label, players=int(useful.sum()), selected=int(s[useful].sum())))

    back = P.eligible & P.role.isin(["centre-back", "full-back"])
    test(back, "defenders")
    test(back, "defenders, strength of the club removed", club=True)
    test(back, "defenders of the same club (added afterwards)", same_club=True)
    for r in ("centre-back", "full-back"):
        test(back & (P.role == r), r + "s")
    test(P.eligible, "all outfield players")
    test(P.eligible, "all outfield players, strength of the club removed", club=True)
    for c in ["WSL", "Frauen-Bundesliga", "Liga F", "Serie A", "NWSL"]:
        test(back & P.comp.str.startswith(c), "defenders, " + c, n_boot=300)
    return pd.concat(rows)


def team(t, conceded, n_splits=200, n_boot=500):
    """Average measure of the players in half of the matches, against xG conceded in the other half."""
    t = t.copy()
    t["team_season"] = t.comp + "|" + t.team
    m = t.drop_duplicates(["team_season", "match_id"])[["team_season", "match_id", "comp", "team"]].reset_index(drop=True)
    m["xga"] = [conceded[(a, b)] for a, b in zip(m.match_id, m.team)]
    opp = t.groupby(["team_season", "match_id"]).opponent_minutes.max()
    m["opp"] = opp.loc[pd.MultiIndex.from_frame(m[["team_season", "match_id"]])].to_numpy()
    um, ut = pd.factorize(m.team_season)
    league = pd.factorize(m.drop_duplicates("team_season").comp)[0]
    n = len(ut)
    row_match = m.reset_index().set_index(["team_season", "match_id"])["index"].loc[pd.MultiIndex.from_frame(t[["team_season", "match_id"]])].to_numpy()
    cell, cells = pd.factorize(t.comp + t.role)
    num, den = sums(t)
    base = ratio(num, den, cell, len(cells))
    # for each row: gap to the average of the role, in units of the denominator
    gap = num - base[cell] * den
    tu = um[row_match]
    size = np.bincount(um)
    first = np.concatenate([[0], np.cumsum(size)[:-1]])
    rng = np.random.default_rng(6)
    X, Y, O = [], [], []
    for _ in range(n_splits):
        order = np.lexsort((rng.random(len(m)), um))
        rank = np.empty(len(m), int)
        rank[order] = np.arange(len(m))
        a = rank - first[um] < size[um] // 2
        r = a[row_match]
        x = ratio(gap[r], den[r], tu[r], n)
        mean = lambda v, k: np.bincount(um[k], v[k], n) / np.bincount(um[k], minlength=n)
        X.append(np.column_stack([x, mean(m.xga.to_numpy(), a)]))
        Y.append(mean(m.xga.to_numpy(), ~a))
        O.append(mean(m.opp.to_numpy(), a))

    def cor(w, control, splits, keep=None):
        out = []
        for x, y, o in zip(X[:splits], Y, O):
            r = V.residual(np.column_stack([y, x]), league, o[:, None] if control else None, w)
            if keep is not None:
                r = r[keep]
                ww = w[keep]
            else:
                ww = w
            c = (ww[:, None] * r[:, :1] * r).sum(0) / np.sqrt((ww * r[:, 0] ** 2).sum() * (ww[:, None] * r ** 2).sum(0))
            out.append(c[1:])
        return np.median(out, 0)

    rows, one = [], np.ones(n)
    want = -GOOD                                                 # a better measure should go with less xG conceded
    names = MEASURES + [CONTROL, "xG conceded in the first half"]
    for control, label in ((True, "same opponent possession"), (False, "possession not taken into account")):
        rng = np.random.default_rng(7)
        B = np.array([cor(np.bincount(rng.integers(0, n, n), minlength=n).astype(float), control, 30) for _ in range(n_boot)])
        est = cor(one, control, n_splits)
        se = np.nanstd(B, 0, ddof=1)
        p = np.array([erfc(abs(e / q) / sqrt(2)) for e, q in zip(est, se)])
        lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
        k = len(MEASURES)
        rows.append(pd.DataFrame({"measure": names, "estimate": est, "low": lo, "high": hi, "p": p, "p_holm": np.append(V.holm(p[:k]), p[k:]),
                                  "right_way": np.append(np.sign(est[:-1]) == want, est[-1] > 0), "test": label, "teams": n}))
    names_l = m.drop_duplicates("team_season").comp.str.replace(r" [\d/]+$", "", regex=True).to_numpy()
    for l in pd.unique(names_l):
        est = cor(one, True, n_splits, names_l == l)
        rows.append(pd.DataFrame({"measure": names, "estimate": est, "right_way": np.append(np.sign(est[:-1]) == want, est[-1] > 0),
                                  "test": "same opponent possession, " + l, "teams": int((names_l == l).sum())}))
    return pd.concat(rows)


def main():
    t = pd.read_pickle(CACHE / "study9_player_matches.pkl")
    states, actions, past, shots, names = load()
    t = t.merge(names, on=["match_id", "team"])
    for d in (t, names):                                        # same club under two names in some seasons
        d["team"] = d.team.str.replace(r" W(FC)?$", "", regex=True)
    t = new_measures(t, states, actions, past)
    g = shots.groupby(["match_id", "team_id"]).xg.sum()
    made = {(a, n): g.get((a, i), 0.0) for a, n, i in names.itertuples(index=False)}
    pairs = names.merge(names, on="match_id").query("team_x != team_y")
    conceded = {(a, x): made[(a, y)] for a, x, y in zip(pairs.match_id, pairs.team_x, pairs.team_y)}
    tm = t.drop_duplicates(["match_id", "team"])
    tm = tm.assign(d=[made[k] - conceded[k] for k in zip(tm.match_id, tm.team)])
    xgd = tm.groupby(["comp", "team"]).d.mean().to_dict()
    out = ROOT / "results"
    t.to_pickle(CACHE / "study9b_player_matches.pkl")
    # reliability of the seven measures, same method as part 1
    k = t[t.groupby("player_season").minutes.transform("sum") >= 900].reset_index(drop=True)
    unit, u = pd.factorize(k.player_season)
    f = k.drop_duplicates("player_season").set_index("player_season").loc[u]
    rel = D.season_reliability(D.half_rates(unit, *sums(k)), [pd.factorize(f.comp + f.role)[0]])
    pd.DataFrame({"measure": MEASURES + [CONTROL], "reliability": rel}).to_csv(out / "study9b_reliability.csv", index=False)
    selection(t, xgd).to_csv(out / "study9b_selection.csv", index=False)
    team(t, conceded).to_csv(out / "study9b_team.csv", index=False)


if __name__ == "__main__":
    main()
