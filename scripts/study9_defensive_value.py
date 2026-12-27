"""Study 9 — Counting defensive actions or valuing them: which one tells players apart sooner?

Leagues: WSL (4 seasons), Frauen-Bundesliga, Liga F, Serie A 2023/24; NWSL 2023 as a check.
There are no open event data for the French league. Data: StatsBomb Open Data.
Each league is valued by a model trained on the other competitions only.

Definitions, set before looking at the results:
- actions: tackle, interception, ball recovery, clearance, block, when the opponent was on the ball;
- four measures on the same actions: number per 90, number per 30 minutes of opponent possession,
  danger stopped per 90, net value per 90 (see src/studies/defending.py);
- main comparison: number per 90 against net value per 90;
- each player is compared with the same role (centre-back, full-back, midfielder, forward) in the
  same league and season; at least 900 minutes; goalkeepers left out;
- reliability: random halves of matches, 200 splits, median, Spearman-Brown; 95% intervals by
  bootstrap over players;
- control: net values shuffled between actions of the same type and league (what noise alone gives).
Outputs: results/study9_*.csv
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studies import defending as D  # noqa: E402
from studies.data import BASE, CACHE, _get_json, matches  # noqa: E402
from studies.reliability import player_match_table  # noqa: E402

COMP = {"WSL 2018/19": (37, 4), "WSL 2019/20": (37, 42), "WSL 2020/21": (37, 90), "WSL 2023/24": (37, 281),
        "Frauen-Bundesliga 2023/24": (135, 281), "Liga F 2023/24": (182, 281), "Serie A 2023/24": (131, 281),
        "NWSL 2023": (49, 107), "World Cup 2023": (72, 107)}
WSL = [c for c in COMP if c.startswith("WSL")]
EUROPE = ["WSL 2023/24", "Frauen-Bundesliga 2023/24", "Liga F 2023/24", "Serie A 2023/24"]
GROUPS = {**{c: [c] for c in COMP if c != "World Cup 2023"}, "WSL, 4 seasons": WSL, "4 European leagues, 2023/24": EUROPE,
          "All": [c for c in COMP if c != "World Cup 2023"]}
TYPES = ["tackle", "interception", "recovery", "clearance", "block"]
MAIN = ["number", "number, possession", "danger stopped", "net value"]
N_SHUFFLES = 10


def one_match(job):
    comp, mid = job
    f = CACHE / "events" / f"{mid}.json"            # used if already there, otherwise downloaded and not kept
    ev = json.loads(f.read_text(encoding="utf-8")) if f.exists() else _get_json(f"{BASE}/events/{mid}.json")
    st = D.ball_states(ev)
    ac, pm, opp = D.defensive_actions(ev, st), player_match_table(ev), D.opponent_time(st)
    ids = {e["team"]["name"]: e["team"]["id"] for e in ev[:2]}
    length = max(r["minutes"] for r in pm)
    for r in pm:
        r["opponent_minutes"] = opp[ids[r["team"]]] * r["minutes"] / length
    for k, r in enumerate(st):
        r["k"] = k
    for L in (st, ac, pm):
        for r in L:
            r["comp"], r["match_id"] = comp, mid
    keep = D.FEATURES + ["k", "comp", "match_id", "score_xg", "concede_xg", "score_goal", "concede_goal"]
    return [{k: r[k] for k in keep} for r in st], ac, pm


def tables():
    files = [CACHE / f"study9_{n}.pkl" for n in ("states", "actions", "players")]
    if not all(f.exists() for f in files):
        jobs = [(c, m["match_id"]) for c, (a, b) in COMP.items() for m in matches(a, b)]
        with ProcessPoolExecutor() as ex:
            out = list(ex.map(one_match, jobs, chunksize=8))
        for j, f in enumerate(files):
            pd.DataFrame([r for o in out for r in o[j]]).to_pickle(f)
    return [pd.read_pickle(f) for f in files]


def predict(states, features=D.FEATURES):
    """Chance of scoring and conceding, each league predicted from the other competitions."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    league = states.comp.str.rsplit(" ", n=1).str[0]
    p = pd.DataFrame(index=states.index, columns=["score", "concede"], dtype=float)
    for l in league.unique():
        out = league == l
        for y in p:
            m = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.06, max_iter=250, min_samples_leaf=1000,
                                              l2_regularization=1, random_state=1)
            m.fit(states.loc[~out, features], states.loc[~out, y + "_xg"])
            p.loc[out, y] = np.clip(m.predict(states.loc[out, features]), 0, 1)
    return p


def value(actions, states, p):
    P = pd.concat([states[["match_id", "k"]], p], axis=1).set_index(["match_id", "k"])
    a = actions.copy()
    get = lambda k: P.reindex(pd.MultiIndex.from_arrays([a.match_id, a[k].fillna(-1).astype(int)])).to_numpy()
    b, c = get("before"), get("after")
    own = lambda k: a[k].astype("boolean").fillna(False).to_numpy(bool)
    a["danger"], a["net"] = D.value_actions(b[:, 0], b[:, 1], own("before_own"), c[:, 0], c[:, 1], own("after_own"))
    return a[a.danger.notna()]


def player_table(actions, players, seed=1):
    """One row per player and match: minutes, opponent possession, numbers and values."""
    rng, a = np.random.default_rng(seed), actions
    cols = {"n": np.ones(len(a)), "danger": a.danger.to_numpy(), "net": a.net.to_numpy()}
    for t in TYPES:
        cols["n_" + t] = (a.type == t).to_numpy(float)
        cols["net_" + t] = a.net.to_numpy() * (a.type == t).to_numpy()
    g = list(a.groupby(["comp", "type"]).indices.values())
    for j in range(N_SHUFFLES):
        v = a.net.to_numpy().copy()
        for ix in g:
            v[ix] = rng.permutation(v[ix])
        cols[f"shuffled{j}"] = v
    s = pd.DataFrame(cols).assign(match_id=a.match_id.to_numpy(), player_id=a.player_id.to_numpy()).groupby(["match_id", "player_id"]).sum()
    p = players[players.position_group != "goalkeeper"].dropna(subset=["position"]).copy()
    p["role_match"] = p.position.map(D.role)
    p = p.merge(s.reset_index(), on=["match_id", "player_id"], how="left").fillna({c: 0 for c in cols})
    p["player_season"] = p.comp + "|" + p.player_id.astype(str)
    main = p.groupby(["player_season", "role_match"]).minutes.sum().reset_index().sort_values("minutes").drop_duplicates("player_season", keep="last")
    return p.merge(main[["player_season", "role_match"]].rename(columns={"role_match": "role"}), on="player_season")


def measures(p):
    """Names, numerators and denominators."""
    m, o, n = p.minutes.to_numpy() / 90, p.opponent_minutes.to_numpy() / 30, p.n.to_numpy()
    L = [("number", n, m), ("number, possession", n, o), ("danger stopped", p.danger, m), ("net value", p.net, m),
         ("net value per action", p.net, n)]
    for t in TYPES:
        L += [(f"number: {t}", p["n_" + t], m), (f"net value: {t}", p["net_" + t], m)]
    L += [(f"shuffled{j}", p[f"shuffled{j}"], m) for j in range(N_SHUFFLES)]
    return [x[0] for x in L], np.column_stack([x[1] for x in L]).astype(float), np.column_stack([x[2] for x in L])


def at_1000(r, minutes):
    """Reliability over 1,000 minutes: compares leagues whose seasons differ in length."""
    k = 1000 / minutes
    return k * r / (1 + (k - 1) * r)


def best_guess(p, n_boot=300, minimum=900):
    """Added after the main result. Half of the matches: which measure best announces the net value
    in the other half, the number of actions or the net value itself?"""
    p = p[p.groupby("player_season").minutes.transform("sum") >= minimum].reset_index(drop=True)
    unit, names_u = pd.factorize(p.player_season)
    first = p.drop_duplicates("player_season").set_index("player_season").loc[names_u]
    group = pd.factorize(first.comp + first.role)[0]
    m = p.minutes.to_numpy() / 90
    rates = D.half_rates(unit, p[["n", "danger", "net"]].to_numpy(float), np.column_stack([m, m, m]))
    ids, who = pd.factorize(first.player_id)

    def cor(w, r):
        r = D.centre(r, group, w)
        c = lambda x, y: np.median([np.cov(a, b, aweights=w)[0, 1] / np.sqrt(np.cov(a, aweights=w) * np.cov(b, aweights=w)) for a, b in zip(x, y)])
        return [(c(r[:, :, 0, k], r[:, :, 1, 2]) + c(r[:, :, 1, k], r[:, :, 0, 2])) / 2 for k in range(3)]

    est, rng = cor(np.ones(len(first)), rates), np.random.default_rng(4)
    B = np.array([cor(np.bincount(rng.integers(0, len(who), len(who)), minlength=len(who))[ids].astype(float), rates[:20]) for _ in range(n_boot)])
    q = lambda v: np.percentile(v, [2.5, 97.5], axis=0)
    return pd.DataFrame({"known_half": ["number", "danger stopped", "net value"], "r_with_net_value_in_the_other_half": est,
                         "low": q(B)[0], "high": q(B)[1], "gap_low": q(B - B[:, [2]])[0], "gap_high": q(B - B[:, [2]])[1]})


def reliability(p, label, minimum=900, n_boot=300, team=False, n_splits=200):
    tot = p.groupby("player_season").minutes.transform("sum")
    p = p[tot >= minimum].reset_index(drop=True)
    unit, names_u = pd.factorize(p.player_season)
    first = p.drop_duplicates("player_season").set_index("player_season").loc[names_u]
    groups = [pd.factorize(first.comp + first.role)[0]]
    if team:
        groups.append(pd.factorize(first.comp + first.team)[0])
    names, num, den = measures(p)
    rates = D.half_rates(unit, num, den, n_splits)
    shuffled = [i for i, x in enumerate(names) if x.startswith("shuffled")]
    keep = [i for i, x in enumerate(names) if not x.startswith("shuffled")]
    fold = lambda r: np.append(r[keep], np.median(r[shuffled]))
    names = [names[i] for i in keep] + ["shuffled net value"]
    minutes = p.groupby("player_season").minutes.sum().mean()
    est = fold(D.season_reliability(rates, groups))
    ids, who = pd.factorize(first.player_id)
    rng, B = np.random.default_rng(2), []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(who), len(who)), minlength=len(who))[ids].astype(float)
        B.append(fold(D.season_reliability(rates[:40], groups, w)))
    B = np.array(B)
    q = lambda v: np.percentile(v, [2.5, 97.5], axis=0, method="nearest")
    lo, hi = q(B)
    ref = names.index("number")
    dlo, dhi = q(B - B[:, [ref]])
    mlo, mhi = q(D.minutes_for(B, minutes))
    return pd.DataFrame({"group": label, "minimum_minutes": minimum, "measure": names, "players": len(names_u), "average_minutes": minutes,
                         "reliability": est, "low": lo, "high": hi, "gap_to_number": est - est[ref], "gap_low": dlo, "gap_high": dhi,
                         "reliability_1000_min": at_1000(est, minutes), "low_1000_min": at_1000(lo, minutes), "high_1000_min": at_1000(hi, minutes),
                         "minutes_for_0_7": D.minutes_for(est, minutes), "minutes_low": mlo, "minutes_high": mhi})


def next_season(p, n_boot=1000):
    """WSL: correlation between a player’s season and her next one (gap to the same role)."""
    t = p[p.comp.isin(WSL[:3])]
    names, num, den = measures(t)
    N, d = (pd.DataFrame(v, columns=names).groupby([t.comp.to_numpy(), t.player_id.to_numpy()]).sum() for v in (num, den))
    keep = d["number"] * 90 >= 900
    r = (N / d)[keep]
    rl = t.drop_duplicates(["comp", "player_id"]).set_index(["comp", "player_id"]).role.loc[r.index]
    r = r - r.groupby([r.index.get_level_values(0), rl.to_numpy()]).transform("mean")
    pairs = [(r.loc[(a, i)].to_numpy(), r.loc[(b, i)].to_numpy(), i) for a, b in zip(WSL, WSL[1:3]) for i in r.loc[a].index if (b, i) in r.index]
    X, Y, I = (np.array([x[j] for x in pairs]) for j in range(3))
    cor = lambda k: np.array([np.corrcoef(X[k, j], Y[k, j])[0, 1] for j in range(X.shape[1])])
    who = np.unique(I)
    where, rng = {i: np.where(I == i)[0] for i in who}, np.random.default_rng(3)
    B = np.array([cor(np.concatenate([where[i] for i in rng.choice(who, len(who))])) for _ in range(n_boot)])
    est, k = cor(np.arange(len(I))), names.index("number")
    q = lambda v: np.percentile(v, [2.5, 97.5], axis=0)
    out = pd.DataFrame({"measure": names, "pairs": len(I), "players": len(who), "r": est, "low": q(B)[0], "high": q(B)[1],
                        "gap_low": q(B - B[:, [k]])[0], "gap_high": q(B - B[:, [k]])[1]})
    return out[~out.measure.str.startswith("shuffled")]


def main():
    states, actions, players = tables()
    every = actions
    actions = actions[~actions.before_own.astype("boolean").fillna(True).to_numpy(bool)]
    p = predict(states)
    s = pd.concat([states, p.add_prefix("p_")], axis=1)
    model = s.groupby("comp")[["p_score", "score_xg", "score_goal", "p_concede", "concede_xg", "concede_goal"]].mean()
    model.to_csv(ROOT / "results" / "study9_model.csv")
    a = value(actions, states, p)
    t = player_table(a, players)
    t = t[t.comp != "World Cup 2023"]
    t.to_pickle(CACHE / "study9_player_matches.pkl")
    field = t.groupby("comp")
    lev = pd.DataFrame({"matches": field.match_id.nunique(), "actions_per_90": field.n.sum() / field.minutes.sum() * 90,
                        "opponent_minutes_per_90": field.opponent_minutes.sum() / field.minutes.sum() * 90,
                        "net_value_per_90": field.net.sum() / field.minutes.sum() * 90, "net_value_per_action": field.net.sum() / field.n.sum()})
    lev.to_csv(ROOT / "results" / "study9_leagues.csv")
    res = [reliability(t[t.comp.isin(c)], g) for g, c in GROUPS.items()]
    allc = t
    res += [reliability(allc, "All", m) for m in (600, 1500)]
    res += [reliability(allc[allc.role == r], f"All, {r}s") for r in ("centre-back", "full-back", "midfielder", "forward")]
    res += [reliability(allc, "All, team level removed", team=True)]
    pos = value(actions, states, predict(states, ["distance", "angle"]))
    u = player_table(pos, players)
    res += [reliability(u[u.comp != "World Cup 2023"], "All, model with ball position only")]
    v = player_table(value(every, states, p), players)
    res += [reliability(v[v.comp != "World Cup 2023"], "All, own team on the ball included")]
    pd.concat(res).to_csv(ROOT / "results" / "study9_reliability.csv", index=False)
    best_guess(t).to_csv(ROOT / "results" / "study9_best_guess.csv", index=False)
    next_season(t).to_csv(ROOT / "results" / "study9_next_season.csv", index=False)


if __name__ == "__main__":
    main()
