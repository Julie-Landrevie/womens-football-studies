"""Study 8, part 3 — what shapes a corner? Team, league, score, playing style, women’s and men’s football.
Set before looking at the results:
- corners taken when leading after the 85th minute are read apart (they are often meant to keep the ball);
- risk = opponent’s shots and xG within 20 seconds of the kick, before play stops (check: 30 seconds);
- team: real spread between teams of a league (variance beyond chance), attacking and defending;
- score: gaps inside the same team-season; style: nine dimensions, linked with four corner measures inside leagues,
  with a threshold that accounts for the 36 tests; women/men: 2018–2024 leagues against four men’s leagues of 2015/16.
Outputs: results/study8_influence_*.csv, study8_risk.csv, study8_keep.csv, study8_second_ball.csv,
study8_league_averages.csv, study8_one_model.csv, study8_women_men_reliability.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from studies.corners import match_corners, other_xg, project, purpose  # noqa: E402
from studies.data import BASE, _cached, matches  # noqa: E402
from studies.style import DIMENSIONS, league_share, match_counts  # noqa: E402
from study8_corners import CACHE, LEAGUES, download  # noqa: E402
from study8b_short_corners import club_weights, per_match, reliability  # noqa: E402

RES = ROOT / "results"
MEN = {"Premier League 2015/16": (2, 27, "men_1516"), "La Liga 2015/16": (11, 27, "men_1516"),
       "Serie A 2015/16": (12, 27, "men_1516"), "Ligue 1 2015/16": (7, 27, "men_1516")}
STYLE = {**DIMENSIONS, "possession": "Share of the match’s passes"}
OUTCOMES = {"worked": "Worked corner", "first_ball": "First contact (direct)", "second_ball": "Second ball (direct)",
            "shot_8": "Shot", "xg_8": "xG", "goal_8": "Goal", "risk_xg_20": "Opponent xG within 20 s"}


def one_match(a):
    sex, league, folder, m = a
    ev = _cached(CACHE / folder / f"{m['match_id']}.json", f"{BASE}/events/{m['match_id']}.json")
    names = {e["team"]["id"]: e["team"]["name"] for e in ev if e["type"]["name"] == "Starting XI"}
    h, w = names
    base, xg, st = {"sex": sex, "league": league, "match": m["match_id"]}, other_xg(ev), match_counts(ev)
    n = {t: sum(e["type"]["name"] == "Pass" and e["team"]["id"] == t for e in ev) for t in names}
    rows = []
    for t, o in ((h, w), (w, h)):
        r = base | {"team_id": t, "team": names[t], "other_xg_for": xg[t], "other_xg_against": xg[o]}
        for k, (a_, b_) in (st[names[t]] | {"possession": (n[t], n[t] + n[o])}).items():
            r[f"{k}_n"], r[f"{k}_d"] = a_, b_
        rows.append(r)
    return [base | r for r in match_corners(ev)], rows


def load():
    jobs = [(s, lg, f, m) for s, L in (("women", LEAGUES), ("men", MEN)) for lg, (c, y, f) in L.items() for m in matches(c, y)]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(download, [(f, m["match_id"]) for _, _, f, m in jobs]))
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(one_match, jobs, chunksize=20))
    c, m = pd.DataFrame([r for x, _ in out for r in x]), pd.DataFrame([r for _, x in out for r in x])
    c["one"], c["purpose"] = 1, c.apply(purpose, axis=1)
    c["state"] = np.sign(c["lead"]).map({-1: "behind", 0: "level", 1: "ahead"})
    c["late"] = c["minute"] >= 85
    c["worked"] = (c["family"] == "worked").astype(float)
    direct = c["family"] == "direct"
    c["first_ball"] = (c["first"] == "attack").astype(float).where(direct)
    c["second_ball"] = (c["second"] == "attack").astype(float).where(direct & c["second_played"])
    c["net_xg_20"] = c["kick_xg_20"] - c["risk_xg_20"]
    return c, m


def gap(x, y, split, a, b, keys, boot=1000):
    """a − b inside the same cell (`keys`), weighted by information, bootstrap over attacking clubs."""
    x = x[x[split].isin([a, b])].dropna(subset=[y])
    g = x.groupby(keys + [split])[y].agg(["mean", "size"]).unstack(split).dropna()
    n1, n2 = g[("size", a)], g[("size", b)]
    w, d = (n1 * n2 / (n1 + n2)).to_numpy(), (g[("mean", a)] - g[("mean", b)]).to_numpy()
    bs = [np.average(d, weights=w * k) for k in club_weights(g.index.get_level_values("attack_id"), boot) if (w * k).sum() > 0]
    return {"gap": np.average(d, weights=w), "low": np.percentile(bs, 2.5), "high": np.percentile(bs, 97.5)}


def spread(x, y, side):
    """Real standard deviation between the teams of a league-season, beyond chance (method of moments)."""
    g = x.dropna(subset=[y]).groupby(["league", f"{side}_id"])[y].agg(["mean", "size", "var"]).reset_index()
    g = g[g["size"] > 1]

    def sd(k):
        w = g["size"].to_numpy() * k
        lg = pd.factorize(g["league"])[0]
        tot = np.bincount(lg, w)
        mu = np.divide(np.bincount(lg, w * g["mean"]), tot, out=np.zeros_like(tot), where=tot > 0)
        df = k.sum() - (tot > 0).sum()
        msb = (w * (g["mean"].to_numpy() - mu[lg]) ** 2).sum() / df
        msw = ((g["size"] - 1) * k * g["var"]).sum() / ((g["size"] - 1) * k).sum()
        n0 = (w.sum() - np.divide(np.bincount(lg, w * g["size"]), tot, out=np.zeros_like(tot), where=tot > 0).sum()) / df
        v = (msb - msw) / n0
        return np.sign(v) * np.sqrt(abs(v))
    point = sd(np.ones(len(g)))
    # a drawn-twice club adds no noise of its own: parametric check of chance through shuffled teams
    rng, x2 = np.random.default_rng(1), x.dropna(subset=[y])
    null = []
    for _ in range(300):
        s = x2.assign(z=x2.groupby("league")[y].transform(lambda v: rng.permutation(v.to_numpy())))
        q = s.groupby(["league", f"{side}_id"])["z"].agg(["mean", "size"])
        null.append((q["size"] * (q["mean"] - s.groupby("league")["z"].mean().reindex(q.index.get_level_values(0)).to_numpy()) ** 2).sum())
    q = x2.groupby(["league", f"{side}_id"])[y].agg(["mean", "size"])
    obs = (q["size"] * (q["mean"] - x2.groupby("league")[y].mean().reindex(q.index.get_level_values(0)).to_numpy()) ** 2).sum()
    return {"real_sd": max(0.0, point), "p_chance": (1 + sum(v >= obs for v in null)) / 301}


def one_model(x, y, n_boot=200):
    """Everything at once, corner by corner: type of corner, score, end of match, attacking and defending team-season."""
    f = pd.DataFrame({"worked": x["family"] == "worked", "low": x["family"] == "low", "ahead": x["lead"] > 0, "behind": x["lead"] < 0, "late": x["late"]}).astype(float)
    team, opp = (pd.get_dummies(x["league"] + x[k].astype(str), dtype=float) for k in ("attack_id", "defence_id"))
    X, Y = np.hstack([f, team, opp]), x[y].to_numpy(float)
    clubs, inv = np.unique(x["attack_id"], return_inverse=True)
    # one block of sums per club, so that a bootstrap draw is a simple weighted sum
    XX = np.array([X[inv == k].T @ X[inv == k] for k in range(len(clubs))])
    XY = np.array([X[inv == k].T @ Y[inv == k] for k in range(len(clubs))])
    b = np.linalg.pinv(XX.sum(0), hermitian=True) @ XY.sum(0)
    rng, boot = np.random.default_rng(1), []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(clubs), len(clubs)), minlength=len(clubs)).astype(float)
        boot.append((np.linalg.pinv(np.tensordot(w, XX, 1), hermitian=True) @ (w @ XY))[:f.shape[1]])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    res, rank = Y - X @ b, np.linalg.matrix_rank(XX.sum(0), hermitian=True)
    share = 1 - (res @ res) / (len(Y) - rank) / Y.var(ddof=1)
    return [{"term": k, "effect": b[i], "low": lo[i], "high": hi[i], "share_explained": share} for i, k in enumerate(f)]


def main():
    c, m = load()
    c.drop(columns=["corner"]).to_csv(ROOT / "data" / "study8_all.csv.gz", index=False)
    m.to_csv(ROOT / "data" / "study8_all_matches.csv.gz", index=False)
    a = c[c["purpose"] == "attack"]

    # 1. keeping the ball
    rows = []
    for (sex, p, f), x in c.groupby(["sex", "purpose", "family"]):
        tot = ((c["sex"] == sex) & (c["purpose"] == p)).sum()
        rows.append({"sex": sex, "purpose": p, "family": f, "corners": len(x), "share": len(x) / tot, "in_box": x["entry"].isin(["pass", "carry"]).mean() if f == "worked" else 1,
                     "shot": x["shot_8"].mean(), "xg": x["xg_8"].mean(), "risk_shot": x["risk_shot_20"].mean(), "risk_xg": x["risk_xg_20"].mean()})
    pd.DataFrame(rows).round(4).to_csv(RES / "study8_keep.csv", index=False)

    # 2. second ball, overall figure only
    rows = []
    for sex, x in a[a["second_played"]].groupby("sex"):
        for f, y in x[x["family"] != "low"].groupby("family"):
            v = (y["second"] == "attack").groupby(y["match"]).agg(["sum", "size"]).to_numpy()
            i = np.random.default_rng(1).integers(0, len(v), (2000, len(v)))
            b = v[i].sum(1)
            rows.append({"sex": sex, "family": f, "second_balls": len(y), "attack": v[:, 0].sum() / v[:, 1].sum(),
                         "low": np.percentile(b[:, 0] / b[:, 1], 2.5), "high": np.percentile(b[:, 0] / b[:, 1], 97.5)})
    pd.DataFrame(rows).round(4).to_csv(RES / "study8_second_ball.csv", index=False)

    # 3. risk: worked against direct, same team, same score state
    rows = []
    for sex, x in a.groupby("sex"):
        for y in ("risk_shot_20", "risk_xg_20", "risk_goal_20", "risk_shot_30", "risk_xg_30", "kick_xg_20", "net_xg_20", "shot_8", "xg_8", "goal_8"):
            for fam in ("worked", "low"):
                rows.append({"sex": sex, "family": fam, "outcome": y, "direct": x.loc[x["family"] == "direct", y].mean(), "this_family": x.loc[x["family"] == fam, y].mean(),
                             **gap(x, y, "family", fam, "direct", ["league", "attack_id", "state"])})
    pd.DataFrame(rows).round(5).to_csv(RES / "study8_risk.csv", index=False)

    # 4. team, attacking and defending
    rows = []
    for sex, x in a.groupby("sex"):
        for y in OUTCOMES:
            for side in ("attack", "defence"):
                rows.append({"sex": sex, "outcome": y, "side": side, "average": x[y].mean(), **spread(x, y, side)})
    pd.DataFrame(rows).round(5).to_csv(RES / "study8_influence_team.csv", index=False)

    # 5. league: averages, share of the spread between teams, and shuffled leagues
    rows, avg = [], []
    rng = np.random.default_rng(1)
    for sex, x in a.groupby("sex"):
        for y in OUTCOMES:
            z = x.dropna(subset=[y])
            t = z.groupby(["league", "attack_id"])[y].agg(["mean", "size"]).reset_index()
            t = t[t["size"] >= 10]
            obs = league_share(t["mean"], t["league"])
            null = [league_share(t["mean"], rng.permutation(t["league"].to_numpy())) for _ in range(2000)]
            rows.append({"sex": sex, "outcome": y, "league_share": obs, "p": (1 + sum(v >= obs for v in null)) / 2001})
            for lg, q in z.groupby("league"):
                v = q.groupby("match")[y].agg(["sum", "size"]).to_numpy()
                b = v[rng.integers(0, len(v), (1000, len(v)))].sum(1)
                lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
                avg.append({"sex": sex, "league": lg, "outcome": y, "average": q[y].mean(), "low": lo, "high": hi})
    pd.DataFrame(rows).round(4).to_csv(RES / "study8_influence_league.csv", index=False)
    pd.DataFrame(avg).round(5).to_csv(RES / "study8_league_averages.csv", index=False)

    # 6. score, inside the same team-season
    rows = []
    for sex, x in a.groupby("sex"):
        for y in OUTCOMES:
            for s in ("ahead", "behind"):
                rows.append({"sex": sex, "outcome": y, "state": s, "level": x.loc[x["state"] == "level", y].mean(), **gap(x, y, "state", s, "level", ["league", "attack_id"])})
    pd.DataFrame(rows).round(5).to_csv(RES / "study8_influence_score.csv", index=False)

    # 7. style: correlation inside league-seasons, then with the team’s level removed
    rows = []
    for sex, mm in m.groupby("sex"):
        s = mm.groupby(["league", "team_id"]).sum(numeric_only=True)
        X = pd.DataFrame({k: s[f"{k}_n"] / s[f"{k}_d"] for k in STYLE})
        X["level"] = s["other_xg_for"] - s["other_xg_against"]
        k = a[a["sex"] == sex].groupby(["league", "attack_id"])
        X["y_worked"], X["y_first_ball"], X["y_xg_8"] = k["worked"].mean(), k["first_ball"].mean(), k["xg_8"].mean()
        X["y_corners"] = c[c["sex"] == sex].groupby(["league", "attack_id"]).size() / (mm.groupby(["league", "team_id"])["match"].nunique())
        X = X.dropna()
        Z = X.groupby("league").transform(lambda v: (v - v.mean()) / v.std())
        lg, ids = Z.index.get_level_values(0).to_numpy(), Z.index.get_level_values(1).to_numpy()
        res = Z.apply(lambda v: v - v.dot(Z["level"]) / Z["level"].dot(Z["level"]) * Z["level"])
        ys, ks = ["y_worked", "y_first_ball", "y_xg_8", "y_corners"], list(STYLE)
        for lab, T in (("raw", Z), ("level removed", res)):
            A, B = T[ks].to_numpy(), T[ys].to_numpy()

            def cor(A, B, w=None):
                w = np.ones(len(A)) if w is None else w
                return (A * w[:, None]).T @ B / np.sqrt(((A ** 2 * w[:, None]).sum(0)[:, None]) * ((B ** 2 * w[:, None]).sum(0)[None]))
            R = cor(A, B)
            boot = np.array([cor(A, B, w.astype(float)) for w in club_weights(ids)])
            mx = []
            for _ in range(2000):
                i = np.arange(len(A))
                for g in np.unique(lg):
                    j = np.flatnonzero(lg == g)
                    i[j] = rng.permutation(j)
                mx.append(np.abs(cor(A, B[i])).max())
            for i_, k_ in enumerate(ks):
                for j_, y_ in enumerate(ys):
                    rows.append({"sex": sex, "version": lab, "style": k_, "outcome": y_[2:], "r": R[i_, j_], "low": np.percentile(boot[:, i_, j_], 2.5),
                                 "high": np.percentile(boot[:, i_, j_], 97.5), "threshold_36_tests": np.percentile(mx, 95)})
    pd.DataFrame(rows).round(3).to_csv(RES / "study8_influence_style.csv", index=False)

    # 8. everything at once
    rows = [{"sex": sex, "outcome": y, **r} for sex, x in a.groupby("sex") for y in ("shot_8", "xg_8", "goal_8") for r in one_model(x, y)]
    pd.DataFrame(rows).round(5).to_csv(RES / "study8_one_model.csv", index=False)

    # 9. women and men
    rows = []
    for y in [*OUTCOMES, "risk_shot_20"]:
        z = a.dropna(subset=[y])
        g = z.groupby(["sex", "attack_id", "league"])[y].agg(["sum", "size"]).reset_index()
        d = {}
        for sex, q in g.groupby("sex"):
            v = q[["sum", "size"]].to_numpy()
            b = np.array([(v * w[:, None]).sum(0) for w in club_weights(q["attack_id"], 2000, 1 if sex == "women" else 2)])
            d[sex] = (v[:, 0].sum() / v[:, 1].sum(), b[:, 0] / b[:, 1])
        diff = d["women"][1] - d["men"][1]
        lg = z.groupby(["sex", "league"])[y].mean()
        rows.append({"outcome": y, "women": d["women"][0], "men": d["men"][0], "gap": d["women"][0] - d["men"][0], "low": np.percentile(diff, 2.5), "high": np.percentile(diff, 97.5),
                     "women_leagues": f"{lg['women'].min():.4f}–{lg['women'].max():.4f}", "men_leagues": f"{lg['men'].min():.4f}–{lg['men'].max():.4f}"})
    pd.DataFrame(rows).round(5).to_csv(RES / "study8_influence_sex.csv", index=False)

    # 10. reliability in both, over 22 matches
    rows = []
    for sex in ("women", "men"):
        x, mm = c[(c["sex"] == sex) & (c["family"] == "direct")], m[m["sex"] == sex][["league", "match", "team_id"]]
        for side in ("attack", "defence"):
            y = x.assign(f=(x["first"] == side).astype(int), s=(x["second"] == side).astype(int), sp=x["second_played"].astype(int))
            for k, (n, q) in {"first": ("f", "one"), "second": ("s", "sp"), "shot": ("shot_8", "one"), "xg": ("xg_8", "one"), "goal": ("goal_8", "one")}.items():
                d = per_match(y, mm, side, [n, q])
                r, b, need = reliability(d[n], d[q], d)
                rows.append({"sex": sex, "side": side, "step": k, "season_22": r, "low": np.nanpercentile(b, 2.5), "high": np.nanpercentile(b, 97.5),
                             "season_38": project(r, 22, 38), "matches_for_0_7": need})
        # how corners are played: number per match, share of worked corners (then without the “keep the ball” corners)
        every = c[c["sex"] == sex].assign(v=lambda t: t["worked"])
        for k, y, n, q in (("corners_per_match", x, "one", None), ("worked_share", every, "v", "one"), ("worked_share_attack", every[every["purpose"] == "attack"], "v", "one")):
            d = per_match(y, mm, "attack", [n] if q is None else [n, q])
            r, b, need = reliability(d[n], np.ones(len(d)) if q is None else d[q], d)
            rows.append({"sex": sex, "side": "attack", "step": k, "season_22": r, "low": np.nanpercentile(b, 2.5), "high": np.nanpercentile(b, 97.5),
                         "season_38": project(r, 22, 38), "matches_for_0_7": need})
    pd.DataFrame(rows).round(4).to_csv(RES / "study8_women_men_reliability.csv", index=False)


if __name__ == "__main__":
    main()
