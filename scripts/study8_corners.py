"""Study 8, part 1 — From a corner, which number can be trusted before the season ends?
Downloads the events into data/leagues/ (not versioned, about 3 GB).
Outputs: results/study8_corners.csv.gz, study8_matches.csv, study8_reliability.csv, study8_checks.csv,
study8_team_level.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studies.corners import MEASURES, half_rates, match_corners, matches_needed, other_xg, project, split_correlation, team_match_table  # noqa: E402
from studies.data import BASE, _cached, matches  # noqa: E402

LEAGUES = {"FA WSL 2018/19": (37, 4, "wsl_1819"), "FA WSL 2019/20": (37, 42, "wsl_1920"), "FA WSL 2020/21": (37, 90, "wsl_2021"),
           "FA WSL 2023/24": (37, 281, "wsl_2324"), "Frauen-Bundesliga 2023/24": (135, 281, "fbl_2324"),
           "Liga F 2023/24": (182, 281, "ligaf_2324"), "Serie A Women 2023/24": (131, 281, "seriea_2324"),
           "NWSL 2023": (49, 107, "nwsl_2023")}
CACHE, RES = ROOT / "data" / "leagues", ROOT / "results"
SEASON, N_SPLITS, N_BOOT = 22, 200, 1000


def download(a):
    folder, mid = a
    if not (CACHE / folder / f"{mid}.json").exists():
        _cached(CACHE / folder / f"{mid}.json", f"{BASE}/events/{mid}.json")


def one_match(a):
    league, folder, m = a
    ev = _cached(CACHE / folder / f"{m['match_id']}.json", f"{BASE}/events/{m['match_id']}.json")
    xg, base = other_xg(ev), {"league": league, "match": m["match_id"]}
    names = {e["team"]["id"]: e["team"]["name"] for e in ev if e["type"]["name"] == "Starting XI"}
    h, w = names
    return ([base | r for r in match_corners(ev)],
            [base | {"date": m["match_date"], "team_id": t, "team": names[t], "other_xg_for": xg[t], "other_xg_against": xg[o]}
             for t, o in ((h, w), (w, h))])


def load():
    jobs = [(lg, f, m) for lg, (c, s, f) in LEAGUES.items() for m in matches(c, s)]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(download, [(f, m["match_id"]) for _, f, m in jobs]))
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(one_match, jobs, chunksize=20))
    return pd.DataFrame([r for c, _ in out for r in c]), pd.DataFrame([r for _, m in out for r in m])


def reliability(num, den, d, n_boot=N_BOOT, seed=1):
    """Reliability over a 22-match season and matches needed for 0.7, with a bootstrap over clubs
    (a club’s seasons are drawn together)."""
    unit = d["league"] + "|" + d["team_id"].astype(str)
    a, b, units = half_rates(num, den, unit, N_SPLITS, seed)
    group = np.array([u.split("|")[0] for u in units])
    club = np.array([u.split("|")[1] for u in units])
    half = d.groupby(unit)["match"].nunique().mean() / 2
    r = split_correlation(a, b, group)
    clubs, inv = np.unique(club, return_inverse=True)
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(clubs), len(clubs)), minlength=len(clubs))[inv]
        boot.append(split_correlation(a[:60], b[:60], group, w))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"units": len(units), "half_matches": half, "r_half": r, "season_22": project(r, half, SEASON), "season_low": project(lo, half, SEASON),
            "season_high": project(hi, half, SEASON), "mid_season_11": project(r, half, SEASON / 2), "matches_for_0_7": matches_needed(r, half),
            "matches_best_case": matches_needed(hi, half), "matches_worst_case": matches_needed(lo, half)}


def all_measures(t, label, n_boot=N_BOOT, keep=None):
    rows = []
    for side in ("attack", "defence"):
        d = t[t["side"] == side]
        for k, (n, q) in MEASURES.items():
            if keep and k not in keep:
                continue
            rows.append({"sample": label, "side": side, "measure": k, "events": d[n].sum(), "average": d[n].sum() / d[q].sum(),
                         **reliability(d[n], d[q], d, n_boot)})
    return rows


def main():
    corners, m = load()
    RES.mkdir(exist_ok=True)
    corners.to_csv(RES / "study8_corners.csv.gz", index=False)
    m.to_csv(RES / "study8_matches.csv", index=False, float_format="%.4f")
    direct = corners[corners["family"] == "direct"]
    t = team_match_table(direct, m)
    rows = all_measures(t, "Direct corners")
    # yardsticks, on the same matches
    d = t[t["side"] == "attack"]
    for k, v in {"corners_per_match": d["corners"], "other_xg_per_match": d["other_xg_for"]}.items():
        rows.append({"sample": "Yardstick", "side": "attack", "measure": k, "events": v.sum(), "average": v.mean(), **reliability(v, np.ones(len(d)), d)})
    pd.DataFrame(rows).round(4).to_csv(RES / "study8_reliability.csv", index=False)

    # checks: windows, enough corners, one group of leagues at a time
    checks = []
    for w in (5, 12):
        checks += all_measures(team_match_table(direct, m, w), f"Window {w} s", 300, ("shot", "xg", "goal"))
    ok = t.groupby(["side", "league", "team_id"])["corners"].transform("sum") >= 60
    checks += all_measures(t[ok], "At least 60 corners", 300)
    wsl = t["league"].str.startswith("FA WSL")
    checks += all_measures(t[wsl], "WSL, four seasons", 300) + all_measures(t[~wsl], "Other leagues", 300)
    pd.DataFrame(checks).round(4).to_csv(RES / "study8_checks.csv", index=False)

    # is a measure about corners, or about the team? link with xG from everything but corners
    s = t.groupby(["side", "league", "team_id"]).sum(numeric_only=True).reset_index()
    s["other"] = s["other_xg_for"] - s["other_xg_against"]
    out = []
    for side in ("attack", "defence"):
        x = s[s["side"] == side]
        z = x["other"] - x.groupby("league")["other"].transform("mean")
        clubs, inv = np.unique(x["team_id"], return_inverse=True)
        rng = np.random.default_rng(1)
        ws = [np.bincount(rng.integers(0, len(clubs), len(clubs)), minlength=len(clubs))[inv] for _ in range(N_BOOT)]
        for k, (n, q) in MEASURES.items():
            y = x[n] / x[q]
            y = (y - y.groupby(x["league"]).transform("mean")).to_numpy()

            def corr(w):
                a, b = z.to_numpy() - np.average(z, weights=w), y - np.average(y, weights=w)
                return (w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum())
            lo, hi = np.percentile([corr(w) for w in ws], [2.5, 97.5])
            out.append({"side": side, "measure": k, "link_with_other_xg": corr(np.ones(len(x))), "low": lo, "high": hi})
    pd.DataFrame(out).round(4).to_csv(RES / "study8_team_level.csv", index=False)


if __name__ == "__main__":
    main()
