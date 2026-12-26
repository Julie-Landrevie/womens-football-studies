"""Study 8, part 4 — does what we measure one season come back the next?
Definitions, written before looking at any result:
- a pair = the same club in two consecutive seasons of the same league. Each season is a gap to the league average of
  that season. Result: correlation between the two gaps, 95% interval by bootstrap over clubs.
- WSL (StatsBomb Open Data): 2018/19 → 2019/20 → 2020/21; the 2020/21 → 2023/24 pairs, three years apart, are kept
  for a check only. Same measures as part 1, plus the share of worked corners.
- NWSL 2016–2019 (nwslR, GPL-3; collected by its authors from the NWSL website), team totals per match:
  “not into the box” = corners not sent into the box / corners taken (close to playing short);
  “finds a team-mate” = accurate corners / corners sent into the box (close to first contact won in attack);
  corners won per match. Western New York → North Carolina (2017) is the same squad and counts as one club;
  Kansas City → Utah (2018) does not. Check: without the first one.
- NWSL 2016–2026 (American Soccer Analysis, public API): shots, xG and goals from corners per match, for and against;
  yardstick: xG from everything else. 2020 is left out (18 matches), and so are pairs around it. 2016 is kept for a
  check only: half as many shots are tagged “corner” as in any later season, which points to incomplete tagging.
- Is it corners, or the team’s level? Same correlation once this season’s and next season’s other xG are removed.
- Reading: as a yardstick, reliability inside a season (part 1 method) is given next to each correlation.
Outputs: results/study8_seasons.csv, study8_nwsl_team_seasons.csv
The American Soccer Analysis file is made by scripts/study8d_fetch_nwsl.sh.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from study8b_short_corners import club_weights, reliability  # noqa: E402
from studies.corners import team_match_table  # noqa: E402

RES = ROOT / "results"
NWSLR = "https://raw.githubusercontent.com/adror1/nwslR/master/data-raw/adv_team_stats.csv"
WSL = {"FA WSL 2018/19": 1, "FA WSL 2019/20": 2, "FA WSL 2020/21": 3, "FA WSL 2023/24": 6}


def pairs(d, num, den, step=1):
    """d: one row per team and match (season, team_id, num, den). One row per club and pair of seasons."""
    s = d.groupby(["season", "team_id"])[[num, den]].sum()
    s = (s[num] / s[den]).rename("v").reset_index()
    s["gap"] = s["v"] - s.groupby("season")["v"].transform("mean")
    nxt = s.assign(season=s["season"] - step)
    return s.merge(nxt, on=["season", "team_id"], suffixes=("", "_next"))[["season", "team_id", "gap", "gap_next"]]


def year_to_year(p, n_boot=2000):
    def r(w):
        a, b = p["gap"] - np.average(p["gap"], weights=w), p["gap_next"] - np.average(p["gap_next"], weights=w)
        q = (w * a * a).sum() * (w * b * b).sum()
        return (w * a * b).sum() / np.sqrt(q) if q > 0 else np.nan
    boot = [r(w) for w in club_weights(p["team_id"], n_boot)]
    return {"pairs": len(p), "clubs": p["team_id"].nunique(), "r": r(np.ones(len(p))), "low": np.nanpercentile(boot, 2.5), "high": np.nanpercentile(boot, 97.5)}


def row(d, league, k, num, den, step=1, check=""):
    r, b, _ = reliability(d[num], d[den], d)
    return {"league": league, "check": check, "measure": k, **year_to_year(pairs(d, num, den, step)),
            "inside_a_season": r, "inside_low": np.nanpercentile(b, 2.5), "inside_high": np.nanpercentile(b, 97.5)}


def load_wsl():
    c, m = pd.read_csv(RES / "study8_corners.csv.gz"), pd.read_csv(RES / "study8_matches.csv")
    c, m = c[c["league"].isin(WSL)], m[m["league"].isin(WSL)]
    t = team_match_table(c[c["family"] == "direct"], m)
    w = c.assign(worked=(c["family"] == "worked").astype(int), all=1).groupby(["match", "attack_id"])[["worked", "all"]].sum().reset_index()
    t = t.merge(w.rename(columns={"attack_id": "team_id"}), on=["match", "team_id"], how="left").fillna({"worked": 0, "all": 0})
    return t.assign(season=t["league"].map(WSL), one=1)


def load_nwsl(path=NWSLR, join=True):
    d = pd.read_csv(path, low_memory=False)[["game_id", "team", "corner_taken", "total_corners_intobox", "accurate_corners_intobox"]].copy()
    d["season"] = d["game_id"].str.extract(r"(20\d\d)-\d\d-\d\d$")[0].astype(int)
    d["team_id"] = d["team"].replace({"WNY": "NC"} if join else {})
    d["away_from_box"], d["one"] = d["corner_taken"] - d["total_corners_intobox"], 1
    return d.rename(columns={"game_id": "match"}).assign(league="NWSL " + d["season"].astype(str))


def load_asa(path):
    """One row per team and match: chances from corners, and from everything else."""
    d = pd.read_csv(path)
    k = ["season", "game_id", "team_id", "team"]
    v = ["shots_for", "goals_for", "xgoals_for", "shots_against", "goals_against", "xgoals_against"]
    a, c = (d[d["shots"] == s].set_index(k)[v] for s in ("all", "corner"))
    t = c.join(a, rsuffix="_all").reset_index().rename(columns={"game_id": "match"})
    for s in ("for", "against"):
        t[f"other_{s}"] = t[f"xgoals_{s}_all"] - t[f"xgoals_{s}"]
    return t.assign(league="NWSL " + t["season"].astype(str), one=1)


def beyond_level(d, num, other, n_boot=2000):
    """Year-to-year correlation once xG from everything else is removed, in both seasons."""
    p = pairs(d, num, "one").merge(pairs(d, other, "one"), on=["season", "team_id"], suffixes=("", "_o"))

    def r(w):
        X = np.column_stack([np.ones(len(p)), p["gap_o"], p["gap_next_o"]])
        s = np.sqrt(w)[:, None]
        e = [y - X @ np.linalg.lstsq(X * s, y * s[:, 0], rcond=None)[0] for y in (p["gap"].to_numpy(), p["gap_next"].to_numpy())]
        return (w * e[0] * e[1]).sum() / np.sqrt((w * e[0] ** 2).sum() * (w * e[1] ** 2).sum())
    b = [r(w.astype(float)) for w in club_weights(p["team_id"], n_boot)]
    return {"pairs": len(p), "clubs": p["team_id"].nunique(), "r": r(np.ones(len(p))), "low": np.nanpercentile(b, 2.5), "high": np.nanpercentile(b, 97.5)}


def main(asa=ROOT / "data" / "corners_nwsl.csv", path=NWSLR):
    rows, t = [], load_wsl()
    M = {"worked share": ("worked", "all"), "corners per match": ("corners", "one"), "first contact": ("won_first", "corners"),
         "second ball": ("won_second", "second_played"), "shot": ("shot", "corners"), "xG": ("xg", "corners"), "goal": ("goal", "corners")}
    for step, check in ((1, ""), (3, "three years apart")):
        for side in ("attack", "defence"):
            d = t[t["side"] == side]
            for k, (n, q) in M.items():
                if side == "attack" or k not in ("worked share", "corners per match"):
                    rows.append(row(d, "WSL", f"{k}, {side}", n, q, step, check))
    N = {"not into the box": ("away_from_box", "corner_taken"), "corners per match": ("corner_taken", "one"),
         "finds a team-mate": ("accurate_corners_intobox", "total_corners_intobox")}
    for join, check in ((True, ""), (False, "Western New York and North Carolina apart")):
        d = load_nwsl(path, join)
        rows += [row(d, "NWSL 2016-2019", f"{k}, attack", n, q, 1, check) for k, (n, q) in N.items()]
    a = load_asa(asa)
    A = {"shots from corners": "shots", "xG from corners": "xgoals", "goals from corners": "goals", "xG from everything else": "other"}
    full = a[~a["season"].isin([2016, 2020])]
    for d, step, check in ((full, 1, ""), (a[a["season"] != 2020], 1, "with 2016"), (full, 2, "two years apart")):
        for side, w in (("attack", "for"), ("defence", "against")):
            rows += [row(d, "NWSL 2017-2026", f"{k}, {side}", f"{v}_{w}", "one", step, check) for k, v in A.items()]
    for side, w in (("attack", "for"), ("defence", "against")):
        rows += [{"league": "NWSL 2017-2026", "check": "other xG removed", "measure": f"{k}, {side}", **beyond_level(full, f"{v}_{w}", f"other_{w}")}
                 for k, v in A.items() if v != "other"]
    s = a.groupby(["season", "team"]).agg(matches=("one", "sum"), **{c: (c, "sum") for c in a if c.endswith(("_for", "_against"))})
    s.round(2).reset_index().to_csv(RES / "study8_nwsl_team_seasons.csv", index=False)
    pd.DataFrame(rows).round(4).to_csv(RES / "study8_seasons.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
