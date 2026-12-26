"""Study 8, part 2 — short corners, read with their own steps. Run study8_corners.py first.
Outputs: results/study8_families.csv, study8_all_corners.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studies.corners import half_rates, matches_needed, project, split_correlation  # noqa: E402

RES, N_BOOT, SEASON = ROOT / "results", 1000, 22
OUT = {"shot_8": "Shot", "xg_8": "xG", "goal_8": "Goal"}


def club_weights(ids, n=N_BOOT, seed=1):
    clubs, inv = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    return [np.bincount(rng.integers(0, len(clubs), len(clubs)), minlength=len(clubs))[inv] for _ in range(n)]


def reliability(num, den, d, seed=1):
    unit = d["league"] + "|" + d["team_id"].astype(str)
    a, b, units = half_rates(num, den, unit, 200, seed)
    group, club = np.array([u.split("|")[0] for u in units]), np.array([u.split("|")[1] for u in units])
    half = d.groupby(unit)["match"].nunique().mean() / 2
    r = split_correlation(a, b, group)
    boot = np.array([project(split_correlation(a[:60], b[:60], group, w), half, SEASON) for w in club_weights(club)])
    return project(r, half, SEASON), boot, matches_needed(r, half)


def per_match(c, m, side, values):
    """One row per team and match; `values` = columns to add up."""
    g = c.groupby(["match", f"{side}_id"])[values].sum().reset_index().rename(columns={f"{side}_id": "team_id"})
    return m.merge(g, on=["match", "team_id"], how="left").fillna({v: 0 for v in values})


def main():
    c, m = pd.read_csv(RES / "study8_corners.csv.gz"), pd.read_csv(RES / "study8_matches.csv")
    c["one"] = 1
    c["contest"] = (c["family"] != "worked") | c["first"].notna() | (c["entry"] == "pass")   # a ball sent into the box

    rows = []
    for f, x in c.groupby("family"):
        s = x[x["second_played"]]
        rows.append({"family": f, "corners": len(x), "in_box": x["entry"].isin(["pass", "carry"]).mean() if f == "worked" else 1,
                     "sent_into_box": x["contest"].sum(), "first_ball_attack": (x["first"] == "attack").sum() / x["contest"].sum(),
                     "second_balls": len(s), "second_ball_attack": (s["second"] == "attack").mean(),
                     **{k: x[k].mean() for k in OUT}, "goals": x["goal_8"].sum(), **{f"kick_{k}_{w}": x[f"kick_{k}_{w}"].mean() for k in ("shot", "xg", "goal") for w in (12, 20)}})
    pd.DataFrame(rows).round(4).to_csv(RES / "study8_families.csv", index=False)

    # all corners together, each family with its own steps; “same mix” removes the family average
    rows = []
    for side in ("attack", "defence"):
        x = c.assign(f=(c["first"] == side).astype(float), s=(c["second"] == side).astype(float), c1=c["contest"].astype(float),
                     c2=c["second_played"].astype(float))
        steps = {"first": ("f", "c1"), "second": ("s", "c2"), "shot": ("shot_8", "one"), "xg": ("xg_8", "one"), "goal": ("goal_8", "one")}
        for k, (n, q) in steps.items():
            avg = x[n].where(x[q] > 0).groupby(x["family"]).transform("mean")
            x[f"{k}_adj"] = (x[n] - avg) * (x[q] > 0)
            direct = x[x["family"] == "direct"]
            dd = per_match(direct, m, side, [n, q])
            r0, b0, n0 = reliability(dd[n], dd[q], dd)
            da = per_match(x, m, side, [n, q, f"{k}_adj"])
            for lab, col in (("All corners", n), ("All corners, same mix", f"{k}_adj")):
                r1, b1, n1 = reliability(da[col], da[q], da)
                rows.append({"side": side, "step": k, "sample": lab, "direct_only": r0, "reliability": r1, "low": np.nanpercentile(b1, 2.5),
                             "high": np.nanpercentile(b1, 97.5), "gain": r1 - r0, "gain_low": np.nanpercentile(b1 - b0, 2.5),
                             "gain_high": np.nanpercentile(b1 - b0, 97.5), "matches_for_0_7": n1})
    for lab, col in (("Share of worked corners", "worked"), ("Share of low corners", "low")):
        for side in ("attack", "defence"):
            d = per_match(c.assign(v=(c["family"] == col).astype(int)), m, side, ["v", "one"])
            r, b, n = reliability(d["v"], d["one"], d)
            rows.append({"side": side, "step": lab, "sample": "Choice", "reliability": r, "low": np.nanpercentile(b, 2.5), "high": np.nanpercentile(b, 97.5), "matches_for_0_7": n})
    pd.DataFrame(rows).round(4).to_csv(RES / "study8_all_corners.csv", index=False)


if __name__ == "__main__":
    main()
