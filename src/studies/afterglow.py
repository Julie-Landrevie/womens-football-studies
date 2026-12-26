"""Study 7, part 2 — After a match in the big stadium, do more people come to the usual ground?

Method set before looking at the results
----------------------------------------
Only matches at the usual ground count, with a known crowd, in the seven completed seasons of study 7.
“After” starts at the club’s first match of the season in the big stadium (the men’s team’s main stadium).

1. Main: log(attendance at the usual ground) ~ club-season + opponent + month of that season + weekend + after.
   Each team is compared with itself in the same season; the other clubs, in the same month, tell how crowds were
   moving anyway. Result: a multiplier (1 = no change).
2. Check without “already treated” comparisons: the model is fitted on matches with no big-stadium match before them
   (same season), then predicts what the crowd would have been afterwards.
3. Shape: last match before, first match after, second and third, later ones, against earlier matches.
   A rise already visible before the big match would mean that something else is at work.
4. Full grounds hide an effect: check without matches at 95% or more of the largest crowd seen at that ground.
5. Next season (exploratory): change in the usual ground’s crowd from one season to the next, for clubs that did or
   did not use the big stadium in the first one.
95% intervals: errors clustered by club-season; bootstrap over clubs for the check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stadium import SEASONS, _dummies, ols


def usual_ground(d: pd.DataFrame) -> pd.DataFrame:
    """Home matches at the usual ground, with their position around the first big-stadium match of the season."""
    d = d[d.season.isin(SEASONS) & (d.stadium.fillna("") != "")].copy()
    d["date"] = pd.to_datetime(d.date)
    d = d.dropna(subset=["date"])
    d["cs"] = d.home + d.season.astype(str)
    first = d[d.big].groupby("cs").date.min()
    d["first_big"] = d.cs.map(first)
    d["ceiling"] = d.groupby("stadium").attendance.transform("max")
    u = d[~d.big & (d.attendance > 0)].copy()
    u["after"] = u.date > u.first_big
    u["full"] = u.attendance >= 0.95 * u.ceiling
    u["month"] = u.season.astype(str) + "-" + u.date.dt.month.astype(str)
    u["weekend"] = u.date.dt.dayofweek.isin([5, 6])
    u = u.sort_values("date")
    u["rank"] = np.where(u.first_big.isna(), 0, np.where(u.after, u.groupby(["cs", "after"]).cumcount() + 1,
                                                          -(u.groupby(["cs", "after"]).cumcount(ascending=False) + 1)))
    return u.reset_index(drop=True)


def informative(u: pd.DataFrame) -> pd.Series:
    """Club-seasons with matches at the usual ground both before and after."""
    return u.groupby("cs").after.transform(lambda a: a.any() and not a.all())


def _controls(u):
    return [u.weekend.to_numpy(float), _dummies(u.cs), _dummies(u.away)[:, 1:], _dummies(u.month)[:, 1:]]


def _out(u, b, e):
    i = informative(u)
    return {"matches": len(u), "club_seasons": u.cs[i].nunique(), "clubs": u.home[i].nunique(), "after": int((i & u.after).sum()),
            "effect": np.exp(b), "low": np.exp(b - 1.96 * e), "high": np.exp(b + 1.96 * e)}


def after_effect(u: pd.DataFrame) -> dict:
    X = np.column_stack([u.after.to_numpy(float), *_controls(u)])
    b, e = ols(np.log(u.attendance), X, u.cs)
    return _out(u, b[0], e[0])


def shape(u: pd.DataFrame) -> list[dict]:
    bins = {"last match before": u["rank"] == -1, "first match after": u["rank"] == 1, "second and third after": u["rank"].isin([2, 3]),
            "later": u["rank"] >= 4}
    X = np.column_stack([*[v.to_numpy(float) for v in bins.values()], *_controls(u)])
    b, e = ols(np.log(u.attendance), X, u.cs)
    return [{"moment": k, **_out(u, b[i], e[i]), "at_this_moment": int(v.sum())} for i, (k, v) in enumerate(bins.items())]


def _impute(u, w=None):
    """Average gap, in logs, between the crowds seen after the big match and those expected without it."""
    y, w = np.log(u.attendance.to_numpy()), np.ones(len(u)) if w is None else w
    X = np.column_stack(_controls(u))
    a, known = u.after.to_numpy(), w > 0
    fit = known & ~a
    target = known & a & informative(u).to_numpy()
    months, away = set(u.month[fit]), set(u.away[fit])
    target &= (u.month.isin(months) & u.away.isin(away)).to_numpy()
    if not target.any():
        return np.nan
    s = np.sqrt(w[fit])[:, None]
    b = np.linalg.lstsq(X[fit] * s, y[fit] * s[:, 0], rcond=None)[0]
    return np.average(y[target] - X[target] @ b, weights=w[target])


def imputed_effect(u: pd.DataFrame, n_boot: int = 500, seed: int = 1) -> dict:
    clubs, inv = np.unique(u.home, return_inverse=True)
    rng = np.random.default_rng(seed)
    boot = [_impute(u, np.bincount(rng.integers(0, len(clubs), len(clubs)), minlength=len(clubs))[inv].astype(float)) for _ in range(n_boot)]
    return _out(u, 0, 0) | {"effect": np.exp(_impute(u)), "low": np.exp(np.nanpercentile(boot, 2.5)), "high": np.exp(np.nanpercentile(boot, 97.5))}


def next_season(u: pd.DataFrame) -> dict:
    """Growth of the usual ground’s median crowd to the next season: big-stadium seasons against the others."""
    s = u.groupby(["home", "season"]).agg(crowd=("attendance", "median"), big=("first_big", lambda x: x.notna().any())).reset_index()
    n = s.assign(season=s.season - 1)[["home", "season", "crowd"]]
    p = s.merge(n, on=["home", "season"], suffixes=("", "_next"))
    X = np.column_stack([p.big.to_numpy(float), _dummies(p.season)])
    b, e = ols(np.log(p.crowd_next / p.crowd), X, p.home)
    return {"matches": len(p), "club_seasons": int(p.big.sum()), "clubs": p.home.nunique(), "after": np.nan,
            "effect": np.exp(b[0]), "low": np.exp(b[0] - 1.96 * e[0]), "high": np.exp(b[0] + 1.96 * e[0])}


def power(u: pd.DataFrame, rises=(0.0, 0.1, 0.2, 0.3), n: int = 200, seed: int = 1) -> pd.DataFrame:
    """What the study could have seen: crowds rebuilt from the model (reshuffled residuals), with a true rise added after."""
    rng, X, y = np.random.default_rng(seed), np.column_stack(_controls(u)), np.log(u.attendance.to_numpy())
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = (y - X @ b) * np.sqrt(len(y) / (len(y) - np.linalg.matrix_rank(X)))
    rows = []
    for rise in rises:
        r = [after_effect(u.assign(attendance=np.exp(X @ b + rng.permutation(res) + np.log1p(rise) * u.after))) for _ in range(n)]
        rows.append({"true_rise": rise, "median_multiplier": np.median([x["effect"] for x in r]), "detected": np.mean([x["low"] > 1 for x in r])})
    return pd.DataFrame(rows)
