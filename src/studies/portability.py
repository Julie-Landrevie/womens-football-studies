"""Study 10 — When a player changes team, which statistics follow her?

Each statistic is a gap to the average of the same role in the same competition, in standard
deviations of that role. Three questions:
1. Share taken from the new team: when a player changes club, how much of the gap between her old and
   her new teammates shows up in her own numbers? 0 = the statistic stays hers, 1 = she takes the level
   of the team.
2. Players who stayed against players who left: is a season followed by a similar one?
3. Club against national team.

Noise is removed by never multiplying two numbers that share the same matches or the same teammates:
matches are split into random halves, teammates into random groups.
"""
from __future__ import annotations

import numpy as np

FAMILIES = {
    "passing": ["passes", "passes_completed", "progressive_passes", "passes_into_box", "long_passes", "crosses"],
    "carrying": ["carries", "progressive_carries", "dribbles", "successful_dribbles", "ball_losses"],
    "attacking": ["shots", "xg", "shot_assists"],
    "defending": ["pressures", "tackles", "interceptions", "recoveries", "clearances", "blocks"],
    "duels and fouls": ["aerial_duels", "aerial_duels_won", "fouls_committed", "fouls_won"],
}


def total(index, values, n):
    """Column sums of `values` for each value of `index`."""
    return np.stack([np.bincount(index, values[:, k], n) for k in range(values.shape[1])], 1)


def divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def standard_gaps(num, den, cell, role, unit, eligible):
    """Rows of numerators turned into gaps to the average of their cell (role × competition), in standard
    deviations of the role (also returned). Dividing a sum of rows by the sum of `den` gives the player’s level."""
    base = divide(total(cell, num, cell.max() + 1), total(cell, den, cell.max() + 1))
    gap = num - base[cell] * den
    n = unit.max() + 1
    level = divide(total(unit, gap, n), total(unit, den, n))
    role_of = np.zeros(n, int)
    role_of[unit] = role
    sd = np.stack([np.nanstd(level[eligible & (role_of == r)], axis=0) for r in range(role.max() + 1)])
    return gap / sd[role], sd


def split_levels(gap, den, unit, team, match, n_splits=100, seed=1):
    """For each split of the matches: level of each player-season in each half (units × 2 × stats), and
    level of her teammates, herself left out, in two random groups and two halves (units × 2 × 2 × stats).
    `team`: team-season of each row; `match`: match of the team-season."""
    rng, n, nt, s = np.random.default_rng(seed), unit.max() + 1, team.max() + 1, gap.shape[1]
    team_of = np.zeros(n, int)
    team_of[unit] = team
    first_team = np.zeros(match.max() + 1, int)
    first_team[match] = team
    for _ in range(n_splits):
        order = np.lexsort((rng.random(len(first_team)), first_team))      # half of the matches of each team
        size = np.bincount(first_team, minlength=nt)
        start = np.concatenate([[0], np.cumsum(size)[:-1]])
        rank = np.empty(len(order), int)
        rank[order] = np.arange(len(order))
        half = (rank - start[first_team] >= size[first_team] // 2).astype(int)[match]
        order = np.lexsort((rng.random(n), team_of))                       # half of the players of each team
        group = np.empty(n, int)
        group[order] = np.arange(n) % 2
        g, d = (total(unit * 2 + half, v, 2 * n).reshape(n, 2, s) for v in (gap, den))
        G, D = np.zeros((nt, 2, 2, s)), np.zeros((nt, 2, 2, s))
        np.add.at(G, (team_of, group), g)
        np.add.at(D, (team_of, group), d)
        Gu, Du = G[team_of], D[team_of]
        i = np.arange(n)
        Gu[i, group] -= g
        Du[i, group] -= d
        yield divide(g, d), divide(Gu, np.where(Du > 1e-9, Du, 0))


def moments(splits, a, b):
    """Averages over the splits, for pairs of player-seasons (a, b), of everything the estimates need."""
    out, k = {}, 0
    for y, T in splits:
        dy, dT = y[b] - y[a], T[b] - T[a]
        now = {"dy_dT": np.nanmean([dy[:, h] * dT[:, g, 1 - h] for h in (0, 1) for g in (0, 1)], 0),
               "dT_dT": np.nanmean([dT[:, 0, h] * dT[:, 1, 1 - h] for h in (0, 1)], 0),
               "dy": dy.mean(1), "dT": dT.mean((1, 2)),
               "ab": np.nanmean([y[a, h] * y[b, j] for h in (0, 1) for j in (0, 1)], 0),
               "aa": y[a, 0] * y[a, 1], "bb": y[b, 0] * y[b, 1], "a": np.nanmean(y[a], 1), "b": np.nanmean(y[b], 1)}
        for q, v in now.items():
            s, c = out.setdefault(q, [np.zeros(v.shape), np.zeros(v.shape)])
            ok = np.isfinite(v)
            s[ok] += v[ok]
            c += ok
        k += 1
    return {q: s / np.maximum(c, 1) for q, (s, c) in out.items()}


def _cov(m, product, x, y, w):
    mean = lambda v: (w[:, None] * v).sum(0) / w.sum()
    return mean(m[product]) - mean(m[x]) * mean(m[y])


def share_taken(m, w, families):
    """Share of the team gap found in the player’s own change: by statistic, then by family
    (covariances added over the statistics of the family)."""
    c, v = _cov(m, "dy_dT", "dy", "dT", w), _cov(m, "dT_dT", "dT", "dT", w)
    return np.append(c / v, [c[f].sum() / v[f].sum() for f in families])


def team_gap(m, w, families):
    """Variance of the change of level between the two teams, free of noise and of her own part."""
    v = _cov(m, "dT_dT", "dT", "dT", w)
    return np.append(v, [v[f].sum() for f in families])


def repeat(m, w, families):
    """Correlation between the two seasons, freed from match-to-match noise."""
    c, va, vb = _cov(m, "ab", "a", "b", w), _cov(m, "aa", "a", "a", w), _cov(m, "bb", "b", "b", w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.append(c / np.sqrt(va * vb), [c[f].sum() / np.sqrt(va[f].sum() * vb[f].sum()) for f in families])


def match_weights(gap_years, reference):
    """Weights that give the other pairs the same time gaps as the reference pairs."""
    w = np.ones(len(gap_years))
    for g in np.unique(gap_years):
        i = gap_years == g
        n = (i & ~reference).sum()
        w[i & ~reference] = (i & reference).sum() / n if n else 0
    return w
