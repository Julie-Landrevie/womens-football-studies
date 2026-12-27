"""Study 9, part 2 — Which defensive measure is right, not only reliable?

Three measures that aim at quality, built on the same events as part 1:
- actions against expected: her actions compared with what a player in the same position makes
  when facing the same number of opponent balls in the same zones;
- dribbled past, per 30 minutes of opponent possession;
- danger allowed in her zone: what opponents add to their chance of scoring from the zones she
  usually covers, compared with the league average for the same zones.
And the tools for the two criteria: national-team selection and the xG conceded by the team.
"""
from __future__ import annotations

import numpy as np

NX, NY = 6, 5          # zones, seen by the defending team (x = 0: own goal)


def position_side(position: str) -> tuple[str, bool]:
    """Position without its side, and whether the pitch must be mirrored (right-sided players)."""
    words = position.split()
    return " ".join(w for w in words if w not in ("Left", "Right")), "Right" in words


def zone(x, y):
    return np.clip(np.asarray(x) // (120 / NX), 0, NX - 1).astype(int) * NY + np.clip(np.asarray(y) // (80 / NY), 0, NY - 1).astype(int)


MIRROR = np.arange(NX * NY).reshape(NX, NY)[:, ::-1].ravel()


def zone_rates(actions, exposure, position, team):
    """Rate of actions per opponent ball, by position and zone, without the player’s own team.
    actions, exposure: rows (player-matches) × zones. Returns the rate for each row."""
    pos, team = np.asarray(position), np.asarray(team)
    out = np.zeros_like(exposure, dtype=float)
    for p in np.unique(pos):
        i = np.where(pos == p)[0]
        A, E = actions[i].sum(0), exposure[i].sum(0)
        for t in np.unique(team[i]):
            j = i[team[i] == t]
            e = E - exposure[j].sum(0)
            out[j] = np.divide(A - actions[j].sum(0), e, out=np.zeros(len(e)), where=e > 0)
    return out


def residual(y, groups, covariates=None, w=None):
    """y (rows × measures) minus the weighted mean of each group, then minus the covariates."""
    w = np.ones(len(y)) if w is None else w
    def centre(v):
        tot = np.bincount(groups, w)
        m = np.stack([np.bincount(groups, w * v[:, k]) for k in range(v.shape[1])], 1) / np.maximum(tot, 1e-12)[:, None]
        return v - m[groups]
    y = centre(y)
    if covariates is None:
        return y
    c = centre(covariates)
    k = np.sqrt(w)[:, None]
    return y - c @ np.linalg.lstsq(c * k, y * k, rcond=None)[0]


def selection_gap(z, selected, groups, covariates=None, w=None):
    """Gap in standard deviations between selected and other players of the same group."""
    w = np.ones(len(z)) if w is None else w
    s = selected.astype(float)[:, None]
    r = residual(np.hstack([s, z]), groups, covariates, w)
    spread = (w * r[:, 0] ** 2).sum()                  # 0 when no group holds both kinds of players
    return (w[:, None] * r[:, :1] * r[:, 1:]).sum(0) / (spread if spread > 1e-9 else np.nan)


def holm(p):
    """Holm correction for several tests."""
    p = np.asarray(p, float)
    order, out, top = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (len(p) - rank) * p[i]))
        out[i] = top
    return out
