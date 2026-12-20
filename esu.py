#!/usr/bin/env python3
"""
esu.py — Enhanced Sampling for Uniformity (eSU) Morris screening.

A self-contained Python port of the eSU sampler and the Elementary-Effects (EE)
sensitivity measures/plots from the group's MATLAB package (Chitale et al. 2017;
Khare et al. 2019, J. Hydrol. Eng. 24(1)).

Two stages:
  1. esu_sample(d, r, p) -> r Morris trajectories in the unit cube [0,1]^d, with
     each factor's starting level spread uniformly over the p-level grid (the
     "uniformity" property). map_uniform() maps them to real [lo, hi]; or
     map_sample() maps them through any factor distribution of the MATLAB
     Sampler/Mapper (Uniform, Normal, LogNormal, ..., Nominal, UDiscrete).
  2. elementary_effects(sample, Y, p) + ee_measures() -> per-factor mu*, mu, sigma
     from one scalar model output Y per sample row. ee_plot() draws the mu*-sigma
     and mu-sigma screening figure (Khare 2019 layout).

The sampler is randomized; this reproduces the MATLAB *properties* (uniform level
coverage, the grid step Delta, the EE formula), not byte-identical samples. Pass a
numpy Generator for reproducibility.

Source: the Morris SU (Sampling Uniformity) MATLAB packages (EE Sampler/Mapper and
        EE Sensitivity Measures, 2022), https://abe.ufl.edu/carpena/software/morris-su-sampling/
User guide: docs/eSU_Python_Guide.md (or .pdf).
"""
import csv
import itertools
import math
import warnings
from statistics import NormalDist

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# eSU sampling (unit hypercube)
# --------------------------------------------------------------------------- #
def esu_delta(p):
    """Morris grid step in unit space (= p/(2(p-1)))."""
    return (p / 2.0) / (p - 1.0)


def esu_levels(p):
    """The p grid levels {0, 1/(p-1), ..., 1}."""
    return np.arange(p) / (p - 1.0)


def esu_pgen(r, p, rng):
    """Starting levels for ONE factor: each of the p grid levels appears exactly
    r/p times, in random order (the eSU uniformity property; generalizes the
    hard-coded p4GEN..p16GEN tables)."""
    if r % p != 0:
        raise ValueError(f"r ({r}) must be a multiple of p ({p})")
    col = np.repeat(esu_levels(p), r // p)
    rng.shuffle(col)
    return col


def esu_base_points(d, r, p, rng):
    """r x d matrix of trajectory start points; one independent esu_pgen column
    per factor (port of UNIQ_TRAJ_GEN_CHECK)."""
    return np.column_stack([esu_pgen(r, p, rng) for _ in range(d)])


def esu_perturb_order(d, rng):
    """Random order in which the d factors are perturbed along a trajectory
    (port of UNI_DEL)."""
    order = np.arange(d)
    rng.shuffle(order)
    return order


def esu_traj(base_row, order, p):
    """One (d+1) x d trajectory from a start point and a perturbation order
    (port of TRAJ_GEN): perturb each factor once, in `order`, by +Delta if its
    current value < 0.5 else -Delta (keeps points on the [0,1] grid)."""
    d = base_row.size
    delta = esu_delta(p)
    traj = np.empty((d + 1, d))
    traj[0] = base_row
    for i, j in enumerate(order):
        traj[i + 1] = traj[i]
        traj[i + 1, j] += delta if traj[i, j] < 0.5 else -delta
    return traj


def esu_sample(d, r, p, rng=None):
    """eSU sample: r trajectories stacked into a ((d+1)*r) x d unit-cube matrix.
    r must be even and a multiple of p."""
    rng = np.random.default_rng() if rng is None else rng
    if r % 2 != 0:
        raise ValueError(f"r ({r}) must be even")
    if r % p != 0:
        raise ValueError(f"r ({r}) must be a multiple of p ({p})")
    base = esu_base_points(d, r, p, rng)
    blocks = [esu_traj(base[k], esu_perturb_order(d, rng), p) for k in range(r)]
    return np.vstack(blocks)


def map_uniform(unit, lo, hi):
    """Map unit-cube samples to real ranges, per factor (port of Uniform.m)."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    return lo + (hi - lo) * unit


# --------------------------------------------------------------------------- #
# Factor distributions (port of Fac_Sampler.m and its distribution functions)
# --------------------------------------------------------------------------- #
DISTRIBUTIONS = ("Uniform", "LogUniform", "Log10Uniform", "Normal", "LogNormal",
                 "Exponential", "Weibull", "Beta", "Gamma", "Triangular",
                 "Constant", "Nominal", "UDiscrete", "NUDiscrete")
DEFAULT_TRUNC = (0.001, 0.999)       # SimLab/MATLAB default truncation probabilities


def make_factor(name, dist="Uniform", lo=None, hi=None, p1=None, p2=None, p3=None,
                p4=None, values=None, weights=None, trunc=DEFAULT_TRUNC):
    """One factor description (a dict) for map_sample(). The arguments are the
    columns of an extended factors.csv (see the user guide, Section 6):

      Uniform, LogUniform, Log10Uniform  lo, hi
      Normal, LogNormal   p1 = mean, p2 = std (of ln x for LogNormal),
                          p3, p4 = lower/upper truncation probability
      Exponential         p1 = lambda (rate), p2 = shift, p3 = upper trunc. prob.
      Weibull             p1 = shape, p2 = scale, p3 = shift, p4 = upper trunc. prob.
      Gamma               p1 = shape, p2 = lambda (rate), p3 = shift, p4 = upper trunc.
      Beta                p1 = alpha, p2 = beta, lo, hi
      Triangular          lo, hi, p1 = peak (mode)
      Constant            p1 = value
      Nominal, UDiscrete  values (categories; equal probability)
      NUDiscrete          values, weights (probabilities)
    Missing truncation probabilities take `trunc`; a missing shift is 0."""
    canon = {d.lower(): d for d in DISTRIBUTIONS}
    key = (dist or "Uniform").strip().lower()
    if key not in canon:
        raise ValueError(f"factor {name}: unknown distribution '{dist}' "
                         f"(use one of {', '.join(DISTRIBUTIONS)})")
    dist = canon[key]

    def need(**kw):
        miss = [k for k, v in kw.items() if v is None]
        if miss:
            raise ValueError(f"factor {name} ({dist}): missing {', '.join(miss)}")
        return [float(v) for v in kw.values()]

    def opt(v, default):
        return float(default if v is None else v)

    f = {"name": str(name), "dist": dist}
    if dist in ("Uniform", "LogUniform", "Log10Uniform"):
        a, b = need(lo=lo, hi=hi)
        f["intervals"] = [[a, b, 1.0]]
    elif dist in ("Normal", "LogNormal"):
        f["mu"], f["sd"] = need(p1=p1, p2=p2)
        f["plo"], f["phi"] = opt(p3, trunc[0]), opt(p4, trunc[1])
    elif dist == "Exponential":
        (f["lam"],) = need(p1=p1)
        f["shift"], f["phi"] = opt(p2, 0), opt(p3, trunc[1])
    elif dist == "Weibull":
        f["shape"], f["scale"] = need(p1=p1, p2=p2)
        f["shift"], f["phi"] = opt(p3, 0), opt(p4, trunc[1])
    elif dist == "Gamma":
        f["shape"], f["rate"] = need(p1=p1, p2=p2)
        f["shift"], f["phi"] = opt(p3, 0), opt(p4, trunc[1])
    elif dist == "Beta":
        f["a"], f["b"], f["lo"], f["hi"] = need(p1=p1, p2=p2, lo=lo, hi=hi)
    elif dist == "Triangular":
        f["lo"], f["peak"], f["hi"] = need(lo=lo, p1=p1, hi=hi)
        f["plo"], f["phi"] = float(trunc[0]), float(trunc[1])
    elif dist == "Constant":
        (f["value"],) = need(p1=p1)
    else:                                              # Nominal, UDiscrete, NUDiscrete
        if not values:
            raise ValueError(f"factor {name} ({dist}): missing values")
        f["values"] = [float(v) for v in values]
        if dist == "NUDiscrete":
            if not weights or len(weights) != len(values):
                raise ValueError(f"factor {name} (NUDiscrete): give one weight per value")
            f["weights"] = [float(w) for w in weights]
    check_factor(f)
    return f


def check_factor(f):
    """Raise ValueError if the parameters of factor dict `f` are not valid."""
    n, d = f["name"], f["dist"]

    def bad(msg):
        raise ValueError(f"factor {n} ({d}): {msg}")
    for a, b, w in f.get("intervals", []):
        if not b > a:
            bad(f"hi ({b}) must be larger than lo ({a})")
        if d != "Uniform" and a <= 0:
            bad("lo must be > 0 for a log-uniform range")
    if "intervals" in f and abs(sum(w for _, _, w in f["intervals"]) - 1) > 1e-6:
        bad("the interval weights must add up to 1")
    if "plo" in f and not 0 <= f["plo"] < f["phi"] <= 1:
        bad("truncation probabilities must satisfy 0 <= lower < upper <= 1")
    if "phi" in f and not 0 < f["phi"] <= 1:
        bad("the upper truncation probability must be in (0, 1]")
    if d in ("Normal", "LogNormal") and not f["sd"] > 0:
        bad("std must be > 0")
    if d in ("Normal", "LogNormal") and (f["plo"] == 0 or f["phi"] == 1):
        bad("truncation must be inside (0, 1): the tails are infinite")
    if d in ("Exponential", "Weibull", "Gamma") and f["phi"] == 1:
        bad("upper truncation must be < 1: the tail is infinite")
    for k in ("lam", "shape", "scale", "rate", "a", "b"):
        if k in f and not f[k] > 0:
            bad(f"{k} must be > 0")
    if d in ("Beta", "Triangular") and not f["hi"] > f["lo"]:
        bad("hi must be larger than lo")
    if d == "Triangular" and not f["lo"] <= f["peak"] <= f["hi"]:
        bad("the peak must be between lo and hi")
    if "values" in f and len(f["values"]) < 2:
        bad("give at least 2 values")
    if "weights" in f and abs(sum(f["weights"]) - 1) > 1e-6:
        bad("the weights must add up to 1")


def _discrete(u, values, weights):
    """Port of Discrete.m: value whose cumulative-probability bin holds u."""
    cum = np.cumsum(weights)
    k = np.searchsorted(cum, u, side="right")          # first cum > u
    return np.asarray(values, float)[np.minimum(k, len(values) - 1)]


def _intervals(u, intervals, kind):
    """Port of Uniform.m / LogUniform.m / Log10Uniform.m with weighted intervals."""
    lo, hi, w = (np.array(c, float) for c in zip(*intervals))
    cum = np.cumsum(w)
    side = "right" if kind == "Uniform" else "left"   # MATLAB uses > and >= here
    k = np.minimum(np.searchsorted(cum, u, side=side), len(w) - 1)
    t = (u - (cum[k] - w[k])) / w[k]                  # position inside interval k
    if kind == "Uniform":
        return lo[k] + (hi[k] - lo[k]) * t
    return lo[k] * np.exp((np.log(hi[k]) - np.log(lo[k])) * t)   # same for log10


def map_factor(u, f):
    """Map unit values u (one column) through the distribution of factor dict f,
    with the same formulas as the MATLAB Sampler/Mapper. Nominal factors and
    UDiscrete factors with more than 2 values need the trajectory structure, so
    map_sample() handles them; here they use the simple discrete mapping."""
    u = np.asarray(u, float)
    d = f["dist"]
    if d in ("Uniform", "LogUniform", "Log10Uniform"):
        return _intervals(u, f["intervals"], d)
    if d in ("Normal", "LogNormal"):
        q = f["plo"] + (f["phi"] - f["plo"]) * u
        z = np.array([NormalDist().inv_cdf(v) for v in q.ravel()]).reshape(q.shape)
        x = f["mu"] + f["sd"] * z
        return np.exp(x) if d == "LogNormal" else x
    if d == "Exponential":
        return f["shift"] - np.log(1 - u * f["phi"]) / f["lam"]
    if d == "Weibull":
        return f["shift"] + f["scale"] * (-np.log(1 - u * f["phi"])) ** (1 / f["shape"])
    if d in ("Gamma", "Beta"):
        try:
            from scipy.special import betaincinv, gammaincinv
        except ImportError as e:
            raise ImportError(f"the {d} distribution needs scipy: "
                              "pip install scipy") from e
        if d == "Gamma":
            return f["shift"] + gammaincinv(f["shape"], u * f["phi"]) / f["rate"]
        return f["lo"] + (f["hi"] - f["lo"]) * betaincinv(f["a"], f["b"], u)
    if d == "Triangular":
        a, c, b = f["lo"], f["peak"], f["hi"]
        q = f["plo"] + (f["phi"] - f["plo"]) * u
        left = a + np.sqrt(q * (b - a) * (c - a))
        right = b - np.sqrt((1 - q) * (b - a) * (b - c))
        return np.where(q < (c - a) / (b - a), left, right)
    if d == "Constant":
        return np.full(u.shape, f["value"])
    n = len(f["values"])
    w = f.get("weights", [1.0 / n] * n)
    return _discrete(u, f["values"], w)


def _uses_pairs(f):
    """True for factors that MATLAB samples as category pairs on each trajectory
    (CATEGORICAL.m, UDisEven.m, UDisOdd.m): Nominal or UDiscrete with > 2 values."""
    return f["dist"] in ("Nominal", "UDiscrete") and len(f["values"]) > 2


def _category_pairs(f):
    """(start, end) category numbers (1-based) used on the trajectories."""
    n = len(f["values"])
    if f["dist"] == "Nominal":                         # CATEGORICAL.m: all pairs
        Y, swap = list(itertools.combinations(range(1, n + 1), 2)), True
    elif n % 2 == 0:                                   # UDisEven.m: c <-> c +/- n/2
        Y = [(c, c + n // 2 if c <= n // 2 else c - n // 2) for c in range(1, n + 1)]
        swap = True
    else:                                              # UDisOdd.m: 2 pairs per category
        Y, h, H = [], n // 2, (n + 1) // 2
        for c in range(1, n + 1):
            if c < (n + 1) / 2:
                Y += [(c, c + h), (c, c + H)]
            elif c == (n + 1) / 2:
                Y += [(c, c + h), (c, c - h)]
            else:
                Y += [(c, c - h), (c, c - H)]
        swap = False
    if swap:                                           # every 2nd pair reversed
        Y = [(b, a) if i % 2 else (a, b) for i, (a, b) in enumerate(Y)]
    return Y


def r_multiple(factors, p):
    """r at which every category pair is used the same number of times: lcm of p
    and the number of category pairs of each Nominal/UDiscrete factor with > 2
    values (the rule of Fac_Sampler.m). Not required: with any r (even, a
    multiple of p) the balanced sampler of map_sample() uses the categories
    equally; only the pairs are then used once more or once less."""
    m = p
    for f in factors:
        if _uses_pairs(f):
            m = math.lcm(m, len(_category_pairs(f)))
    return m


def _pick_pairs(f, r, rng):
    """r category pairs (r x 2, 1-based) from the pairs of factor f: every pair
    r // npairs times, then the rest chosen one by one so that the categories
    are used as equally as possible (ties broken at random)."""
    Y = np.array(_category_pairs(f))
    q, rest = divmod(r, len(Y))
    use = np.bincount(np.tile(Y, (q, 1)).ravel(), minlength=len(f["values"]) + 1)
    use = use.astype(float)
    free = np.ones(len(Y), bool)
    extra = []
    for _ in range(rest):
        c = np.flatnonzero(free)
        ua, ub = use[Y[c, 0]], use[Y[c, 1]]
        k = c[np.lexsort((rng.random(len(c)), ua + ub, np.maximum(ua, ub)))[0]]
        free[k] = False
        use[Y[k]] += 1
        extra.append(k)
    for _ in range(len(Y)):                             # repair: move one use from the
        u = use[1:]                                     # most to the least used category
        hi, lo = int(np.argmax(u)) + 1, int(np.argmin(u)) + 1
        if u.max() - u.min() <= 1:
            break
        move = None
        for i, k in enumerate(extra):
            if hi in Y[k]:
                x = Y[k][1] if Y[k][0] == hi else Y[k][0]
                c = np.flatnonzero(free & (((Y[:, 0] == lo) & (Y[:, 1] == x))
                                           | ((Y[:, 0] == x) & (Y[:, 1] == lo))))
                if len(c):
                    move = (i, k, c[0])
                    break
        if move is None:
            break
        i, k, k2 = move
        free[k], free[k2] = True, False
        use[Y[k]] -= 1
        use[Y[k2]] += 1
        extra[i] = k2
    return np.vstack([np.tile(Y, (q, 1)), Y[extra]]).astype(int)


def _assign_pairs(P, s, L, ncat, rng, n_cand=64, sweeps=50):
    """Place the pairs P (r x 2) on the r trajectories and choose their direction
    so that every category gets about the same number of model runs.

    s[t] is the number of points of trajectory t before the factor's step, so
    the first category of a pair fills s[t] runs and the second L - s[t] runs.
    Starts from a random placement, then a local search flips the direction of
    a trajectory's pair, or swaps the pairs of two trajectories, while this
    lowers the sum of squared deviations of the run counts. The set of pairs
    (so the number of elementary effects of each category) does not change."""
    r = len(s)
    P = P[rng.permutation(r)]
    flip = rng.random(r) < 0.5
    A = np.where(flip, P[:, 1], P[:, 0])               # category before the step
    B = np.where(flip, P[:, 0], P[:, 1])               # category after the step
    lo = s.astype(float)
    hi = L - lo
    D = (np.bincount(A, lo, ncat) + np.bincount(B, hi, ncat)) - r * L / (ncat - 1)
    D[0] = 0.0                                          # categories are 1-based
    for _ in range(sweeps):
        better = False
        for t in rng.permutation(r):
            v = hi[t] - lo[t]                           # flip the direction of t
            if 2 * v * (D[A[t]] - D[B[t]]) + 2 * v * v < -1e-9:
                D[A[t]] += v
                D[B[t]] -= v
                A[t], B[t] = B[t], A[t]
                better = True
            if r < 2:
                continue
            u = rng.choice(r - 1, min(r - 1, n_cand), replace=False)
            u = u + (u >= t)                            # other trajectories
            m = len(u)
            old_c = np.column_stack([np.full(m, A[t]), np.full(m, B[t]), A[u], B[u]])
            old_v = -np.column_stack([np.full(m, lo[t]), np.full(m, hi[t]), lo[u], hi[u]])
            best = (-1e-9, None)
            for ft in (False, True):                    # direction of u's pair at t
                for fu in (False, True):                # direction of t's pair at u
                    xt, yt = (B[u], A[u]) if ft else (A[u], B[u])
                    xu, yu = (B[t], A[t]) if fu else (A[t], B[t])
                    cats = np.column_stack([old_c, xt, yt, np.full(m, xu), np.full(m, yu)])
                    vals = np.column_stack([old_v, np.full(m, lo[t]), np.full(m, hi[t]),
                                            lo[u], hi[u]])
                    same = cats[:, :, None] == cats[:, None, :]
                    dss = (2 * (D[cats] * vals).sum(1)
                           + (same * vals[:, :, None] * vals[:, None, :]).sum((1, 2)))
                    k = int(np.argmin(dss))
                    if dss[k] < best[0]:
                        best = (dss[k], (u[k], xt[k], yt[k], xu, yu))
            if best[1] is not None:
                uk, xt, yt, xu, yu = best[1]
                for c, w in ((A[t], -lo[t]), (B[t], -hi[t]), (A[uk], -lo[uk]), (B[uk], -hi[uk]),
                             (xt, lo[t]), (yt, hi[t]), (xu, lo[uk]), (yu, hi[uk])):
                    D[c] += w
                A[t], B[t], A[uk], B[uk] = xt, yt, xu, yu
                better = True
        if not better:
            break
    return np.column_stack([A, B])


def map_sample(unit, factors, p, rng=None):
    """Map an eSU unit sample to real factor values (port of Fac_Sampler.m).

    unit     ((d+1)*r) x d sample from esu_sample()
    factors  list of d factor dicts (make_factor(), read_factors())
    Returns (real, ee_mul, nominal):
      real     the sample in real units, same shape as unit
      ee_mul   d x r multipliers for the elementary effects (1 except for
               UDiscrete factors with > 2 values, as in *_FacSamChar.txt)
      nominal  boolean mask of Nominal factors (their EEs are used as |EE|)
    Pass all three to elementary_effects() with the real sample.

    Nominal and UDiscrete factors with > 2 values use the category pairs of
    CATEGORICAL.m and UDisEven/UDisOdd.m: each trajectory gets one pair, and the
    factor takes the first category before its step and the second after it.
    The sampler is balanced (it replaces the random choice of pairs of the
    MATLAB code): the pairs are chosen so that every category is in about the
    same number of trajectories (elementary effects), and they are placed on the
    trajectories, in the direction that makes the number of model runs of every
    category about the same (_pick_pairs, _assign_pairs)."""
    rng = np.random.default_rng() if rng is None else rng
    unit = np.asarray(unit, float)
    n, d = unit.shape
    if len(factors) != d:
        raise ValueError(f"{len(factors)} factors but the sample has {d} columns")
    L = d + 1
    r = n // L
    real = np.empty_like(unit)
    ee_mul = np.ones((d, r))
    nominal = np.array([f["dist"] == "Nominal" for f in factors])
    for j, f in enumerate(factors):
        if not _uses_pairs(f):
            real[:, j] = map_factor(unit[:, j], f)
            continue
        blocks = unit[:, j].reshape(r, L)
        after = blocks != blocks[:, :1]                 # points after the factor's step
        s = after.argmax(axis=1)                        # points before the step
        vals = np.asarray(f["values"], float)
        AB = _assign_pairs(_pick_pairs(f, r, rng), s, L, len(vals) + 1, rng)
        real[:, j] = np.where(after, vals[AB[:, 1:] - 1], vals[AB[:, :1] - 1]).ravel()
        if f["dist"] == "UDiscrete":
            ee_mul[j] = esu_delta(p) / (np.abs(AB[:, 0] - AB[:, 1]) / (len(vals) - 1))
    return real, ee_mul, nominal


def read_fac(path):
    """Factor dicts from a SimLab/MATLAB .fac file (the input of Fac_Sampler.m)."""
    lines = [ln.strip() for ln in open(path, encoding="utf-8-sig", errors="replace")]
    lines = [ln for ln in lines if ln]
    trunc = tuple(float(v) for v in lines[1].split()[:2])
    nfac = int(lines[2].split()[0])
    pos = 3
    factors = []

    def numbers(k):
        nonlocal pos
        out = []
        while len(out) < k:
            out += [float(v) for v in lines[pos].split()]
            pos += 1
        if len(out) != k:
            raise ValueError(f"{path}: unexpected numbers near line '{lines[pos - 1]}'")
        return out
    for _ in range(nfac):
        dist, name = lines[pos], lines[pos + 1]
        pos += 2
        canon = {d.lower(): d for d in DISTRIBUTIONS}
        if dist.lower() not in canon:
            prev = f" after factor {factors[-1]['name']}" if factors else ""
            raise ValueError(f"{path}: expected a distribution name{prev} but found "
                             f"'{dist}' (check the number of values or intervals of "
                             f"the factor before it)")
        dist = canon[dist.lower()]
        if dist in ("Uniform", "LogUniform", "Log10Uniform"):
            k = int(numbers(2)[1])
            iv = numbers(3 * k)
            f = {"name": name, "dist": dist,
                 "intervals": [iv[3 * i:3 * i + 3] for i in range(k)]}
            check_factor(f)
        elif dist in ("Nominal", "UDiscrete", "NUDiscrete"):
            k = int(numbers(2)[1])
            el = numbers(3 * k)
            values, weights = el[0::3], el[2::3]
            f = make_factor(name, dist, values=values,
                            weights=weights if dist == "NUDiscrete" else None)
        else:
            npar = {"Constant": 1, "Triangular": 3, "Exponential": 3}.get(dist, 4)
            v = numbers(1 + npar)[1:]
            if dist == "Constant":
                f = make_factor(name, dist, p1=v[0])
            elif dist == "Triangular":                 # imin, ipeak, imax
                f = make_factor(name, dist, lo=v[0], p1=v[1], hi=v[2], trunc=trunc)
            elif dist == "Beta":                       # alpha, beta, lo, hi
                f = make_factor(name, dist, p1=v[0], p2=v[1], lo=v[2], hi=v[3])
            elif dist == "Exponential":                # lambda, shift, upper trunc.
                f = make_factor(name, dist, p1=v[0], p2=v[1], p3=v[2])
            else:                                      # Normal, LogNormal, Weibull, Gamma
                f = make_factor(name, dist, p1=v[0], p2=v[1], p3=v[2], p4=v[3])
        factors.append(f)
    return factors


def read_factors_csv(path):
    """Factor dicts from a CSV file: header row, then one row per factor.
    Columns: name, and as needed dist, lo, hi, p1..p4, values, weights
    (values and weights separated by ';'). Without 'dist' the factor is Uniform,
    so the old name,lo,hi files still work."""
    # utf-8-sig: accept the byte-order mark that Excel writes in "CSV UTF-8" files
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        rd.fieldnames = [c.strip().lower() for c in rd.fieldnames or []]
        if "name" not in rd.fieldnames:
            raise ValueError(f"{path}: the first row must be a header with a 'name' "
                             f"column, e.g. name,lo,hi (found: {','.join(rd.fieldnames)})")
        rows = [r for r in rd if (r.get("name") or "").strip()]
    if not rows:
        raise ValueError(f"{path}: no factor rows found")

    def cell(r, k):
        v = (r.get(k) or "").strip()
        return v if v else None

    def nums(r, k):
        v = cell(r, k)
        return [float(x) for x in v.replace(";", " ").split()] if v else None
    factors = []
    for r in rows:
        try:
            factors.append(make_factor(
                r["name"].strip(), cell(r, "dist") or "Uniform",
                lo=cell(r, "lo"), hi=cell(r, "hi"), p1=cell(r, "p1"), p2=cell(r, "p2"),
                p3=cell(r, "p3"), p4=cell(r, "p4"),
                values=nums(r, "values"), weights=nums(r, "weights")))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
    return factors


def read_factors(path):
    """Factor dicts from a .fac file (MATLAB/SimLab format) or a CSV file."""
    return read_fac(path) if str(path).lower().endswith(".fac") else read_factors_csv(path)


# --------------------------------------------------------------------------- #
# Elementary-effects measures
# --------------------------------------------------------------------------- #
def elementary_effects(sample, Y, p, ee_mul=None, nominal=None):
    """EE matrix (d x r) from a sample (unit OR real — only each step's sign is
    used) and one scalar output Y per sample row (port of Morris_Measures.m and
    EE_SenMea_Calc.m). With non-uniform factors from map_sample(), pass the real
    sample and its ee_mul and nominal: EE is multiplied by ee_mul, and the EEs of
    Nominal factors are used as |EE| (their order has no meaning).
    A factor that does not change on a trajectory (Constant, or a discrete value
    that stays the same) gets EE = 0, as in MATLAB. Non-finite outputs propagate
    to NaN EEs, excluded by the nan-aware measures.
    """
    sample = np.asarray(sample, float)
    Y = np.asarray(Y, float)
    n, d = sample.shape
    r = n // (d + 1)
    delta = esu_delta(p)
    EE = np.zeros((d, r))
    for i in range(r):
        s = sample[i * (d + 1):(i + 1) * (d + 1)]
        y = Y[i * (d + 1):(i + 1) * (d + 1)]
        for ii in range(d):
            diff = s[ii + 1] - s[ii]
            for j in np.nonzero(diff)[0]:             # the factor that moved
                EE[j, i] = np.sign(diff[j]) * (y[ii + 1] - y[ii]) / delta
    if ee_mul is not None:
        EE = EE * np.asarray(ee_mul, float)
    if nominal is not None:
        nominal = np.asarray(nominal, bool)
        EE[nominal] = np.abs(EE[nominal])
    return EE


def ee_measures(EE):
    """Per-factor (mu_star, mu, sigma): mean|EE|, mean EE, std EE (sample std,
    ddof=1, matching MATLAB std; nan-aware)."""
    mu_star = np.nanmean(np.abs(EE), axis=1)
    mu = np.nanmean(EE, axis=1)
    sigma = np.nanstd(EE, axis=1, ddof=1)
    return mu_star, mu, sigma


def monotonic_mask(mu_star, mu):
    """True where mu* == |mu| exactly, i.e. all EEs share one sign (perfectly
    monotonic / additive factor) — same test as the MATLAB 'Monotnic' flag."""
    return mu_star == np.abs(mu)


def bootstrap_ci(x, stat, n=100, alpha=0.05, rng=None):
    """Percentile bootstrap CI for `stat` over finite values of x. Approximates
    MATLAB bootci's default (BCa) for the plot error bars; the point measures
    themselves are exact."""
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (np.nan, np.nan)
    boots = np.array([stat(rng.choice(x, x.size, replace=True)) for _ in range(n)])
    return tuple(np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def format_measures(labels, mu_star, mu, sigma):
    """Text table with the MATLAB EE_Measures.txt columns. The columns line up
    for any label length."""
    labels = [str(s) for s in labels]
    w = max([len("facname")] + [len(s) for s in labels])
    mono = monotonic_mask(mu_star, mu)
    out = [f"{'facname':<{w}}  {'mu*':>11}  {'mu':>11}  {'sigma':>11}  Monotonic  Interactions"]
    for i, lab in enumerate(labels):
        inter = "Y" if mu_star[i] <= sigma[i] else "N"
        out.append(f"{lab:<{w}}  {mu_star[i]:11.4e}  {mu[i]:11.4e}  {sigma[i]:11.4e}  "
                   f"{'Y' if mono[i] else 'N':^9}  {inter:^12}".rstrip())
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Screening plot (Khare 2019 mu*-sigma / mu-sigma)
# --------------------------------------------------------------------------- #
def ee_plot(mu_star, mu, sigma, EE, labels, title, out_png, n_label=None,
            label_mask=None, rng=None):
    """Two-panel EE screening figure (port of EE_plots.m, R1):
      left  : mu* vs sigma, with the mu*=sigma (1:1) threshold
      right : mu  vs sigma, with the mu = +/-2 sigma/sqrt(r) (2*SEM) lines
    Monotonic factors (mu*=|mu|) are filled circles, others asterisks; golden
    bars show bootstrap 95% CIs on both axes. Saves `out_png`.
    A factor with fewer than 3 finite EEs gets no bars: a bootstrap CI from
    1 or 2 values is not meaningful (a warning gives the number of such factors).

    Which factors are annotated: if `label_mask` (a boolean array over factors)
    is given, only those are labelled (e.g. the important factors kept for
    calibration) — the rest are drawn as unlabelled symbols; otherwise the
    top-`n_label` factors by mu* are labelled."""
    rng = np.random.default_rng() if rng is None else rng
    mu_star = np.asarray(mu_star, float)
    mu = np.asarray(mu, float)
    sigma = np.asarray(sigma, float)
    labels = list(labels)
    d = len(labels)
    r = EE.shape[1]
    mono = monotonic_mask(mu_star, mu)

    order = np.argsort(mu_star)[::-1]            # most important first
    if label_mask is not None:
        label_mask = np.asarray(label_mask, bool)
        lbl_idx = [j for j in order if label_mask[j]]
    else:
        lbl_idx = list(order[:(d if n_label is None else n_label)])

    # bootstrap CIs (asymmetric, as half-widths) per factor. The half-widths
    # are clipped at 0: with few EEs, or with measures read back rounded from
    # a file, a CI bound can fall a little inside the point estimate.
    musL = np.full(d, np.nan); musU = np.full(d, np.nan)
    muL = np.full(d, np.nan); muU = np.full(d, np.nan)
    sigL = np.full(d, np.nan); sigU = np.full(d, np.nan)
    nfin = np.isfinite(EE).sum(axis=1)
    for j in np.flatnonzero(nfin >= 3):
        lo, hi = bootstrap_ci(np.abs(EE[j]), np.mean, rng=rng)
        musL[j], musU[j] = mu_star[j] - lo, hi - mu_star[j]
        lo, hi = bootstrap_ci(EE[j], np.mean, rng=rng)
        muL[j], muU[j] = mu[j] - lo, hi - mu[j]
        lo, hi = bootstrap_ci(EE[j], lambda v: np.std(v, ddof=1), rng=rng)
        sigL[j], sigU[j] = sigma[j] - lo, hi - sigma[j]
    musL, musU, muL, muU, sigL, sigU = (np.maximum(np.nan_to_num(a), 0)
                                        for a in (musL, musU, muL, muU, sigL, sigU))
    if (nfin < 3).any():
        warnings.warn(f"ee_plot: {(nfin < 3).sum()} of {d} factors have fewer than "
                      "3 finite elementary effects; they are drawn without CI bars")

    gold = "#EDB120"
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 6.2))

    # ---- left: mu* - sigma ----
    dmax = np.nanmax([np.nanmax(mu_star + musU),
                      np.nanmax(sigma + sigU)]) * 1.3
    dmax = dmax if np.isfinite(dmax) and dmax > 0 else 1.0
    axL.errorbar(mu_star, sigma, xerr=[musL, musU],
                 yerr=[sigL, sigU],
                 fmt="none", ecolor=gold, lw=1, zorder=1)
    axL.scatter(mu_star[~mono], sigma[~mono], marker="*", c="b", s=55,
                label="non-monotonic", zorder=2)
    axL.scatter(mu_star[mono], sigma[mono], marker="o", c="r", s=30,
                label="monotonic", zorder=2)
    g = np.linspace(0, dmax / 1.2, 50)
    axL.plot(g, g, "--k", lw=1, label=r"threshold $\mu^*=\sigma$")
    for j in lbl_idx:
        axL.annotate(labels[j], (mu_star[j], sigma[j]), fontsize=7,
                     ha="left", va="bottom")
    axL.set_xlim(0, dmax); axL.set_ylim(0, dmax)
    axL.set_xlabel(r"$\mu^*$", fontsize=13); axL.set_ylabel(r"$\sigma$", fontsize=13)
    axL.set_title(f"{title}  —  $\\mu^*$ vs $\\sigma$")
    axL.grid(True, color="#eee"); axL.legend(loc="upper right", fontsize=8)

    # ---- right: mu - sigma ----
    dr = np.nanmax([np.nanmax(np.abs(mu) + muU),
                    np.nanmax(sigma + sigU)]) * 1.3
    dr = dr if np.isfinite(dr) and dr > 0 else 1.0
    axR.errorbar(mu, sigma, xerr=[muL, muU],
                 yerr=[sigL, sigU],
                 fmt="none", ecolor=gold, lw=1, zorder=1)
    axR.scatter(mu[~mono], sigma[~mono], marker="*", c="b", s=55,
                label="non-monotonic", zorder=2)
    axR.scatter(mu[mono], sigma[mono], marker="o", c="r", s=30,
                label="monotonic", zorder=2)
    sem = 2.0 / np.sqrt(r)
    f = np.linspace(0, dr, 50)
    axR.plot(sem * f, f, "--k", lw=1, label=r"$\mu=\pm2\,\sigma/\sqrt{r}$")
    axR.plot(-sem * f, f, "--k", lw=1)
    for j in lbl_idx:
        axR.annotate(labels[j], (mu[j], sigma[j]), fontsize=7, ha="left", va="bottom")
    axR.set_xlim(-dr, dr); axR.set_ylim(0, dr)
    axR.set_xlabel(r"$\mu$", fontsize=13); axR.set_ylabel(r"$\sigma$", fontsize=13)
    axR.set_title(f"{title}  —  $\\mu$ vs $\\sigma$")
    axR.grid(True, color="#eee"); axR.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png
