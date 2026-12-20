#!/usr/bin/env python3
"""
test_esu.py — structural tests for the eSU sampler in esu.py.

eSU is randomized, so we can't reproduce MATLAB's exact samples; instead we check
the *properties* the method guarantees: uniform level coverage, the grid step
Delta, exactly one factor moved per trajectory step, and that the EE estimator
recovers a known linear model's effects (mu* = |slope|, sigma = 0).

Usage:  python tests/test_esu.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import esu


def test_pgen_uniformity():
    rng = np.random.default_rng(1)
    for p, r in [(4, 20), (8, 16), (12, 12), (6, 12)]:
        col = esu.esu_pgen(r, p, rng)
        levels, counts = np.unique(np.round(col, 12), return_counts=True)
        assert len(levels) == p, f"p={p}: got {len(levels)} distinct levels"
        assert np.all(counts == r // p), f"p={p} r={r}: level counts {counts} != {r//p}"
        assert np.allclose(levels, esu.esu_levels(p)), "levels off the grid"


def test_sample_shape_and_bounds():
    rng = np.random.default_rng(2)
    d, r, p = 16, 16, 8
    s = esu.esu_sample(d, r, p, rng)
    assert s.shape == ((d + 1) * r, d), s.shape
    assert s.min() >= -1e-12 and s.max() <= 1 + 1e-12, (s.min(), s.max())


def test_one_factor_per_step():
    rng = np.random.default_rng(3)
    d, r, p = 10, 12, 4
    delta = esu.esu_delta(p)
    s = esu.esu_sample(d, r, p, rng)
    for k in range(r):
        traj = s[k * (d + 1):(k + 1) * (d + 1)]
        moved = []
        for i in range(d):
            diff = traj[i + 1] - traj[i]
            nz = np.where(np.abs(diff) > 1e-12)[0]
            assert len(nz) == 1, f"step {i}: {len(nz)} factors moved"
            assert abs(abs(diff[nz[0]]) - delta) < 1e-12, "step != Delta"
            moved.append(nz[0])
        assert sorted(moved) == list(range(d)), "each factor must move exactly once"


def test_map_uniform_endpoints():
    lo = np.array([0.0, -5.0, 10.0])
    hi = np.array([1.0, 5.0, 20.0])
    assert np.allclose(esu.map_uniform(np.zeros(3), lo, hi), lo)
    assert np.allclose(esu.map_uniform(np.ones(3), lo, hi), hi)


def test_linear_model_effects():
    """Y = sum(a_i * real_i): unit-space EE_i = a_i*(hi-lo), constant -> sigma=0."""
    rng = np.random.default_rng(4)
    d, r, p = 6, 16, 8
    a = np.array([3.0, 0.0, -2.0, 0.5, 0.0, 1.0])
    lo = np.zeros(d); hi = np.array([2.0, 1.0, 4.0, 1.0, 1.0, 3.0])
    unit = esu.esu_sample(d, r, p, rng)
    real = esu.map_uniform(unit, lo, hi)
    Y = real @ a
    EE = esu.elementary_effects(unit, Y, p)
    mu_star, mu, sigma = esu.ee_measures(EE)
    expect = np.abs(a) * (hi - lo)
    assert np.allclose(mu_star, expect, atol=1e-9), (mu_star, expect)
    assert np.allclose(sigma, 0.0, atol=1e-9), sigma
    assert np.allclose(np.abs(mu), expect, atol=1e-9), "linear -> perfectly monotonic"


# --------------------------------------------------------------------------- #
# Factor distributions (map_factor, map_sample, readers)
# --------------------------------------------------------------------------- #
FAC_TEXT = """Default Truncations:
0.001\t0.999

14 Distributions:
Uniform
U2

1\t2
0\t1\t0.25
10\t20\t0.75

LogUniform
LU

1\t1
1\t100\t1

Log10Uniform
L10

1\t1
0.01\t10\t1

Normal
N

1\t5\t2\t0.01\t0.99

LogNormal
LN

1\t1\t0.5\t0.001\t0.999

Exponential
E

1\t0.5\t2\t0.99

Weibull
W

1\t1.5\t3\t1\t0.995

Beta
B

1\t2\t5\t10\t20

Gamma
G

1\t2\t0.5\t1\t0.99

Triangular
T

1\t0\t2\t10

Constant
C

1\t7.5

Nominal
NOM

1\t3
1\t2\t0.33
2\t3\t0.33
3\t4\t0.33

UDiscrete
UD

1\t5
1\t2\t0.2
2\t3\t0.2
3\t4\t0.2
4\t5\t0.2
5\t6\t0.2

NUDiscrete
NUD

1\t3
1\t2\t0.2
2\t3\t0.3
3\t4\t0.5
"""

CSV_TEXT = """name,dist,lo,hi,p1,p2,p3,p4,values,weights
LU,LogUniform,1,100,,,,,,
L10,Log10Uniform,0.01,10,,,,,,
N,Normal,,,5,2,0.01,0.99,,
LN,LogNormal,,,1,0.5,,,,
E,Exponential,,,0.5,2,0.99,,,
W,Weibull,,,1.5,3,1,0.995,,
B,Beta,10,20,2,5,,,,
G,Gamma,,,2,0.5,1,0.99,,
T,Triangular,0,10,2,,,,,
C,Constant,,,7.5,,,,,
NOM,Nominal,,,,,,,1;2;3,
UD,UDiscrete,,,,,,,1;2;3;4;5,
NUD,NUDiscrete,,,,,,,1;2;3,0.2;0.3;0.5
"""


def _read_text(text, suffix):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"f{suffix}"
        path.write_text(text)
        return esu.read_factors(path)


def test_readers_agree():
    """The .fac reader and the extended CSV reader give the same factors."""
    fac = {f["name"]: f for f in _read_text(FAC_TEXT, ".fac")}
    csv_ = {f["name"]: f for f in _read_text(CSV_TEXT, ".csv")}
    assert len(fac) == 14, len(fac)
    assert fac["U2"]["intervals"] == [[0, 1, 0.25], [10, 20, 0.75]], fac["U2"]
    for name, f in csv_.items():
        assert f == fac[name], f"{name}: csv {f} != fac {fac[name]}"
    old = _read_text("name,lo,hi\nA,1,2\n", ".csv")       # old uniform-only file
    assert old[0]["dist"] == "Uniform" and old[0]["intervals"] == [[1, 2, 1]], old


def test_continuous_distributions():
    """map_factor equals scipy's inverse CDF on the truncated probability."""
    from scipy import stats
    f = {g["name"]: g for g in _read_text(FAC_TEXT, ".fac")}
    u = np.linspace(0, 1, 13)
    q = lambda lo, hi: lo + (hi - lo) * u                  # truncated probability
    expect = {
        "LU": stats.loguniform(1, 100).ppf(u),
        "L10": stats.loguniform(0.01, 10).ppf(u),
        "N": stats.norm(5, 2).ppf(q(0.01, 0.99)),
        "LN": stats.lognorm(s=0.5, scale=np.exp(1)).ppf(q(0.001, 0.999)),
        "E": stats.expon(loc=2, scale=1 / 0.5).ppf(0.99 * u),
        "W": stats.weibull_min(1.5, loc=1, scale=3).ppf(0.995 * u),
        "B": stats.beta(2, 5, loc=10, scale=10).ppf(u),
        "G": stats.gamma(2, loc=1, scale=1 / 0.5).ppf(0.99 * u),
        "T": stats.triang(0.2, loc=0, scale=10).ppf(q(0.001, 0.999)),
        "C": np.full(u.shape, 7.5),
    }
    for name, e in expect.items():
        got = esu.map_factor(u, f[name])
        assert np.allclose(got, e, rtol=1e-9, atol=1e-12), f"{name}: {got} != {e}"
    # weighted intervals (Uniform.m): 25% of the probability on [0,1], 75% on [10,20];
    # u = 0.25 is on the boundary and goes to the 2nd interval (MATLAB test Prob > u)
    got = esu.map_factor(np.array([0, 0.125, 0.25, 0.5, 1]), f["U2"])
    assert np.allclose(got, [0, 0.5, 10, 10 + 10 / 3, 20]), got
    # NUDiscrete (Discrete.m): cumulative weights 0.2, 0.5, 1
    got = esu.map_factor(np.array([0, 0.1, 0.3, 0.6, 1]), f["NUD"])
    assert np.allclose(got, [1, 1, 2, 3, 3]), got


def test_pair_factors():
    """Nominal and UDiscrete (> 2 values): one category pair per trajectory, the
    change at the factor's own step; with r a multiple of r_multiple every pair is
    used equally and every category gets the same number of model runs (balanced
    sampler); any other r also gives valid trajectories."""
    rng = np.random.default_rng(5)
    factors = [esu.make_factor("x", lo=0, hi=1),
               esu.make_factor("nom4", "Nominal", values=[10, 20, 30, 40]),   # 6 pairs
               esu.make_factor("odd5", "UDiscrete", values=[1, 2, 3, 4, 5]),  # 10 pairs
               esu.make_factor("even4", "UDiscrete", values=[1, 2, 3, 4])]    # 4 pairs
    p = 4
    r = esu.r_multiple(factors, p)
    assert r == 60, r
    d = len(factors)
    for r_small in (8, 12):                            # fewer trajectories than pairs
        u = esu.esu_sample(d, r_small, p, rng)
        x, _, _ = esu.map_sample(u, factors, p, rng)
        for k in range(r_small * d):                   # rows except each trajectory's last
            t, i = divmod(k, d)
            a, b = t * (d + 1) + i, t * (d + 1) + i + 1
            assert np.array_equal(np.nonzero(x[b] != x[a])[0], np.nonzero(u[b] != u[a])[0]), (r_small, t, i)
    unit = esu.esu_sample(d, r, p, rng)
    real, ee_mul, nominal = esu.map_sample(unit, factors, p, rng)
    assert list(nominal) == [False, True, False, False], nominal
    for j in (1, 2, 3):
        pairs = []
        for t in range(r):
            ut = unit[t * (d + 1):(t + 1) * (d + 1)]
            rt = real[t * (d + 1):(t + 1) * (d + 1)]
            for i in range(d):                         # one factor per step, same as unit
                assert np.array_equal(np.nonzero(rt[i + 1] != rt[i])[0],
                                      np.nonzero(ut[i + 1] != ut[i])[0]), (j, t, i)
            pairs.append(sorted((rt[0, j], rt[-1, j])))
        _, counts = np.unique(np.array(pairs), axis=0, return_counts=True)
        assert len(set(counts)) == 1, f"factor {j}: pairs not used equally {counts}"
        runs = [np.sum(real[:, j] == v) for v in factors[j]["values"]]
        assert len(set(runs)) == 1, f"factor {j}: categories not used equally {runs}"
    delta = esu.esu_delta(p)
    vals = np.array(factors[2]["values"])
    for t in range(r):                                 # UDiscrete multiplier (UDisOdd.m)
        a, b = real[t * (d + 1), 2], real[(t + 1) * (d + 1) - 1, 2]
        step = abs(np.searchsorted(vals, a) - np.searchsorted(vals, b)) / (len(vals) - 1)
        assert np.isclose(ee_mul[2, t], delta / step), (t, ee_mul[2, t])
    assert np.all(ee_mul[[0, 1]] == 1), "only UDiscrete factors get multipliers"


def test_discrete_effects():
    """Linear model: an ordinal UDiscrete factor with ee_mul gives mu* = |slope| x
    range (like a uniform factor); a Nominal factor's EEs are |EE|; a Constant
    factor gets EE = 0 and does not disturb the other factors."""
    rng = np.random.default_rng(6)
    factors = [esu.make_factor("x", lo=0, hi=2),
               esu.make_factor("ud", "UDiscrete", values=[0, 1, 2, 3, 4]),
               esu.make_factor("nom", "Nominal", values=[1, 2, 3]),
               esu.make_factor("c", "Constant", p1=3)]
    p = 4
    r = esu.r_multiple(factors, p)
    unit = esu.esu_sample(4, r, p, rng)
    real, ee_mul, nominal = esu.map_sample(unit, factors, p, rng)
    Y = 1.5 * real[:, 0] - 2.0 * real[:, 1] - 3.0 * real[:, 2] + 10 * real[:, 3]
    EE = esu.elementary_effects(real, Y, p, ee_mul, nominal)
    mu_star, mu, sigma = esu.ee_measures(EE)
    assert np.isclose(mu_star[0], 1.5 * 2) and np.isclose(sigma[0], 0), (mu_star, sigma)
    assert np.isclose(mu_star[1], 2.0 * 4) and np.isclose(sigma[1], 0), (mu_star, sigma)
    assert np.isclose(mu[1], -8.0), "ordinal factor keeps its sign"
    assert np.all(EE[2] >= 0) and np.isclose(mu[2], mu_star[2]), "nominal -> |EE|"
    assert np.all(EE[3] == 0), "constant factor -> EE = 0"


def test_plot_few_effects():
    """ee_plot must not fail when factors have only 1-2 finite EEs and the
    measures are read back rounded (CUENCA 3GA case): no negative bar lengths."""
    import os, tempfile, warnings
    EE = np.full((3, 16), np.nan)
    EE[0] = np.linspace(-1, 2, 16)               # 16 finite EEs
    EE[1, :2] = [0.123456789, 1.45678912]         # 2 finite EEs
    EE[2, 0] = 0.5                                # 1 finite EE
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # std of 1 value -> nan
        mu_star, mu, sigma = esu.ee_measures(EE)
    # with 2 EEs the bootstrap CI upper bound of sigma is sigma itself; a value
    # read back rounded from a file can be a little above it
    sigma = sigma * (1 + 1e-6)
    out = os.path.join(tempfile.mkdtemp(), "few.png")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        esu.ee_plot(mu_star, mu, sigma, EE, ["a", "b", "c"], "t", out,
                    rng=np.random.default_rng(0))
    assert os.path.exists(out)
    assert any("2 of 3 factors" in str(x.message) for x in w), [str(x.message) for x in w]


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fail = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            fail += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests)-fail}/{len(tests)} tests passed")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
