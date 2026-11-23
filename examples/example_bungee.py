#!/usr/bin/env python3
"""
example_bungee.py — complete eSU Elementary-Effects analysis of the bungee jump.

Model (Saltelli et al., 2004, "Sensitivity Analysis in Practice"): the minimum
distance between the jumper and the ground,
    hmin = H - 2 M g / (kel * sigma)
  H      platform height (m)
  M      mass of the jumper (kg)
  sigma  number of strands in the cord
  kel    elastic constant of one strand (N/m)
  g      9.81 m/s2
A dummy factor that the model does not use shows the noise level (mu* = 0).
hmin is linear in H, so the effect of H is exactly its range (20 m) and sigma = 0.

Run:  python example_bungee.py
Out:  bungee_EE_Measures.txt, bungee_EE.png
"""
import sys
from pathlib import Path

import numpy as np

try:
    import esu
except ImportError:                                   # esu.py one folder up
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import esu

# 1. Factors and their distributions (here all uniform, as in bungee4.fac).
#    For other distributions see the user guide, Section 8.1, for example
#    esu.make_factor("M", "Normal", p1=70, p2=2)  (mean 70 kg, std 2 kg).
#    You can also read them from a file: factors = esu.read_factors("bungee4.fac")
factors = [
    esu.make_factor("H", "Uniform", lo=40, hi=60),
    esu.make_factor("M", "Uniform", lo=67, hi=74),
    esu.make_factor("sigma", "Uniform", lo=20, hi=40),
    esu.make_factor("kel", "Uniform", lo=1.475, hi=1.525),
    esu.make_factor("dummy", "Uniform", lo=0, hi=1),
]
names = [f["name"] for f in factors]
d = len(factors)
G = 9.81


# 2. The model: one output value for one row of factor values (in the order of names)
def model(x):
    H, M, sigma, kel, _dummy = x
    return H - 2 * M * G / (kel * sigma)


# 3. Sampling design
p, r = 8, 16                                          # levels, trajectories
if r % esu.r_multiple(factors, p):
    sys.exit(f"r must be a multiple of {esu.r_multiple(factors, p)}")
rng = np.random.default_rng(1)                        # seed -> repeatable sample
unit = esu.esu_sample(d, r, p, rng)                   # (r*(d+1)) x d, in [0, 1]
real, ee_mul, nominal = esu.map_sample(unit, factors, p, rng)   # real factor values
print(f"{real.shape[0]} model runs")

# 4. Run the model for every row
Y = np.array([model(row) for row in real])

# 5. Elementary effects and the sensitivity measures
EE = esu.elementary_effects(real, Y, p, ee_mul, nominal)   # d x r
mu_star, mu, sigma = esu.ee_measures(EE)
table = esu.format_measures(names, mu_star, mu, sigma)
print(table)
Path("bungee_EE_Measures.txt").write_text("hmin\n" + table + "\n")

# 6. Screening plot
esu.ee_plot(mu_star, mu, sigma, EE, names, "Bungee jump: hmin", "bungee_EE.png",
            rng=np.random.default_rng(0))
print("wrote bungee_EE_Measures.txt and bungee_EE.png")
