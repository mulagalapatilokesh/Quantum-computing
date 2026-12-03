import numpy as np
import dimod
from src.qubo import build_bqm

def test_exactly_k_selected():
    rng = np.random.default_rng(0)
    N, K = 8, 3
    A = rng.normal(size=(N, N)); Sigma = A @ A.T / 100
    mu = rng.normal(0.1, 0.05, N)
    best = dimod.ExactSolver().sample(build_bqm(mu, Sigma, K, 1.0, 5.0)).first.sample
    assert sum(best.values()) == K
