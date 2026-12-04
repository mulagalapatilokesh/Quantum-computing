import numpy as np
from dwave.samplers import SimulatedAnnealingSampler
from src.data import load_data
from src.qubo import build_bqm

def solve(q, K=5, P=0.2, reads=1000, sweeps=2000, seed=0):
    names, mu, Sigma = load_data()
    bqm = build_bqm(mu, Sigma, K, q, P)
    sampler = SimulatedAnnealingSampler()
    best = sampler.sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed).first.sample
    idx = [i for i in range(len(names)) if best[i] == 1]
    w = np.zeros(len(names)); w[idx] = 1 / len(idx)
    energy = q * (w @ Sigma @ w) - w @ mu   # same formula as brute force
    return [names[i] for i in idx], w @ mu, np.sqrt(w @ Sigma @ w), energy

if __name__ == "__main__":
    for q in [0.2, 1, 5]:
        stocks, ret, risk, e = solve(q)
        print(f"q={q}: {stocks} return={ret:.2%} risk={risk:.2%} energy={e:.4f}")
