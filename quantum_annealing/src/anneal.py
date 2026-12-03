import numpy as np
from dwave.samplers import SimulatedAnnealingSampler
from src.data import load_data
from src.qubo import build_bqm

def solve(q, K=5, P=1.0, reads=500):
    names, mu, Sigma = load_data()
    bqm = build_bqm(mu, Sigma, K, q, P)
    best = SimulatedAnnealingSampler().sample(bqm, num_reads=reads).first.sample
    idx = [i for i in range(len(names)) if best[i] == 1]
    w = np.zeros(len(names)); w[idx] = 1 / len(idx)
    return [names[i] for i in idx], w @ mu, np.sqrt(w @ Sigma @ w)

if __name__ == "__main__":
    for q in [0.2, 1, 5]:
        stocks, ret, risk = solve(q)
        print(f"q={q}: {stocks} return={ret:.2%} risk={risk:.2%}")
