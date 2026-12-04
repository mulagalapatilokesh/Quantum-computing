import numpy as np
from dwave.samplers import SimulatedAnnealingSampler
from src.data import load_data
from src.qubo import build_bqm

names, mu, Sigma = load_data()
q, K, target = 0.2, 5, -0.2966

print(f"{'P':>5} {'sweeps':>7} {'#stocks':>8} {'energy':>9}  match")
for P in [0.1, 0.2, 0.3, 0.5]:
    for sweeps in [2000, 10000]:
        bqm = build_bqm(mu, Sigma, K, q, P)
        best = SimulatedAnnealingSampler().sample(
            bqm, num_reads=1000, num_sweeps=sweeps).first.sample
        idx = [i for i in range(len(names)) if best[i] == 1]
        w = np.zeros(len(names)); w[idx] = 1 / len(idx)
        e = q * (w @ Sigma @ w) - w @ mu
        ok = len(idx) == K and abs(e - target) < 1e-4
        print(f"{P:>5} {sweeps:>7} {len(idx):>8} {e:>9.4f}  {'YES' if ok else ''}")
