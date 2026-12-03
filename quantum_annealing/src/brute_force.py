import itertools, numpy as np
from src.data import load_data

def brute(K, q):
    names, mu, Sigma = load_data()
    best, best_e = None, np.inf
    for c in itertools.combinations(range(len(names)), K):
        w = np.zeros(len(names)); w[list(c)] = 1 / K
        e = q * (w @ Sigma @ w) - w @ mu
        if e < best_e:
            best, best_e = c, e
    return [names[i] for i in best], best_e

if __name__ == "__main__":
    for q in [0.2, 1, 5]:
        stocks, e = brute(5, q)
        print(f"q={q}: {stocks} energy={e:.4f}")
