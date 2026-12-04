from src.data import load_data
from src.qubo import build_bqm

names, mu, Sigma = load_data()
q, K, P = 0.2, 5, 0.3
bqm = build_bqm(mu, Sigma, K, q, P)

def qubo_energy(stocks):
    x = {i: int(names[i] in stocks) for i in range(len(names))}
    return bqm.energy(x)

brute = ['JPM', 'NVDA', 'TSLA', 'WMT', 'XOM']
anneal = ['JPM', 'NVDA', 'V', 'WMT', 'XOM']
print("QUBO energy, brute-force set:", round(qubo_energy(brute), 4))
print("QUBO energy, annealer set:   ", round(qubo_energy(anneal), 4))
