from src.anneal import solve

targets = {0.2: -0.2966, 1: -0.2609, 5: -0.1209}
trials = 20
for q, target in targets.items():
    hits = sum(abs(solve(q, seed=s)[3] - target) < 1e-4 for s in range(trials))
    print(f"q={q}: found the exact optimum in {hits}/{trials} runs")
