import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.anneal import solve

qs = np.logspace(-1, 1, 15)   # q from 0.1 to 10
risks, rets, sets = [], [], []
for q in qs:
    stocks, ret, risk, _ = solve(q)
    risks.append(risk * 100); rets.append(ret * 100); sets.append(tuple(stocks))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(risks, rets, "o-", color="tab:blue")
for q, r, m in zip(qs, risks, rets):
    ax.annotate(f"q={q:.2f}", (r, m), fontsize=7, xytext=(4, 4),
                textcoords="offset points")
ax.set_xlabel("Annual risk (std. dev., %)")
ax.set_ylabel("Annual return (%)")
ax.set_title("Efficient frontier from simulated annealing (K=5)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/efficient_frontier.png", dpi=150)

print("distinct portfolios found:", len(set(sets)))
for q, s, r, m in zip(qs, sets, risks, rets):
    print(f"q={q:5.2f}  risk={r:5.2f}%  return={m:5.2f}%  {list(s)}")
