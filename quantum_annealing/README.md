# Quantum Annealing for Portfolio Selection

Choosing the best group of stocks to hold by turning the choice into a **QUBO** problem and solving it with **annealing**, then checking the answer against an exact brute-force search.

---

## 1. What is this project? (In Plain Words)

Imagine you have money to invest and a list of 15 stocks. You cannot buy all of them, so you pick a small group, for example 5. There are 3,003 ways to pick 5 stocks out of 15. With 100 stocks, the number of ways becomes astronomically large.

Each choice has a different **return** (how much you may gain) and a different **risk** (how much the value may swing). Stocks also affect each other: when some fall together your risk grows, and when they move in opposite directions they cancel out and your risk shrinks.

This project answers one question:

> **Which 5 stocks should I pick to get the best balance between return and risk, for a chosen level of risk-aversion?**

To answer it, the problem is written as a **QUBO** (Quadratic Unconstrained Binary Optimization) and solved with **simulated annealing**, a search method inspired by physics. The same QUBO can also be sent to a real quantum annealer (such as D-Wave) or solved with a gate-based quantum algorithm (QAOA), so this repository is also a base for comparing those methods.

No quantum hardware or D-Wave account is needed to run it.

---

## 2. Problem Statement

**Given**

- A universe of **N = 15** stocks (see `src/data.py`).
- For each stock *i*, the expected annual return **μᵢ**, estimated from daily prices (2022-01-01 to 2024-12-31).
- The annual covariance matrix **Σ** of the returns, which captures risk and how stocks move together.

**Decide**

- For each stock a binary choice: **xᵢ = 1** (include) or **xᵢ = 0** (exclude).

**Such that**

- Exactly **K = 5** stocks are selected, each with equal weight 1/K.
- The portfolio has the lowest possible "risk minus return" score.

**Objective (minimize)**

$$
E(x) = \frac{q}{K^2}\sum_{i,j}\Sigma_{ij}\,x_i x_j \;-\; \frac{1}{K}\sum_i \mu_i x_i \;+\; P\Big(\sum_i x_i - K\Big)^2
$$

| Term | Meaning |
|---|---|
| First term | **Risk** of the portfolio (variance). Lower is better. |
| Second term | **Return** of the portfolio. Higher return lowers the energy, so it is rewarded. |
| Third term | **Penalty** that forces exactly K stocks to be chosen. |

| Symbol | Meaning |
|---|---|
| `N` | Number of stocks available (15) |
| `K` | Number of stocks to select (5) |
| `q` | **Risk-aversion.** Higher q gives safer portfolios. |
| `P` | **Penalty strength.** Large enough that "exactly K" is never broken (0.2 here). |
| `μ` | Vector of expected annual returns |
| `Σ` | Annual covariance matrix |

---

## 3. How It Works

```
 Historical prices ──► mu and Sigma ──► QUBO ──► Annealing solver ──► Selected stocks
   (yfinance)         (data.py)      (qubo.py)   (anneal.py)          + return and risk
                                                       │
                                        Checked against brute force
                                        (brute_force.py)
```

1. **Download data.** Daily prices come from `yfinance` and are cached in `data/prices.csv`, so results are reproducible.
2. **Compute statistics.** Daily returns become annual expected returns `μ` and annual covariance `Σ` (multiplied by 252 trading days).
3. **Build the QUBO.** The objective above is written as a binary quadratic model with `dimod`.
4. **Solve.** `SimulatedAnnealingSampler` from `dwave-samplers` runs many times ("reads") and the lowest-energy answer is kept.
5. **Validate.** `brute_force.py` checks all 3,003 combinations and gives the exact best answer.
6. **Evaluate.** The portfolio's annual return and risk (standard deviation) are reported.

### Why annealing?

Annealing explores a landscape of possible portfolios, like a ball rolling over hills and valleys, and slowly settles into a deep valley, which is a good portfolio.

- **Simulated annealing** (used here) does this with random thermal jumps on a normal computer.
- **Quantum annealing** uses quantum tunneling on special hardware to pass through barriers.

Both accept the same QUBO. The main skill is **formulating the problem as a QUBO**; the solver can be swapped later.

---

## 4. Project Structure

```
quantum_annealing/
├── README.md
├── requirements.txt         # annealing project dependencies
├── requirements-qaoa.txt    # extra packages for the CUDA-Q QAOA comparison
├── data/
│   └── prices.csv           # cached price data
├── src/
│   ├── data.py              # download prices, compute mu and Sigma
│   ├── qubo.py              # build the QUBO (shared by all solvers)
│   ├── anneal.py            # simulated annealing solver
│   ├── brute_force.py       # exact solution for small N
│   ├── diagnose.py          # compare QUBO energy of two portfolios
│   ├── tune.py              # scan penalty P and sweeps
│   ├── reliability.py       # repeat the solver over many seeds
│   └── frontier.py          # efficient frontier plot
├── results/
│   └── efficient_frontier.png
├── notebooks/
└── tests/
    └── test_qubo.py         # unit test: exactly K stocks selected
```

---

## 5. Installation

**Requirements:** Python 3.9 or newer on Linux, macOS or Windows.

```bash
git clone https://github.com/mulagalapatilokesh/Quantum-computing.git
cd Quantum-computing/quantum_annealing

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` contains: `dimod`, `dwave-samplers`, `numpy`, `pandas`, `yfinance`, `matplotlib`, `pytest`.

---

## 6. Usage

Run every command from inside the `quantum_annealing` folder.

| Goal | Command |
|---|---|
| Solve for three risk levels | `python -m src.anneal` |
| Exact answer by brute force | `python -m src.brute_force` |
| Run the unit test | `python -m pytest` |
| Check solver reliability over 20 seeds | `python -m src.reliability` |
| Scan penalty and sweep settings | `python -m src.tune` |
| Draw the efficient frontier | `python -m src.frontier` |

To use other stocks, edit the `TICKERS` list in `src/data.py` and delete `data/prices.csv` so fresh prices are downloaded.

---

## 7. Results

Settings: N = 15, K = 5, P = 0.2, 1000 reads, 2000 sweeps, seed 0. Returns and risks are **in-sample**, computed from 2022 to 2024 prices.

### 7.1 Portfolios at three risk levels

| Profile | q | Selected stocks | Annual return | Annual risk |
|---|---|---|---|---|
| Higher return | 0.2 | JPM, NVDA, TSLA, WMT, XOM | 30.89% | 24.79% |
| Balanced | 1 | JPM, NVDA, V, WMT, XOM | 29.88% | 19.47% |
| Lower risk | 5 | JPM, KO, NVDA, WMT, XOM | 28.01% | 17.84% |

Moving from q = 0.2 to q = 5 lowers risk by about 7 percentage points while return drops by about 3.

### 7.2 Efficient frontier

![Efficient frontier](results/efficient_frontier.png)

Sweeping q from 0.1 to 10 (15 values) produced **5 distinct portfolios**:

| Sampled q values | Stocks | Annual return | Annual risk |
|---|---|---|---|
| 0.10 to 0.37 | JPM, NVDA, TSLA, WMT, XOM | 30.89% | 24.79% |
| 0.52 to 2.68 | JPM, NVDA, V, WMT, XOM | 29.88% | 19.47% |
| 3.73 to 5.18 | JPM, KO, NVDA, WMT, XOM | 28.01% | 17.84% |
| 7.20 | KO, NVDA, PG, WMT, XOM | 25.17% | 16.42% |
| 10.00 | JNJ, KO, NVDA, WMT, XOM | 23.84% | 15.87% |

The frontier looks like a staircase, not a smooth curve, because we choose a whole set of 5 stocks from a small universe, so only a few distinct portfolios exist. Many values of q give the same portfolio.

### 7.3 Validation against brute force

| q | Brute-force energy | Annealing energy | Same portfolio? | Exact optimum found (20 seeds) |
|---|---|---|---|---|
| 0.2 | -0.2966 | -0.2966 | Yes | 20 / 20 |
| 1 | -0.2609 | -0.2609 | Yes | 20 / 20 |
| 5 | -0.1209 | -0.1209 | Yes | 20 / 20 |

Brute force was run at these three values of q only. The other q values in the frontier were not checked exhaustively.

### 7.4 Solver comparison

| Method | Status |
|---|---|
| Brute force | Done (reference) |
| Simulated annealing | Done |
| QAOA (CUDA-Q) | Planned |
| Quantum annealer (D-Wave) | Planned |

---

## 8. Notes From Development

- **The QUBO was verified.** For q = 0.2, the QUBO energy of the brute-force portfolio (-0.2966) was lower than that of an annealer miss (-0.2912), which showed that the formulation was correct and only the solver run had missed.
- **Randomness matters.** Early runs without a fixed seed sometimes missed the optimum at q = 0.2, while a tuning scan with several `P` and sweep settings usually found it. Because each setting was run only once, treat that scan as a rough guide. The final settings use a fixed seed and pass the 20-seed reliability test.
- **Penalty strength matters.** If `P` is too small, the solver may pick the wrong number of stocks. The unit test checks that exactly K stocks are chosen.

---

## 9. Glossary

| Term | Meaning |
|---|---|
| **QUBO** | A cost function over 0/1 variables with at most pairwise interactions. |
| **Ising model** | The same idea with ±1 spin variables; used by quantum hardware and QAOA. |
| **Energy** | The cost value. Lower is better. |
| **Ground state** | The lowest-energy solution, which is the best answer. |
| **Penalty term** | Extra cost added when a rule is broken. |
| **Feasible solution** | A solution that obeys all rules (here, exactly K stocks). |
| **Covariance** | How two stocks move together; the source of diversification. |
| **Efficient frontier** | The portfolios with the best return for each level of risk. |
| **Reads** | Number of repeated solver runs. |
| **Sweeps** | Number of cooling steps within one run. |
| **Seed** | A number that fixes the randomness so results can be repeated. |
| **Transverse field** | The quantum term that enables tunneling in a quantum annealer. |
| **Embedding** | Mapping problem variables onto physical qubits (D-Wave hardware). |
| **QAOA** | Quantum Approximate Optimization Algorithm, a gate-based method related to annealing. |

---

## 10. Limitations

- Uses **historical data**; past performance does not predict future results. All numbers are in-sample.
- Uses **equal weights** (1/K) for the selected stocks.
- Ignores **transaction costs, taxes and liquidity**.
- Covariance estimates from three years of data are noisy.
- Only **15 stocks** and **K = 5** were tested; K was not varied.
- Simulated annealing is a heuristic. It matched the exact optimum here, but this is not guaranteed for larger problems.
- Brute force validation covers q = 0.2, 1 and 5 only.
- NVDA appears in every portfolio, so results depend strongly on this particular period and stock list.

---

## 11. Roadmap

- [x] Data pipeline for returns and covariance
- [x] QUBO formulation with "exactly K" penalty
- [x] Simulated annealing solver
- [x] Brute-force validation and reliability test
- [x] Efficient frontier plot
- [ ] QUBO to Ising conversion
- [ ] QAOA solver with CUDA-Q and comparison
- [ ] Vary K and test larger stock universes
- [ ] Run on real quantum annealing hardware (D-Wave Leap)
- [ ] Non-equal weights using multiple bits per stock
- [ ] Out-of-sample testing (train on one period, test on another)

---

## 12. Disclaimer

This project is for **education and research only**. It is **not financial advice**. Do not use it as the sole basis for real investment decisions.

---

## 13. Author

**Mulagala Patil Okesh** · [GitHub](https://github.com/mulagalapatilokesh)
