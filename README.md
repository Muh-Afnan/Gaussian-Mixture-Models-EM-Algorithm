# Day 25 — Gaussian Mixture Models + EM Algorithm

Gaussian Mixture Model built from scratch using the 
Expectation-Maximization algorithm. Soft probabilistic cluster assignments 
instead of hard K-Means style assignments.

## What It Does

- Models data as mixture of K Gaussian distributions
- E step: computes soft responsibilities for each point and component
- M step: updates means, variances, weights using weighted averages
- Log likelihood tracking for convergence monitoring
- Three visualizations: fitted Gaussians, soft assignments, convergence

## Project Structure

day-25-gmm-em/
├── src/
│ ├── gmm.py # GMM class
│ └── visualizer.py # Three visualization functions
├── tests/
│ └── test.py # 28 tests
├── demo.py
├── problem_statement.md
├── approach.md
├── learnings.md
└── README.md


## Quick Start

```bash
python demo.py
```

## Core Class

```python
from src.gmm import GMM

X = [0,1,2,3,8,9,45,48,50,54,56,90]
gmm = GMM(n_components=2, max_iters=100)
gmm.fit(X)

print(gmm.predict([5, 99]))           # [0, 1]
print(gmm.predict_proba([5, 99]))     # [[0.998, 0.002], [0.0, 1.0]]
print(gmm.log_likelihood_history[-1]) # final log likelihood
```

## Tests

```bash
python -m pytest tests/test.py
```

28 passed in 0.19s


## Math

**E Step:**

r(k,x) = w_k × N(x|μ_k,σ²_k) / Σ_j w_j × N(x|μ_j,σ²_j)


**M Step:**

μ_k = Σ r(k,x)×x / Σ r(k,x)
σ²_k = Σ r(k,x)×(x-μ_k)² / Σ r(k,x)
w_k = Σ r(k,x) / N


**Gaussian PDF:**
s
N(x|μ,σ²) = (1/√(2πσ²)) × exp(-0.5×(x-μ)²/σ²)


## Key Insight

EM alternates between two steps that each improve the solution. E step 
finds the best assignments given current parameters. M step finds the 
best parameters given current assignments. Each step can only improve 
log likelihood — this mathematical guarantee ensures convergence.

## Dependencies

- `math` — log, sqrt, exp, pi
- `random` — initialization
- `matplotlib` — visualizations only
- No numpy, no sklearn