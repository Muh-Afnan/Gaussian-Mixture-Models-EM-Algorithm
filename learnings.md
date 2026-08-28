# Learnings

## Key Concepts

**Hard vs soft assignment** — K-Means: each point belongs 100% to one 
cluster. GMM: each point has a probability of belonging to each cluster. 
Points near cluster boundaries contribute to both clusters proportionally.

**Responsibilities are normalized probabilities** — the denominator in the 
E step normalizes so responsibilities sum to 1. Without normalization they'd 
be raw densities, not probabilities.

**EM never decreases log likelihood** — each E step and M step is guaranteed 
to increase or maintain log likelihood. This is the mathematical guarantee 
behind EM convergence. The convergence plot shows this — always increasing.

**Initialization matters** — random means in [0,10] can place both centroids 
in the same region. The algorithm may converge to a suboptimal solution. 
Multiple restarts help.

**1D vs multivariate** — this implementation uses scalar variance. Full 
multivariate GMM uses a covariance matrix, enabling elliptical clusters. 
The EM logic is identical — only the Gaussian PDF changes.

**Variance must be positive** — division by variance in PDF. Added 
`max(data_var, 1e-6)` guard to prevent zero variance.

## Bugs Fixed

- **Weights formula** — `sum(r[idx]) for r in responsibilities / n_components` 
  was invalid syntax; fixed to `sum(r[idx] for r in responsibilities) / n`
- **Convergence plot empty** — `log_likelihood_history` not tracked in fit; 
  added log likelihood computation after each M step
- **Initial variance** — setting variance to mean squared gave poor 
  initialization; fixed to use actual data variance

## Surprises

- EM shows a characteristic flat plateau then sharp jump in log likelihood 
  — it slowly adjusts assignments then suddenly "snaps" to the right solution
- 28 tests written — most since Day 21
- Responsibilities for clear clusters converge to near 0/1 — soft assignment 
  becomes hard when clusters are well separated
- Log likelihood is negative — it's the log of a probability density which 
  can be less than 1, making its log negative