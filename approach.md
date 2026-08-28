# Approach

## Core Idea

Model the data as a mixture of K Gaussian distributions:

p(x) = Σ weight_k × N(x | mean_k, var_k)


Each component k has:
- `mean_k` — center of the cluster
- `var_k` — spread of the cluster  
- `weight_k` — how common this cluster is (sum to 1)

## EM Algorithm

**Initialize:**
- Means: random values in [0, 10]
- Variances: data variance (same for all components)
- Weights: uniform random, normalized to sum to 1

**E Step — Compute Responsibilities:**
For each point x and each component k:

r(k, x) = weight_k × N(x | mean_k, var_k)
─────────────────────────────────
Σ_j weight_j × N(x | mean_j, var_j)

Responsibilities sum to 1 across components for each point.

**M Step — Update Parameters:**

mean_k = Σ r(k,x) × x / Σ r(k,x)
var_k = Σ r(k,x) × (x - mean_k)² / Σ r(k,x)
weight_k = Σ r(k,x) / N


Each parameter is a weighted average where weights are responsibilities.

**Convergence:**
Stop when max change in any parameter < tolerance, or max_iters reached.
Also track log likelihood — EM guarantees it never decreases.

## Gaussian PDF (1D)

N(x|μ,σ²) = (1/√(2πσ²)) × exp(-0.5 × (x-μ)²/σ²)


## Three Visualizations

**`plot_gaussians`** — histogram of data with fitted Gaussian curves per 
component and combined GMM curve overlaid.

**`plot_responsibilities`** — scatter plot of data points colored by 
cluster assignment probability. Shows soft assignment — ambiguous points 
appear between colors.

**`plot_convergence`** — log likelihood over iterations. Shows EM's 
characteristic flat-then-sharp-jump pattern as it finds the right assignment.