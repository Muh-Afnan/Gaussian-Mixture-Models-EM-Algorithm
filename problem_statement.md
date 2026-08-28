# Day 25 — Gaussian Mixture Models + EM Algorithm

## Problem Statement
K-Means assigns each point to exactly one cluster. Real data often has 
overlapping clusters of different shapes and sizes. Build a Gaussian 
Mixture Model that uses soft probabilistic assignments and the 
Expectation-Maximization algorithm to learn cluster parameters.

## Core Questions
- What is the limitation of K-Means that GMM fixes?
- What are responsibilities and why are they "soft" assignments?
- How does the EM algorithm update parameters iteratively?
- Why does log likelihood always increase in EM?

## Requirements
- GMM with fit, predict, predict_proba
- E step: compute responsibilities using Gaussian PDF
- M step: update means, variances, weights from responsibilities
- Log likelihood tracking for convergence visualization
- Three visualizations: fitted Gaussians, soft assignments, convergence