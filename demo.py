from src.gmm import GMM
from src.visualizer import plot_gaussians, plot_responsibilities, plot_convergence
import matplotlib.pyplot as plt

# --- Two clear clusters ---
print("=== Two Cluster Example ===")
X = [0, 1, 2, 3, 8, 9, 17, 45, 48, 50, 54, 56, 57, 55, 90]
gmm = GMM(n_components=2, max_iters=100)
means, vars_, weights = gmm.fit(X)
print(f"  Means:   {[round(m,2) for m in means]}")
print(f"  Vars:    {[round(v,2) for v in vars_]}")
print(f"  Weights: {[round(w,4) for w in weights]}")
print(f"  Predict([5, 99]): {gmm.predict([5, 99])}")
print(f"  Proba([5, 99]):   {[[round(p,4) for p in row] for row in gmm.predict_proba([5, 99])]}")

plot_gaussians(X, gmm)
plot_responsibilities(X, gmm)
plot_convergence(gmm)

# --- Three clusters ---
print("\n=== Three Cluster Example ===")
X3 = [0,1,2,3,4, 30,31,32,33,34, 80,81,82,83,84]
gmm3 = GMM(n_components=3, max_iters=100)
means3, vars3, weights3 = gmm3.fit(X3)
print(f"  Means:   {[round(m,2) for m in means3]}")
print(f"  Predict: {gmm3.predict([2, 31, 82])}")

plot_gaussians(X3, gmm3)
plot_convergence(gmm3)

plt.show()