import matplotlib.pyplot as plt
import numpy as np
from src.gmm import GMM


def plot_gaussians(X, gmm, bins=20, title="GMM Fit with Data Histogram"):
    """
    Plot data histogram + fitted gaussians
    
    Args:
        X: list of data points
        gmm: fitted GMM model
        bins: number of histogram bins
        title: plot title
    """
    X_sorted = sorted(X)
    x_range = np.linspace(min(X_sorted), max(X_sorted), 200)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot histogram of data
    ax.hist(X, bins=bins, density=True, alpha=0.6, color='blue', edgecolor='black', label='Data')
    
    # Plot individual gaussians
    colors = ['red', 'green', 'orange', 'purple', 'brown', 'pink']
    for i, (mean, var, weight) in enumerate(zip(gmm.mean, gmm.var, gmm.weights)):
        # Calculate gaussian values
        gaussian = [_gaussian_pdf_for_plot(x, mean, var) * weight for x in x_range]
        ax.plot(x_range, gaussian, color=colors[i % len(colors)], linewidth=2, 
                label=f'Component {i+1} (μ={mean:.2f}, σ²={var:.2f})')
    
    # Plot sum of all gaussians
    total_gaussian = []
    for x in x_range:
        total = sum(_gaussian_pdf_for_plot(x, m, v) * w 
                   for m, v, w in zip(gmm.mean, gmm.var, gmm.weights))
        total_gaussian.append(total)
    ax.plot(x_range, total_gaussian, 'k--', linewidth=2.5, label='Combined GMM')
    
    ax.set_xlabel('Value', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_responsibilities(X, gmm, title="Soft Cluster Assignments"):
    """
    Show soft assignments as colors
    
    Args:
        X: list of data points
        gmm: fitted GMM model
        title: plot title
    """
    responsibilities = gmm.predict_proba(X)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create a scatter plot where color represents cluster probability
    X_sorted = sorted(enumerate(X), key=lambda x: x[1])
    indices = [i[0] for i in X_sorted]
    X_values = [i[1] for i in X_sorted]
    
    # Get dominant cluster for each point
    assignments = [max(range(len(resp)), key=lambda i: resp[i]) for resp in responsibilities]
    dominant_assignments = [assignments[i] for i in indices]
    
    colors_map = ['red', 'green', 'blue', 'orange', 'purple', 'brown', 'pink', 'gray']
    colors = [colors_map[cluster % len(colors_map)] for cluster in dominant_assignments]
    
    scatter = ax.scatter(range(len(X_values)), X_values, c=dominant_assignments, 
                        cmap='viridis', s=100, alpha=0.6, edgecolors='black')
    
    ax.set_xlabel('Data Point Index', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.colorbar(scatter, ax=ax, label='Cluster Assignment')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_convergence(gmm, history=None, title="Convergence Tracking"):
    
    if history is None:
        history = gmm.log_likelihood_history

    if len(history) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(
            0.5, 0.5,
            'No convergence history available.',
            ha='center',
            va='center',
            transform=ax.transAxes
        )
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Log Likelihood')
        ax.set_title(title)
        return fig
    
    fig, ax = plt.subplots(figsize=(10, 6))

    iterations = range(1, len(history) + 1)

    ax.plot(
        iterations,
        history,
        'b-o',
        linewidth=2,
        markersize=6,
        label='Log Likelihood'
    )

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Log Likelihood')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    return fig


def _gaussian_pdf_for_plot(x, mean, var):
    """
    Helper function to calculate gaussian PDF value for plotting
    
    Args:
        x: value
        mean: mean of gaussian
        var: variance of gaussian
        
    Returns:
        PDF value at x
    """
    import math
    coefficient = 1 / (np.sqrt(2 * np.pi * var))
    exponent = -0.5 * ((x - mean) ** 2) / var
    return coefficient * np.exp(exponent)


if __name__ == "__main__":
    # Example usage
    from gmm import GMM
    
    # Generate sample data
    data = [0, 50, 89, 54, 17, 1, 56, 48, 8, 45, 52, 55, 3, 7, 2]
    
    # Fit GMM
    gmm = GMM(n_components=2, max_iters=100)
    gmm.fit(data)
    
    # Create visualizations
    fig1 = plot_gaussians(data, gmm, title="Gaussian Mixture Model - Data Fit")
    fig2 = plot_responsibilities(data, gmm, title="Soft Cluster Assignments")
    fig3 = plot_convergence(gmm, title="Convergence Tracking")
    
    plt.show()