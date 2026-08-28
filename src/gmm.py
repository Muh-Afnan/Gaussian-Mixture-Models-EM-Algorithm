import math
import random

class GMM:
    def __init__(self, n_components: int, max_iters: int = 100, tolerance: float = 1e-6):
        self.n_components = n_components  # number of clusters
        self.max_iters = max_iters
        self.tolerance = tolerance
    
    def fit(self, X: list[float]) -> None:
        self.mean = [random.randint(0, 10) + random.random() for _ in range(self.n_components)]
        weights = [random.random() for _ in range(self.n_components)]
        self.weights = [x / sum(weights) for x in weights]
        data_mean = sum(X) / len(X)
        data_var = sum((x - data_mean) ** 2 for x in X) / len(X)
        self.var = [max(data_var, 1e-6) for _ in range(self.n_components)]
        self.log_likelihood_history = []

        for _ in range(self.max_iters):
            resp = self._e_step(X)
            old_mean = self.mean.copy()
            old_var = self.var.copy()
            old_weights = self.weights.copy()
            self.mean, self.var,self.weights = self._m_step(X,resp)
            ll = sum(
                math.log(
                    sum(
                        self._gaussian_pdf(x, m, v) * w
                        for m, v, w in zip(
                            self.mean,
                            self.var,
                            self.weights
                        )
                    )
                )
                for x in X
            )
            self.log_likelihood_history.append(ll)
            mean_change = max(abs(new - old) for new, old in zip(self.mean, old_mean))
            var_change = max(abs(new - old) for new, old in zip(self.var, old_var))
            weight_change = max(abs(new - old)for new, old in zip(self.weights, old_weights))
            max_change = max(mean_change,var_change,weight_change)
            if max_change<self.tolerance:
                break
        return self.mean, self.var,self.weights
    
    def predict(self, X) -> list[int]:
        probabilities  = self.predict_proba(X)
        return [max(range(len(row)), key=lambda i: row[i]) for row in probabilities]

    def predict_proba(self, X) -> list[list]:
        return self._e_step(X)
    
    def _e_step(self, X) -> list[float]:
        all_resp = []
        for x in X:
            estep = [self._gaussian_pdf(x,m,v) *w for m,v,w in zip(self.mean,self.var,self.weights)]
            single_resp = [e / sum(estep) for e in estep]
            all_resp.append(single_resp)
        return all_resp

    def _m_step(self, X, responsibilities):
        mean = [sum(x * r[idx] for r, x in zip(responsibilities, X)) /sum(r[idx] for r in responsibilities) for idx in range(self.n_components)]
        var = [sum(r[idx]* ( x- mean[idx])**2 for r, x in zip(responsibilities, X)) /sum(r[idx] for r in responsibilities) for idx in range(self.n_components)]
        n = len(X)
        weights = [sum(r[idx] for r in responsibilities)/n for idx in range(self.n_components)]
        return mean, var, weights

    def _gaussian_pdf(self, x, mean, var) -> float:
        coefficient = 1 / (math.sqrt(2 * math.pi * var))
        exponent = -0.5 * ((x - mean) ** 2) / var
        return coefficient * math.exp(exponent)

if __name__ == "__main__":
    gmm = GMM(n_components=2)
    print(gmm.fit([0,50,89,54,17,1,56,48,8]))
    print(gmm.predict_proba([5,99]))
    print(gmm.predict([5,99]))