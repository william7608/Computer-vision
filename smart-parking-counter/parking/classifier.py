"""Linear (logistic) classifier. Stored as plain arrays, no pickles."""
import numpy as np


class BayClassifier:
    def __init__(self, mean, std, weights, bias):
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        self.weights, self.bias = np.asarray(weights, np.float32), float(bias)

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            return cls(d["mean"], d["std"], d["weights"], d["bias"])

    def save(self, path):
        np.savez_compressed(path, mean=self.mean, std=self.std, weights=self.weights, bias=self.bias)

    def proba(self, X):
        """Probability that each bay is occupied."""
        z = (np.atleast_2d(X) - self.mean) / self.std @ self.weights + self.bias
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    @classmethod
    def fit(cls, X, y, scale=1.0, C=0.01):
        """`scale` weighs each column: the readable numbers get more say than single HOG bins."""
        from sklearn.linear_model import LogisticRegression      # training only
        mean, std = X.mean(0), (X.std(0) + 1e-6) / scale
        m = LogisticRegression(C=C, max_iter=500, class_weight="balanced").fit((X - mean) / std, y)
        return cls(mean, std, m.coef_[0], m.intercept_[0])
