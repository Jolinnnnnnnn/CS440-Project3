"""
Our own implementations of the ML algorithms used in Project 3 (numpy only):
PCA, k-means, logistic regression, ridge (linear) regression, a small MLP with backprop + Adam,
and bootstrap confidence intervals.
"""
import numpy as np


# ----------------------------------------------------------------- preprocessing
class Standardizer:
    def fit(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


# ----------------------------------------------------------------- PCA
class PCA:
    """Eigen-decomposition of the covariance matrix."""

    def fit(self, X, k):
        self.mu = X.mean(0)
        Xc = X - self.mu
        cov = Xc.T @ Xc / (len(X) - 1)
        vals, vecs = np.linalg.eigh(cov)          # ascending
        order = np.argsort(vals)[::-1]
        self.eigvals = vals[order]
        self.components = vecs[:, order[:k]].T    # (k, d)
        self.explained_ratio = self.eigvals / self.eigvals.sum()
        return self

    def transform(self, X):
        return (X - self.mu) @ self.components.T


# ----------------------------------------------------------------- k-means
def kmeans(X, k, n_iter=100, n_init=5, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        # k-means++ initialisation
        C = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), axis=1)
            C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        C = np.array(C)
        for _ in range(n_iter):
            lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((X - C[lab]) ** 2).sum()
        if best is None or inertia < best[2]:
            best = (lab, C, inertia)
    return best


# ----------------------------------------------------------------- logistic regression
class LogisticRegression:
    """Binary logistic regression, full-batch gradient descent on cross-entropy + L2."""

    def __init__(self, lr=0.1, n_iter=2000, l2=1e-3):
        self.lr, self.n_iter, self.l2 = lr, n_iter, l2

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        self.loss_curve = []
        for _ in range(self.n_iter):
            z = X @ self.w + self.b
            p = 1 / (1 + np.exp(-z))
            g = p - y
            self.w -= self.lr * (X.T @ g / n + self.l2 * self.w)
            self.b -= self.lr * g.mean()
            eps = 1e-12
            self.loss_curve.append(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
        return self

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-(X @ self.w + self.b)))

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)


# ----------------------------------------------------------------- linear regression
class RidgeRegression:
    """Closed-form least squares with a small L2 penalty: w = (X^T X + lam I)^-1 X^T y."""

    def __init__(self, lam=1e-2):
        self.lam = lam

    def fit(self, X, y):
        Xb = np.hstack([X, np.ones((len(X), 1))])
        A = Xb.T @ Xb + self.lam * np.eye(Xb.shape[1])
        A[-1, -1] -= self.lam                       # do not penalise the bias
        self.w = np.linalg.solve(A, Xb.T @ y)
        return self

    def predict(self, X):
        return np.hstack([X, np.ones((len(X), 1))]) @ self.w


# ----------------------------------------------------------------- MLP
class MLP:
    """
    Fully connected network, ReLU hidden layers, linear output, MSE loss.
    Backpropagation written by hand, optimised with Adam on mini-batches.
    """

    def __init__(self, sizes, lr=1e-3, l2=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.lr, self.l2 = lr, l2
        self.m = [np.zeros_like(w) for w in self.W + self.b]
        self.v = [np.zeros_like(w) for w in self.W + self.b]
        self.t = 0

    def forward(self, X):
        acts = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.maximum(z, 0) if i < len(self.W) - 1 else z
            acts.append(h)
        return acts

    def predict(self, X):
        return self.forward(X)[-1].ravel()

    def step(self, X, y):
        acts = self.forward(X)
        n = len(X)
        delta = (acts[-1].ravel() - y)[:, None] * 2 / n           # dL/dz for output layer
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta + self.l2 * self.W[i]
            gb[i] = delta.sum(0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (acts[i] > 0)     # ReLU derivative
        # Adam
        self.t += 1
        params = self.W + self.b
        grads = gW + gb
        b1, b2 = 0.9, 0.999
        for j, (p, g) in enumerate(zip(params, grads)):
            self.m[j] = b1 * self.m[j] + (1 - b1) * g
            self.v[j] = b2 * self.v[j] + (1 - b2) * g * g
            mh = self.m[j] / (1 - b1 ** self.t)
            vh = self.v[j] / (1 - b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)

    def fit(self, X, y, Xval=None, yval=None, epochs=60, batch=256, seed=0, patience=10):
        rng = np.random.default_rng(seed)
        self.train_curve, self.val_curve = [], []
        best, best_params, wait = np.inf, None, 0
        for ep in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                bi = idx[s:s + batch]
                self.step(X[bi], y[bi])
            self.train_curve.append(np.mean((self.predict(X) - y) ** 2))
            if Xval is not None:
                vl = np.mean((self.predict(Xval) - yval) ** 2)
                self.val_curve.append(vl)
                if vl < best - 1e-6:
                    best, wait = vl, 0
                    best_params = ([w.copy() for w in self.W], [b.copy() for b in self.b])
                else:
                    wait += 1
                    if wait >= patience:
                        break
        if best_params is not None:
            self.W, self.b = best_params
        return self


# ----------------------------------------------------------------- stats helpers
def bootstrap_ci(x, n_boot=5000, seed=0, stat=np.mean):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
