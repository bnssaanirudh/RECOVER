from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
import joblib

class ARXModel:
    def __init__(self, alpha=1e-3):
        self.alpha = alpha
        self.reg = Ridge(alpha=alpha, fit_intercept=True)

    def fit(self, X, U, Y):
        Z = np.hstack([X,U])
        self.reg.fit(Z,Y)
        d = X.shape[1]
        self.A = self.reg.coef_[:, :d]
        self.B = self.reg.coef_[:, d:]
        self.c = self.reg.intercept_
        return self

    def predict_next(self, X, U):
        X = np.atleast_2d(X); U=np.atleast_2d(U)
        return self.reg.predict(np.hstack([X,U]))

    def rollout(self, x0, actions):
        x = np.asarray(x0, float).copy()
        xs=[x.copy()]
        for u in np.asarray(actions):
            x = self.predict_next(x, u)[0]
            xs.append(x.copy())
        return np.asarray(xs)

    def save(self, path): joblib.dump(self, path)
    @staticmethod
    def load(path): return joblib.load(path)
