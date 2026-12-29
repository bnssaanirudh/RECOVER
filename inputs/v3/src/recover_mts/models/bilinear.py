from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
import joblib

class BilinearModel:
    """Finite-dimensional bilinear model:
       x+ = K x + B u + sum_m u_m N_m x + c
    """
    def __init__(self, alpha=1e-3):
        self.alpha=alpha

    def _features(self, X, U):
        X=np.atleast_2d(X); U=np.atleast_2d(U)
        bil = np.hstack([X * U[:,m:m+1] for m in range(U.shape[1])])
        return np.hstack([X,U,bil])

    def fit(self, X,U,Y):
        X=np.asarray(X,float); U=np.asarray(U,float); Y=np.asarray(Y,float)
        self.d=X.shape[1]; self.m=U.shape[1]
        self.reg=Ridge(alpha=self.alpha, fit_intercept=True)
        self.reg.fit(self._features(X,U),Y)
        W=self.reg.coef_
        self.K=W[:, :self.d]
        self.B=W[:, self.d:self.d+self.m]
        off=self.d+self.m
        self.N=[]
        for m in range(self.m):
            self.N.append(W[:,off+m*self.d:off+(m+1)*self.d])
        self.N=np.asarray(self.N)
        self.c=self.reg.intercept_.copy()
        return self

    def predict_next(self,X,U):
        return self.reg.predict(self._features(X,U))

    def step(self,x,u):
        return self.predict_next(np.asarray(x)[None,:], np.asarray(u)[None,:])[0]

    def rollout(self,x0,actions):
        x=np.asarray(x0,float).copy(); xs=[x.copy()]
        for u in np.asarray(actions):
            x=self.step(x,u); xs.append(x.copy())
        return np.asarray(xs)

    def linearize(self,xbar,ubar):
        A=self.K.copy()
        for m in range(self.m):
            A = A + ubar[m]*self.N[m]
        B=self.B.copy()
        for m in range(self.m):
            B[:,m] = B[:,m] + self.N[m] @ xbar
        c = self.c.copy()
        for m in range(self.m):
            c = c - ubar[m]*(self.N[m] @ xbar)
        return A,B,c

    def save(self,path): joblib.dump(self,path)
    @staticmethod
    def load(path): return joblib.load(path)
