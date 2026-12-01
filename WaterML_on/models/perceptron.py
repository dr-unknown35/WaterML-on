from .base import BaseEstimator
from ..optim.gradient_methods import PerceptronSolver
from ..utils.checks import check_batch_size
import numpy as np



class Perceptron(BaseEstimator):
    def __init__(self,learning_rate=0.01,batch_size=None,epochs=2000):
        self.learning_rate=learning_rate
        self.batch_size=check_batch_size(batch_size)
        self.epochs=epochs
        self.solver=PerceptronSolver(learning_rate=self.learning_rate,epochs=self.epochs,batch_size=self.batch_size)
        self.weights=None
        self.bias=None
        
    @staticmethod
    def _step(x):
        return np.where(x >= 0, 1, 0)



    def _fit(self,X,y):
        self.bias,self.weights=self.solver.optimize(self,X,y,batch_size=self.batch_size)
        return self
    
    
    
    def _predict(self, X):
        return self._step(X @ self.weights +self.bias)







