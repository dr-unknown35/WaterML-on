from abc import ABC,abstractmethod
from ..utils.checks import check_X_y,check_X

class BaseEstimator(ABC):
    n_features_ =None
    
    @abstractmethod
    def _fit(self,x,y):
        ...
        
    def fit(self,X,y):
        X,y=check_X_y(X,y)
        self.n_features_=X.shape[1]
        self._fit(X,y)
        return self
            
    
    
    @abstractmethod
    def _predict(self,X):
        ...
    
    def predict(self,X):
        X=check_X(X)
        return self._predict(X)
    
    def score(self,X,y,metric):
        X =self._validate_X(X)
        predictions=self.predict(X)
        return metric(y,predictions)
    
    
    def _validate_X(self,X):
        X=check_X(X)
        if self.n_features_ is None:
            raise AttributeError("Unfitted model has no attribute n_features_.")
        if self.n_features_!=X.shape[1]:
            raise ValueError(f"Model was fit on {self.n_features_} features, got {X.shape[1]} instead.")
        return X
    
class BaseFamily(ABC):


    @abstractmethod
    def link(self,X):
        pass


    @abstractmethod
    def inverse_link(self,X):
        pass

    @abstractmethod
    def variance(self,X):
        pass




class baseSVM(ABC):
    @abstractmethod
    def fit(self,X,y):
        pass
    
    @abstractmethod
    def predict(self,X):
        pass
        
    
    def predict_raw(self,X):
        return X@self.weights +self.bias



