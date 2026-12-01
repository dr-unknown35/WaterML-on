from .base import BaseSolver,BaseLocalSolver
from ..data_utils.preprocessor import _add_intercept
from ..utils.checks import check_batch_size
import numpy as np





class GradientDescent(BaseSolver):
    def __init__(self,epochs=1000,learning_rate=0.28,batch_size=None,penalty=None,alpha=1,l1_ratio=0,decay=0):
        self.epochs=epochs
        self.learning_rate=learning_rate
        self.batch_size=check_batch_size(batch_size)
        self.penalty=penalty
        self.alpha=alpha
        self.l1_ratio=l1_ratio
        self.decay=decay
        self.weights=None
        self.bias=None
        


    def optimize(self,model, X, y,batch_size=None):
        n_samples,n_features=X.shape
        batch_size=batch_size if batch_size is not None else self.batch_size
        batch_size=n_samples if batch_size is None else batch_size
        batch_size=check_batch_size(batch_size)



        n_classes=y.shape[1] if y.ndim > 1 else 1
        self.weights=np.zeros((n_features, n_classes)) if n_classes > 1 else np.zeros(n_features)
        self.bias=np.zeros(n_classes) if n_classes > 1 else 0.0


        for t in range(self.epochs):
            lr_t=self.learning_rate/(1 + self.decay*t)
            for i in range(0,n_samples,batch_size):
                X_batch=X[i:i+batch_size]
                y_batch=y[i:i+batch_size]


                bias_gradient,weights_gradient=model.get_gradient(X_batch,y_batch,self.weights,self.bias)


                weights_gradient+=self._penalty_gradient(self.weights)
                
                
                self.weights-= lr_t*weights_gradient
                if self.penalty in ('L1', 'EN'):
                    self.weights=self._soft_threshold(self.weights,lr_t* self.alpha*(self.l1_ratio if self.penalty=="EN" else 1 ))
                self.bias-= lr_t*bias_gradient

        return [self.bias,self.weights]

class NormalEquations(BaseSolver):
    def optimize(self,model, X, y,batch_size=None):
        X_b=_add_intercept(X)
        weights=np.linalg.inv(X_b.T@X_b) @ X_b.T @ y
        return [weights[0],weights[1:]]


class NewtonsMethod(BaseSolver):
    def __init__(self,learning_rate=1.0,epochs=10,alpha=1.0,penalty=None):
        self.learning_rate=learning_rate
        self.epochs=epochs
        self.alpha=alpha
        self.penalty=penalty
        self.weights=None
        self.bias=None


    def optimize(self,model,X,y,batch_size=None):
        n_samples,n_features=X.shape
        
        #set parameter shapes based on target y
        #2D y (one-hot encoded) = Multinomial: weights=(features, classes), bias=(classes,)
        #1D y = Standard GLM: weights=(features,), bias=scalar
        n_classes=y.shape[1] if y.ndim > 1 else 1
        self.weights=np.zeros((n_features, n_classes)) if n_classes > 1 else np.zeros(n_features)
        self.bias=np.zeros(n_classes) if n_classes > 1 else 0.0
        
        
        for _ in range(self.epochs):
            bias_gradient,weights_gradient= model.get_gradient(X,y,self.weights,self.bias)
            bias_hessian,weights_hessian=model.get_hessian(X,y,self.weights,self.bias)
            
            #flatten weights/gradients to 1D for linear solve 
            #np.linalg.solve requires b to be 1D (M,) and A to be 2D (M, M)
            #for Multinomial, (D, K) becomes (D*K,))
            w_flat= self.weights.ravel()
            w_grad_flat= weights_gradient.ravel()
            
            
            #apply L2 regularization directly in flattened 1D/2D space
            match self.penalty:
                case "L2":
                    w_grad_flat += self.alpha * w_flat
                    weights_hessian+=np.diag(self.alpha*np.ones_like(w_flat))
            
            #note to self : apparently it's more numerically stable to use np.solve instead of explicitly calculating the inverse and multiplying...
            #self.weights-= self.learning_rate*   np.linalg.inv(weights_hessian)@ weights_gradient
            
            
            
            #compute the Newton step $(H^{-1} g)$ in 1D vector space .
            #ridge damping ensures invertibility (especially for Multinomial where softmax probabilities summing to 1 makes the Hessian singular...)
            w_step= np.linalg.solve(weights_hessian+ 1e-8* np.eye(w_flat.size),w_grad_flat)
            #restore the update step to original shape ((D,) or (D, K))
            self.weights-= self.learning_rate*w_step.reshape(self.weights.size)
            
            #convert back to a scalar if bias was initialized as 0.0, otherwise keep (K,) array
            if np.ndim(bias_hessian)==0:
                self.bias-=self.learning_rate*(bias_gradient/bias_hessian)
            else:
                b_step=np.linalg.solve(bias_hessian+ 1e-8*np.eye(self.bias.size),bias_gradient)
                self.bias-=self.learning_rate*b_step

        return [self.bias,self.weights]

    


class LocalWeightedSolver(BaseLocalSolver):
    def optimize(self,model, X_train, y_train, query_point):
        errors=np.sum((X_train-query_point)**2, axis=1)
        W = np.diag(np.exp(-errors /(2*model.tau**2)))
        X_b=_add_intercept(X_train)
        weights=np.linalg.inv(X_b.T @ W @ X_b) @ (X_b.T @ W @ y_train)
        return [weights[0],weights[1:]]



class PerceptronSolver(BaseSolver):
    def __init__(self,epochs=1000,learning_rate=0.28,batch_size=None):
        self.epochs=epochs
        self.learning_rate=learning_rate
        self.batch_size=check_batch_size(batch_size)
        self.weights=None
        self.bias=None
    
    
    def optimize(self,model, X, y,batch_size=None):
        n_samples,n_features=X.shape
        
        batch_size=batch_size if batch_size is not None else self.batch_size
        batch_size=n_samples if batch_size is None else batch_size
        batch_size=check_batch_size(batch_size)
        
        self.weights=np.zeros(n_features)
        self.bias=0
        for _ in range(self.epochs):
            for i in range(0,n_samples,batch_size):
                X_batch=X[i:i+batch_size]
                y_batch=y[i:i+batch_size]
                current_batch_size=X_batch.shape[0]  #account for leftover batch being smaller.
                
                y_pred= model._step((X_batch @ self.weights) + self.bias)
                errors= y_pred-y_batch
                self.weights-= self.learning_rate*(1/current_batch_size)*X_batch.T@errors
                self.bias-= self.learning_rate*(1/current_batch_size)*np.sum(errors)
        return [self.bias,self.weights]