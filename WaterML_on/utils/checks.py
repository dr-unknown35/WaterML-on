import numpy as np
from numbers import Integral


def check_y(y):
    y=np.asarray(y)
    
    
    if y.ndim not in (1, 2):
        raise ValueError(f"Expected y with 1 or 2 dimensions, got shape {y.shape}.")
    
    
    if y.ndim==2 and y.shape[1]==1:
        y=y.ravel() # (n,1) to (n,)
    
    
    if y.shape[0]==0:
        raise ValueError("Input array cannot be empty.")
    
    
    if y.dtype.kind == "f" and not np.isfinite(y).all():
        raise ValueError("Input contains NaN, infinity, or a value too large for dtype.")
    
    
    return y 


def check_X(X):
    X=np.asarray(X,dtype=float)
    
    if X.ndim!=2:
        raise ValueError(f"Expected a 2D array, got shape {X.shape} instead."+("\ntry reshape(-1, 1) for a single feature." if X.ndim==1 else ""))
    
    
    if not np.isfinite(X).all():
        raise ValueError("Input contains NaN, infinity, or a value too large for dtype.")
    
    
    if X.shape[0]==0 or X.shape[1]==0:
        raise ValueError("Input array cannot be empty.")
    
    
    return X




def check_X_y(X,y):
    X,y=check_X(X),check_y(y)
    
    if not (X.shape[0]==y.shape[0]):
        raise ValueError(f"Mismatched row counts for X {X.shape} and y {y.shape}.")
    return X,y



def check_batch_size(batch_size):
    if batch_size is None:
        return None
    if isinstance(batch_size,(bool,np.bool)) or not isinstance(batch_size, Integral):
        raise ValueError(f"batch_size must be a positive integer or None; got {batch_size}")
    batch_size=int(batch_size)
    if batch_size<=0:
        raise ValueError(f"batch_size must be positive; got {batch_size}")
    return batch_size