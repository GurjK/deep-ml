import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
    # Your code here
    n = len(X)
    ols_loss = np.sum((y_true - X @ w)**2)
    lambda_loss = alpha * np.sum(w**2)
    return ((1/n) * ols_loss) + lambda_loss
