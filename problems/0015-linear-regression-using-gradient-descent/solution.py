import numpy as np

def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    """
    Perform linear regression using gradient descent.

    Args:
        X: Feature matrix of shape (m, n) where first column is all ones (for intercept)
        y: Target vector of shape (m,)
        alpha: Learning rate
        iterations: Number of gradient descent iterations
    
    Returns:
        Learned weights as a 1D array of shape (n,)
    """
    features_length = len(X)    # m
    data_points = len(X[0]) #n
    weights = np.zeros(data_points)
    for _ in range(iterations):
        # position_new = position - learning_Rate * gradient(f)
        weight_old = weights
        residual = X @ weights - y  # m
        grad_f = (1/features_length) * (X.T @ residual)
        weights = weight_old - alpha * grad_f
    
    return weights