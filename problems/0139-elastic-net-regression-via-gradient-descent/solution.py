import numpy as np

def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    # Implement Elastic Net regression here
    
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0
    for _ in range(max_iter):
        w_orig = w.copy()

        # gradient elastic_net_gradient_descent
        residual = X @ w + b - y
        gradient_w = (1/n_samples) * X.T @ residual  + alpha1 * np.sign(w) + 2 * alpha2 * w
        gradient_b  = (1/n_samples) * np.sum(residual)

        # updates
        w = w - learning_rate *gradient_w
        b = b - learning_rate * gradient_b

        # early escape
        if np.linalg.norm(gradient_w, ord=1) < tol:
            break
        
    return (w,b)

    