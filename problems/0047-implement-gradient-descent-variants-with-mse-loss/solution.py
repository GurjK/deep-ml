import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    m,n = X.shape # m samples, n features
    
    if method == 'batch':
        for _ in range(n_epochs):
            grad_f = (2/m) * (X.T) @ (X @ weights - y )
            weights  = weights - learning_rate * grad_f
    elif method == 'stochastic':
        for _ in range(n_epochs):
            for data_point in range(m):
                X_sgd = X[data_point,:]

                grad_f = 2 *(X_sgd) * (X_sgd @ weights - y[data_point])
                weights  = weights - learning_rate * grad_f
    else:
        for _ in range(n_epochs):
            for i in range(0,m,batch_size):
                X_Batch = X[i:i+batch_size]
                Y_Batch = y[i:i+batch_size]
                m_batch, n_batch = X_Batch.shape
                grad_f = (2/m_batch) * (X_Batch.T) @ (X_Batch @ weights - Y_Batch )
                weights  = weights - learning_rate * grad_f
    
    return weights