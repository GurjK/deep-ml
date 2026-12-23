import numpy as np

def bias_variance_decomp(predictions, y_true):
    """
    Compute the empirical bias-variance decomposition from bootstrap predictions.

    Args:
        predictions: array-like of shape (B, M) - predictions from B models at M test points
        y_true: array-like of shape (M,) - true target values

    Returns:
        dict with keys 'bias_squared', 'variance', 'mse'
    """
    import numpy as np
    predictions_np = np.array(predictions)
    y_true_np = np.array(y_true)
    mean_prediction = np.mean(predictions_np, axis = 0)
    bias_squared = np.mean((y_true_np - mean_prediction)**2)
    variance = np.mean((predictions_np - mean_prediction)**2)
    mse = np.mean((y_true_np - predictions_np)**2)

    return {
        'bias_squared': bias_squared,
        'variance': variance,
        'mse': mse
    }

