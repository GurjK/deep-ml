
import numpy as np

def rmse(y_true, y_pred):
    # Write your code here
    if len(y_true) == 0 or len(y_pred) == 0 or y_true.shape != y_pred.shape:
        raise ValueError
    rmse_res = np.sqrt(np.mean((y_true - y_pred)**2))
    return round(rmse_res,3)
