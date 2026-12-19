# --- cell 1 ---
import numpy as np


def split_and_baseline(X, y, train_frac, val_frac, test_frac, seed):
    """Split rows into train/val/test folds, fit something on the training fold, predict the test fold.

    Returns
    -------
    test_predictions : np.ndarray, shape (len(test_idx),)
    train_idx, val_idx, test_idx : 1-D integer arrays forming a partition of range(len(y))
    """
    n = len(X)
    random = np.random.default_rng(seed).permutation(n)
    rand_X = X[random]
    rand_y = y[random]
    train_end = int(n*train_frac)
    val_end = train_end + int(n*val_frac)
    train = rand_X[:train_end,]
    val = rand_X[train_end:val_end,]
    test = rand_X[val_end:,]
    
    train_y = rand_y[:train_end,]
    val_y = rand_y[train_end:val_end,]
    test_y = rand_y[val_end:,]
    
    
    
    # linear regression
    train = np.column_stack([train, np.ones(len(train))])
    test = np.column_stack([test, np.ones(len(test))])
    coefficients = np.linalg.lstsq(train, train_y, rcond=None)[0]
    predictions = test @ coefficients
    
     # Original indices
    train_idx = random[:train_end]
    val_idx = random[train_end:val_end]
    test_idx = random[val_end:]

    return predictions, train_idx, val_idx, test_idx