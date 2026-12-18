import numpy as np

def impute_missing_data(data: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    """
    Impute missing values in a 2D array using the specified strategy.
    
    Args:
        data: 2D numpy array with missing values represented as np.nan
        strategy: Imputation strategy - 'mean', 'median', or 'mode'
        
    Returns:
        2D numpy array with missing values imputed
    """
    def get_mode(col):
        col = col[~np.isnan(col)]
        values, counts = np.unique(col, return_counts=True)
        return values[np.argmax(counts)]
    
    if strategy == 'mean':
        mean = np.nanmean(data, axis =0)
        data_clean = np.where(np.isnan(data), mean, data)
    
    elif strategy == 'median':
        median = np.nanmedian(data, axis =0)
        data_clean = np.where(np.isnan(data), median, data)
    
    else:

        modes = np.apply_along_axis(get_mode, axis=0, arr=data)
        data_clean = np.where(np.isnan(data), modes, data)

    return data_clean