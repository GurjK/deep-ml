def fit_score(actual, predicted):
    # actual, predicted: one number per day
    # return 1 for perfect, 0 for no better than always guessing the average
    
    # concept is R - squared?
    import numpy as np
    ssr = np.mean((np.array(actual) - np.array(predicted))**2)
    sst = np.mean((np.array(actual) - np.mean(np.array(actual)))**2)
    return 1 - (ssr / sst)