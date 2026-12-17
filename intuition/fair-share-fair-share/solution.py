def typical(values):
    # values: a list of numbers
    # return one number that stands for the whole list
    import numpy as np
    values_np = np.array(values)
    return np.mean(values_np)