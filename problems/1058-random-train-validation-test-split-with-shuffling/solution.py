import numpy as np

def random_split(data: np.ndarray, train_frac: float, validation_frac: float, seed: int = 123) -> list:
    """
    Randomly split a dataset into train, validation, and test subsets.
    """
    # Your code here
    n = len(data)
    rand = np.random.default_rng(seed).permutation(n)
    train_end = int(n * train_frac)
    val_end = train_end +  int(n* validation_frac)
    
    shuffled = data[rand]

    train = shuffled[:train_end,]
    val = shuffled[train_end:val_end,]
    test = shuffled[val_end:,]

    return train,val,test