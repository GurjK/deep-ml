import numpy as np

def rescale(known, listings):
    # known: the houses on the books, one row each: [price, rooms, km to the station] (a numpy array)
    # listings: this week's new listings, the same three columns (a numpy array)
    # return known, listings: both tables, rescaled so every column counts fairly
    

    mean = np.mean(known, axis=0)
    std = np.std(known, axis=0)

    std = np.where(std == 0, 1, std)

    known_scaled = (known - mean) / std
    listings_scaled = (listings - mean) / std

    return known_scaled, listings_scaled
