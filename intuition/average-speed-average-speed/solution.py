def average_speed(speeds):
    # speeds: one per leg, in km/h; every leg is the same distance
    # return one speed for the whole trip  length / speed
    import numpy as np
    return len(speeds) / np.sum(1 / np.array(speeds)) # harmonic mean
