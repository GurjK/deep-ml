def careful_slope(xs, ys, caution):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # caution >= 0: how much to distrust a slope built on little evidence
    # return the slope of the line y = slope * x
    import numpy as np
    xs = np.array(xs)
    ys = np.array(ys)

    num = np.sum(xs * ys)
    denom = np.sum(xs**2) + caution
 
    return num / denom if denom != 0 else 0.0

