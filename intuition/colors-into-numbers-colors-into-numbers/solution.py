def encode(color, all_colors):
    # color: one of all_colors, e.g. "green"
    # all_colors: every color there is, e.g. ["red", "green", "blue"]
    # return a list of numbers for this color
    import numpy as np
    all_colors_len = len(all_colors)
    all_colors_np = np.array(all_colors)
    index = np.where(all_colors_np == color)[0][0]
    result = np.eye(all_colors_len, dtype=int)[index]
    return result
