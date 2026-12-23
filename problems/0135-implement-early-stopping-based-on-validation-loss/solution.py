from typing import Tuple

def early_stopping(val_losses: list[float], patience: int, min_delta: float) -> Tuple[int, int]:
    # Your code here
    import numpy as np
    best_loss = np.float32('inf')
    new_patience = 0
    best_epoch = 0
    for index,loss in enumerate(val_losses):
        if best_loss - loss >= min_delta:
            best_loss = loss
            new_patience = 0
            best_epoch = index
        else:
            new_patience +=1
            if new_patience >= patience:
                return (index,best_epoch)
    
    return (len(val_losses)-1, best_epoch)


        