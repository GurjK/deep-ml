def honest_score(predictions, answers, trained_on):
    # predictions: what the model guessed for each of this month's customers, 1 = comes back, 0 = doesn't (a numpy array)
    # answers: what each customer really did, 1 = came back, 0 = didn't (a numpy array)
    # trained_on: 1 where the model was trained on that customer (it saw the answer), else 0 (a numpy array)
    # return the model's score: higher is better
    import numpy as np
    t_np = np.array(trained_on)
    p_np = np.array(predictions)
    a_np = np.array(answers)
    
    good_mask = np.where(t_np == 0)
    
    p_good = p_np[good_mask]
    a_good = a_np[good_mask]

    return np.sum(p_good == a_good) / len(a_good)
