import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    s = np.sum((x - (np.sum(x)/len(x)))**2)/(len(x)-1)

    dic = {"variance": s, "standard_deviation": s**(1/2)}

    return dic
    
    pass