import numpy as np
from scipy.stats import chi2

def calculate_confidence_set(c_1, X_1, c_2, P_2, prob):
    """
    CALCULATE_CONFIDENCE_SET Summary of this function goes here
    Detailed explanation goes here
    
    Parameters:
    c_1: center of first ellipsoid
    X_1: shape matrix of first ellipsoid
    c_2: center of second ellipsoid  
    P_2: shape matrix of second ellipsoid
    prob: probability level
    
    Returns:
    center: center of resulting ellipsoid
    X_shape: shape matrix of resulting ellipsoid
    """
    
    # Calculate chi-square quantile
    s = chi2.ppf(1 - prob, len(c_1))
    P_2_sigma = s * P_2
    
    # Check if X_1 is empty (all zeros)
    if np.all(X_1 == 0):
        center = c_1
        X_shape = P_2_sigma
    else:
        center, X_shape = sum_two_ellipsoids(c_1, X_1, c_2, P_2_sigma)
    
    return center, X_shape