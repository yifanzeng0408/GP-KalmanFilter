import numpy as np
import pandas as pd

def constructReferenceStates(q1=None, q2=None, t_span=None):
    """
    Construct reference state trajectory
    
    Parameters:
    -----------
    q1 : array-like, optional
        Joint 1 position trajectory, automatically generated if None
    q2 : array-like, optional  
        Joint 2 position trajectory, automatically generated if None
    t_span : array-like
        Time sequence
        
    Returns:
    --------
    x_ref : pandas.DataFrame
        DataFrame containing reference states
    """
    
    if q1 is None and q2 is None:
        b1 = np.pi / 15
        b2 = np.pi / 15
        q1 = -np.pi/2 + 65*np.pi/180 * np.sin(b1 * t_span)
        q2 = 3/4 * np.pi * np.sin(b2 * t_span)
    
    # Calculate derivatives
    b1 = np.pi / 15
    b2 = np.pi / 15
    
    # Joint 1 derivatives
    q1_first_deriv = 65 * np.pi/180 * b1 * np.cos(b1 * t_span)
    q1_second_deriv = -65 * np.pi/180 * b1**2 * np.sin(b1 * t_span)
    q1_third_deriv = -65 * np.pi/180 * b1**3 * np.cos(b1 * t_span)
    q1_fourth_deriv = 65 * np.pi/180 * b1**4 * np.sin(b1 * t_span)
    
    # Joint 2 derivatives
    q2_first_deriv = 3/4 * np.pi * b2 * np.cos(b2 * t_span)
    q2_second_deriv = -3/4 * np.pi * b2**2 * np.sin(b2 * t_span)
    q2_third_deriv = -3/4 * np.pi * b2**3 * np.cos(b2 * t_span)
    q2_fourth_deriv = 3/4 * np.pi * b2**4 * np.sin(b2 * t_span)
    
    # Create DataFrame to replace MATLAB table
    x_ref = pd.DataFrame({
        't': t_span,
        'q1': q1,
        'q1_first_deriv': q1_first_deriv,
        'q1_second_deriv': q1_second_deriv,
        'q1_third_deriv': q1_third_deriv,
        'q1_fourth_deriv': q1_fourth_deriv,
        'q2': q2,
        'q2_first_deriv': q2_first_deriv,
        'q2_second_deriv': q2_second_deriv,
        'q2_third_deriv': q2_third_deriv,
        'q2_fourth_deriv': q2_fourth_deriv
    })
    
    return x_ref