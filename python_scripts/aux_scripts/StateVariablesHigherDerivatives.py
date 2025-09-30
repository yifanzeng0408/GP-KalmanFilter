import numpy as np
from numpy.linalg import inv

def StateVariablesHigherDerivatives(x, tau, exo_system):
    """
    Returns theta_second_deriv, M, n for the exoskeleton system
    
    Parameters:
    -----------
    x : array-like
        State vector [q1, q1_dot, theta1, theta1_dot, q2, q2_dot, theta2, theta2_dot]
    tau : array-like
        Torque vector [tau1, tau2]
    exo_system : object
        Exosystem object containing system parameters
        
    Returns:
    --------
    theta_second_deriv : numpy.ndarray
        Second derivative of motor angles [theta1_ddot, theta2_ddot]
    M : numpy.ndarray
        Mass/inertia matrix (2x2)
    n : numpy.ndarray
        Combined Coriolis and gravitational forces vector
    """
    
    # System parameters and convenient variable naming
    l = exo_system.l 
    m = exo_system.m
    r = exo_system.r
    k = exo_system.k
    d = exo_system.d 
    j = exo_system.j 
    Nminv = exo_system.Nminv
    
    g = 9.81
    lc1 = l[0] / 2
    lc2 = l[1] / 2

    I1 = 1/4 * m[0] * r[0]**2 + 1/12 * m[0] * l[0]**2
    I2 = 1/4 * m[1] * r[1]**2 + 1/12 * m[1] * l[1]**2    

    # Calculate second derivative of link angles 
    D = np.array([[d[0], 0], [0, d[1]]])
    K = np.array([[k[0], 0], [0, k[1]]])
    J = np.diag([j[0], j[1]])
    
    # Inertia matrix
    M = np.array([
        [m[0]*lc1**2 + I1 + m[1]*(l[0]**2 + lc2**2 + 2*l[0]*lc2*np.cos(x[4])) + I2, 
         m[1]*(lc2**2 + l[0]*lc2*np.cos(x[4])) + I2],
        [m[1]*(lc2**2 + l[0]*lc2*np.cos(x[4])) + I2, 
         m[1]*lc2**2 + I2]
    ])
    
    # Gravitational forces
    G = np.array([
        m[0]*lc1*g*np.cos(x[0]) + m[1]*g*(lc2*np.cos(x[0] + x[4]) + l[0]*np.cos(x[0])),
        m[1]*g*lc2*np.cos(x[0] + x[4])
    ])  
    
    # Coriolis forces
    C = np.array([
        (-m[1]*l[0]*lc2*np.sin(x[4])) * x[5]**2 - 2*m[1]*l[0]*lc2*np.sin(x[4]) * x[1] * x[5],
        m[1]*l[0]*lc2*np.sin(x[4]) * x[1]**2
    ])                    
    
    n = C + G
    
    # Calculate theta second derivatives
    # Convert state vectors to appropriate forms
    theta_dot = np.array([x[3], x[7]])  # [theta1_dot, theta2_dot]
    q_dot = np.array([x[1], x[5]])      # [q1_dot, q2_dot]
    theta = np.array([x[2], x[6]])      # [theta1, theta2]
    q = np.array([x[0], x[4]])          # [q1, q2]
    
    # Calculate theta_second_deriv
    term1 = Nminv @ (D @ (Nminv @ theta_dot - q_dot))
    term2 = K @ (Nminv @ theta - q)
    theta_second_deriv = inv(J) @ tau - inv(J) @ (term1 + term2)
    
    return theta_second_deriv, M, n
