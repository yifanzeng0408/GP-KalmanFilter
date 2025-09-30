import numpy as np
from numpy.linalg import inv, diag

def twoDofPlanarRobotWithDamping(t, x, tau, taud, exo_sys):
    m1 = exo_sys.m[0]; m2 = exo_sys.m[1]
    l1 = exo_sys.l[0]; l2 = exo_sys.l[1]
    r1 = exo_sys.r[0]; r2 = exo_sys.r[1]
    k1 = exo_sys.k[0]; k2 = exo_sys.k[1]
    d1 = exo_sys.d[0]; d2 = exo_sys.d[1]
    Nm = diag(exo_sys.Nm)
    Nminv = inv(Nm)
    j = exo_sys.j[0]
    
    g = 9.81
    lc1 = l1/2; lc2 = l2/2

    I1 = 1/4*m1*r1**2 + 1/12*m1*l1**2
    I2 = 1/4*m2*r2**2 + 1/12*m2*l2**2     
    
    M = np.array([
        [m1*lc1**2 + I1 + m2*(l1**2+lc2**2+2*l1*lc2*np.cos(x[4])) + I2, m2*(lc2**2+l1*lc2*np.cos(x[4])) + I2],
        [m2*(lc2**2+l1*lc2*np.cos(x[4])) + I2, m2*lc2**2 + I2]
    ])
    
    C = np.array([
        (-m2*l1*lc2*np.sin(x[4]))*x[5]**2 - 2*m2*l1*lc2*np.sin(x[4])*x[1]*x[5],
        m2*l1*lc2*np.sin(x[4])*x[1]**2
    ])
    
    G = np.array([
        m1*lc1*g*np.cos(x[0]) + m2*g*(lc2*np.cos(x[0]+x[4])+l1*np.cos(x[0])),
        m2*g*lc2*np.cos(x[0]+x[4])
    ])                        
                        
    n = C + G
    
    K = np.array([[k1, 0], [0, k2]])
    D = np.array([[d1, 0], [0, d2]])
    J = j * np.eye(2)
    
    Mh, tau_h = human_arm_model(exo_sys, x)

    q_second_derivatives = -inv(M+Mh) @ (n + D @ (np.array([x[1], x[5]]) - Nminv @ np.array([x[3], x[7]])) + 
                                         K @ (np.array([x[0], x[4]]) - Nminv @ np.array([x[2], x[6]])) + tau_h - taud)
    
    theta_second_derivatives = -inv(J) @ (Nminv @ (D @ (Nminv @ np.array([x[3], x[7]]) - np.array([x[1], x[5]])) + 
                                         K @ (Nminv @ np.array([x[2], x[6]]) - np.array([x[0], x[4]]))) - tau)
    
    f_x = np.array([
        x[1], q_second_derivatives[0], x[3], theta_second_derivatives[0],
        x[5], q_second_derivatives[1], x[7], theta_second_derivatives[1]
    ])
    
    dxdt = f_x
    return dxdt