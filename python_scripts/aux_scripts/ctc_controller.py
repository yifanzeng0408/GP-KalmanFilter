import numpy as np
from numpy import linalg

def ctc_controller(exo_sys, current_x, theta_second_deriv, M, n, x_ref, i, sim_phase):
    J = diag(exo_sys.j)
    Mh, tau_h = human_arm_model(exo_sys, current_x)
    u_CTC = n + diag(exo_sys.Nm) @ (J @ theta_second_deriv) + tau_h

    if sim_phase == 3:
        K_p = np.array([[1000, 0], [0, 1000]])
        K_d = np.array([[1000, 0], [0, 1000]])
        K_p = np.array([[50, 0], [0, 50]])
        K_d = np.array([[50, 0], [0, 50]])
    else:
        K_p = np.array([[50, 0], [0, 50]])
        K_d = np.array([[50, 0], [0, 50]])
        # K_p = np.array([[1, 0], [0, 1]])
        # K_d = np.array([[1, 0], [0, 1]])

    u_PD = -K_p @ (np.array([x_ref.q1[i], x_ref.q2[i]]) - np.array([current_x[0], current_x[4]])) - \
           K_d @ (np.array([x_ref.q1_first_deriv[i], x_ref.q2_first_deriv[i]]) - np.array([current_x[1], current_x[5]]))

    # disp('tracking error e')
    # [x_ref.q1(i); x_ref.q2(i)]  - [current_x(1); current_x(5)];
    # disp('tracking error e_d')
    # [x_ref.q1_first_deriv(i); x_ref.q2_first_deriv(i)]  - [current_x(2); current_x(6)];

    qddref = np.array([x_ref.q1_second_deriv[i], x_ref.q1_second_deriv[i]])
    tau = exo_sys.Nminv @ ((M + Mh) @ (qddref - u_PD) + u_CTC)
    return tau