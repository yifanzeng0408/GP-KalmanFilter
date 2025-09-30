import numpy as np
import matplotlib.pyplot as plt

def drawSystemStatesNew(system_states_table, x_ref, tau_d, plots):
    # Define primary TUM colors
    tum_blue = np.array([0, 1, 189]) / 255
    # Define secondary TUM colors
    tum_dark_gray = np.array([51, 51, 51]) / 255
    tum_gray = np.array([128, 128, 128]) / 255
    tum_light_gray = np.array([204, 204, 204]) / 255
    # Define accent TUM colors
    tum_green = np.array([162, 173, 0]) / 255
    tum_orange = np.array([227, 114, 34]) / 255
    tum_light_blue = np.array([152, 198, 234]) / 255

    fig_system_states = 0
    
    length_t = len(system_states_table.t)
    plot_step = 1
    
    t = system_states_table.t
    labels_angles = []
    labels_torques = []
        
    # Plot first link angle
    plt.figure("q1")
    plt.plot(t, system_states_table.q1, color=tum_blue, linewidth=1.7)
    labels_angles.append("Simulated trajectory")
    plt.plot(t, x_ref.q1, color=tum_orange, linestyle='--', linewidth=1.2)
    labels_angles.append("Reference trajectory")
    plt.title('Link Angle First Joint ($q_1$)', fontsize=16)
    plt.xlabel('t in s')
    plt.ylabel('$q_1$ in rad', fontsize=14)
    plt.grid(True)
    
    # Plot second link angle
    plt.figure("q2")
    plt.plot(t, system_states_table.q2, color=tum_blue, linewidth=1.7)
    plt.plot(t, x_ref.q2, color=tum_orange, linestyle='--', linewidth=1.2)
    plt.title('Link Angle Second Joint ($q_2$)', fontsize=16)
    plt.xlabel('t in s')
    plt.ylabel('$q_2$ in rad', fontsize=14)
    plt.legend(labels_angles)
    plt.grid(True)
    
    # Plot torque for first motor
    plt.figure("tau1")
    plt.plot(t, system_states_table.tau1, color=tum_green, linewidth=1.7)
    labels_torques = ["Torques with Safety Filter"]
    plt.title('Exerted Torque First Joint ($\\tau_1$)', fontsize=16)
    plt.xlabel('t in s')
    plt.ylabel('$\\tau_1$ in Nm', fontsize=14)
    plt.grid(True)
    
    # Plot torque for second motor
    plt.figure("tau2")
    plt.plot(t, system_states_table.tau2, color=tum_green, linewidth=1.7)
    plt.title('Exerted Torque Second Joint ($\\tau_2$)', fontsize=16)
    plt.xlabel('t in s')
    plt.ylabel('$\\tau_2$ in Nm', fontsize=14)
    plt.legend(labels_torques)
    plt.grid(True)
    
    # plot AKF estimates
    xt = system_states_table.t[0:length_t:plot_step]
    
    # link 1 states
    plt.figure("Link 1 AKF state estimates", figsize=(12, 8))
    plt.suptitle('Link 1 state estimates', fontsize=16)
    
    plt.subplot(2, 2, 1)
    plt.plot(xt, plots.AKF_ubs[0:length_t:plot_step, 0], 'c-.', linewidth=1.2)
    plt.plot(xt, plots.AKF_lbs[0:length_t:plot_step, 0], 'c-.', linewidth=1.2)
    plt.plot(xt, system_states_table.theta1[0:length_t:plot_step], 'r', linewidth=1.5)
    plt.plot(xt, plots.x_KF_plot[0:length_t:plot_step, 0], 'b--', linewidth=1.5)
    plt.legend(['$2\sigma$ ucb', '$2\sigma$ lcb', '$\\theta_m$ true', '$\\theta_m$ estimate'])
    plt.grid(True)
    
    plt.subplot(2, 2, 2)
    plt.plot(xt, plots.AKF_ubs[0:length_t:plot_step, 4], 'c-.', linewidth=1.2)
    plt.plot(xt, plots.AKF_lbs[0:length_t:plot_step, 4], 'c-.', linewidth=1.2)
    plt.plot(xt, system_states_table.theta1_dot[0:length_t:plot_step], 'r', linewidth=1.5)
    plt.plot(xt, plots.x_KF_plot[0:length_t:plot_step, 4], 'b--', linewidth=1.5)
    plt.legend(['$2\sigma$ ucb', '$2\sigma$ lcb', '$\\dot{\\theta}_m$ true', '$\\dot{\\theta}_m$ estimate'])
    plt.grid(True)
    
    plt.subplot(2, 2, 3)
    plt.plot(xt, plots.AKF_ubs[0:length_t:plot_step, 2], 'c-.', linewidth=1.2)
    plt.plot(xt, plots.AKF_lbs[0:length_t:plot_step, 2], 'c-.', linewidth=1.2)
    plt.plot(xt, system_states_table.q1[0:length_t:plot_step] - system_states_table.theta1[0:length_t:plot_step], 'r', linewidth=1.5)
    plt.plot(xt, plots.x_KF_plot[0:length_t:plot_step, 2], 'b--', linewidth=1.5)
    plt.legend(['$2\sigma$ ucb', '$2\sigma$ lcb', '$x_s$ true', '$x_s$ estimate'])
    plt.grid(True)
    
    plt.subplot(2, 2, 4)
    plt.plot(xt, plots.AKF_ubs[0:length_t:plot_step, 6], 'c-.', linewidth=1.2)
    plt.plot(xt, plots.AKF_lbs[0:length_t:plot_step, 6], 'c-.', linewidth=1.2)
    plt.plot(xt, system_states_table.q1_dot[0:length_t:plot_step] - system_states_table.theta1_dot[0:length_t:plot_step], 'r', linewidth=1.5)
    plt.plot(xt, plots.x_KF_plot[0:length_t:plot_step, 6], 'b--', linewidth=1.5)
    plt.legend(['$2\sigma$ ucb', '$2\sigma$ lcb', '$\\dot{x}_s$ true', '$\\dot{x}_s$ estimate'])
    plt.grid(True)
    
    # link 2 states
    plt.figure("Link 2 AKF state estimates", figsize=(12, 8))
    plt.suptitle('Link 2 state estimates', fontsize=16)
    
    plt.subplot(2, 2, 1)
    plt.plot(xt, plots.AKF_ubs[0:length_t:plot_step, 1], 'c-.', linewidth=1.2)
    plt.plot(xt, plots.AKF_lbs[0:length_t:plot_step, 1], 'c-.', linewidth=1.2)
    plt.plot(xt, system_states_table.theta2[0:length_t:plot_step], 'r', linewidth=1.5)
    plt.plot(xt, plots.x_KF_plot[0:length_t:plot_step, 1], 'b--', linewidth=1.5)
    plt.legend(['$2\sigma$ ucb', '$2\sigma$ lcb', '$\\theta_m$ true', '$\\theta_m estimate$'])
    plt.grid(True)
    
    plt.subplot(2, 2, 2)
    plt.plot(xt, plots.AKF_ubs[0:length_t:plot_step, 5], 'c-.', linewidth=1.2)
    plt.plot(xt, plots.AKF_lbs[0:length_t:plot_step, 5], 'c-.', linewidth=1.2)
    plt.plot(xt, system_states_table.theta2_dot[0:length_t:plot_step], 'r', linewidth=1.5)
    plt.plot(xt, plots.x_KF_plot[0:length_t:plot_step, 5], 'b--', linewidth=1.5)
    plt.legend(['$2\sigma$ ucb', '$2\sigma$ lcb', '$\\dot{\\theta}_m$ true', '$\\dot{\\theta}_m$ estimate'])
    plt.grid(True)
    
    plt.subplot(2, 2, 3)
    plt.plot(xt, plots.AKF_ubs[0:length_t:plot_step, 3], 'c-.', linewidth=1.2)
    plt.plot(xt, plots.AKF_lbs[0:length_t:plot_step, 3], 'c-.', linewidth=1.2)
    plt.plot(xt, system_states_table.q2[0:length_t:plot_step] - system_states_table.theta2[0:length_t:plot_step], 'r', linewidth=1.5)
    plt.plot(xt, plots.x_KF_plot[0:length_t:plot_step, 3], 'b--', linewidth=1.5)
    plt.legend(['$2\sigma$ ucb', '$2\sigma$ lcb', '$x_s$ true', '$x_s$ estimate'])
    plt.grid(True)
    
    plt.subplot(2, 2, 4)
    plt.plot(xt, plots.AKF_ubs[0:length_t:plot_step, 7], 'c-.', linewidth=1.2)
    plt.plot(xt, plots.AKF_lbs[0:length_t:plot_step, 7], 'c-.', linewidth=1.2)
    plt.plot(xt, system_states_table.q2_dot[0:length_t:plot_step] - system_states_table.theta2_dot[0:length_t:plot_step], 'r', linewidth=1.5)
    plt.plot(xt, plots.x_KF_plot[0:length_t:plot_step, 7], 'b--', linewidth=1.5)
    plt.legend(['$2\sigma$ ucb', '$2\sigma$ lcb', '$\\dot{x}_s$ true', '$\\dot{x}_s$ estimate'])
    plt.grid(True)
    
    # external torque estimate
    plt.figure("External torque estimates", figsize=(10, 8))
    
    x2 = np.concatenate([xt, np.flip(xt)])
    conf_region1 = np.concatenate([plots.AKF_lbs[0:length_t:plot_step, 8], np.flip(plots.AKF_ubs[0:length_t:plot_step, 8])])
    
    plt.subplot(2, 1, 1)
    plt.title('Link1 external torque estimation', fontsize=16)
    plt.fill(x2, conf_region1, color=[0, 1, 1], alpha=0.3)
    plt.plot(xt, plots.tau_d_KF_hat_plot[0:length_t:plot_step, 0], 'b', linewidth=2.5)
    plt.plot(xt, tau_d[0:length_t:plot_step, 0], '--', color=tum_orange, linewidth=3)
    plt.legend(['$90\%$ error bound', 'AKF estimate $\\hat{\\tau}_{ext,1}$', 'true external torque $\\tau_{ext,1}$'])
    plt.xlabel('time [s]')
    plt.ylabel('torque [Nm]')
    plt.grid(True)
    
    conf_region2 = np.concatenate([plots.AKF_ubs[0:length_t:plot_step, 9], np.flip(plots.AKF_lbs[0:length_t:plot_step, 9])])
    
    plt.subplot(2, 1, 2)
    plt.title('Link2 external torque estimation', fontsize=16)
    plt.fill(x2, conf_region2, color=[0, 1, 1], alpha=0.3)
    plt.plot(xt, plots.tau_d_KF_hat_plot[0:length_t:plot_step, 1], 'b', linewidth=2.5)
    plt.plot(xt, tau_d[0:length_t:plot_step, 1], '--', color=tum_orange, linewidth=3)
    plt.legend(['$90\%$ error bound', 'AKF estimate $\\hat{\\tau}_{ext,2}$', 'true external torque $\\tau_{ext,2}$'])
    plt.xlabel('time [s]')
    plt.ylabel('torque [Nm]')
    plt.grid(True)
    
    # AKF estimate variance
    plt.figure("AKF estimate variances")
    plt.plot(xt, plots.AKF_cov_plot[0:length_t:plot_step, :], linewidth=2.5)
    plt.title('Augmented KF covariance estimate', fontsize=16)
    plt.legend()
    plt.grid(True)
    
    plt.show()
    
    return fig_system_states