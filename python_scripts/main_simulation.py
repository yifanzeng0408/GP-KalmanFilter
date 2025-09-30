import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import block_diag
from aux_scripts.constructReferenceStates import constructReferenceStates
from aux_scripts.copySystemStatesToTable import copySystemStatesToTable
from aux_scripts.ctc_controller import ctc_controller
from config import config
from GP_AEKF_bounds import GP_AEKF_bounds
import pandas as pd
import time

# Initialize Augmented Kalman Filter (AKF)
exo_system = config()
AKF = GP_AEKF_bounds()
# set nominal model for AKF
AKF.nom_model = exo_system
AKF.sample_time = 0.01
# initialize LoG-GP model in AKF

# set training data region X for LoG-GP error bounds based on the given trajectory
b12 = np.pi / 15
Xte = np.array([
    [-np.pi/2 + 65*np.pi/180, -np.pi/2],
    [3/4*np.pi, 0],
    [65*np.pi/180*b12, -65*np.pi/180*b12],
    [3/4*np.pi*b12, -3/4*np.pi*b12],
    [0.0883, -0.2721],
    [0.5596, -0.2055]
])

# initialize LoG-GP models
AKF.init_log_gp(Xte)

# Augmented Kalman Filter parameters
# uncertainty (variance) of assumed disturbance dynamics
Q_KF = 1 * 1.0e-3 * np.eye(exo_system.dofs * 4)
Qdist = 1 * 1.0e-2
# Append disturbance state covariances
Q_KF = block_diag(Q_KF, Qdist * np.eye(exo_system.distorder * 2))
R_KF = 1.0e-9 * np.eye(exo_system.dofs * 4)
AKF.Q = Q_KF
AKF.R = R_KF

# set simulation phases
sim_phases = [1, 2]  # 1: training % 2: estimation with learning (no exo torque) 
# 3: estimation with learning (exo active) % 4: with GP uncertainty (exo counteracting)

# Run simulation loop
for phase in range(len(sim_phases)):
    # AKF must be returned again to retain trained GP-model
    AKF = run_sim(AKF, sim_phases[phase])

def run_sim(AKF, sim_phase):
    """
    run_sim: Main simulation function playing one phase
    """
    # plot results
    draw_system_states = True
    # animate simulation
    animate_system = False
    # save results in .mat file
    save_results = False
    save_training_data = True

    # simulation sample time and duration
    sample_time = AKF.sample_time
    stop_time = 15
    t_span = np.arange(0, stop_time + sample_time, sample_time)
    
    # LoG-GP torque learning phase
    # step where training begins
    learning_start = 3
    # step where training stops
    learning_stop = int(stop_time / sample_time) - 1
    # samples skipped during learning:
    learning_step = 1      # 1 = all samples used, 10 = every 10th sample used
    remove_data_start = 0
    remove_data_end = 0

    # Construct reference trajectory
    x_ref = constructReferenceStates([], [], t_span)

    # simulated artificial motor torque (phase 3)
    tau_h = np.zeros((len(t_span), 2))
    sigma_d_sq = 1
    tau_exo1 = -np.real(3/np.sqrt(sigma_d_sq*2*np.pi)*np.exp(-(t_span-3.5)**2/(2*sigma_d_sq))) - \
                np.real(2/np.sqrt(sigma_d_sq*2*np.pi)*np.exp(-(t_span-11.5)**2/(2*sigma_d_sq)))
    sigma_d_sq = 0.8
    tau_exo2 = -np.real(2/np.sqrt(sigma_d_sq*2*np.pi)*np.exp(-(t_span-2.5)**2/(2*sigma_d_sq))) - \
                np.real(1/np.sqrt(sigma_d_sq*2*np.pi)*np.exp(-(t_span-12.5)**2/(2*sigma_d_sq)))

    # Initialize system for simulation
    x0 = [x_ref.q1[0], x_ref.q1_first_deriv[0], 0, 0,
          x_ref.q2[0], x_ref.q2_first_deriv[0], 0, 0]
    
    # Create DataFrame for system states (替代MATLAB的table)
    var_names = ['t', 'q1', 'q1_dot', 'theta1', 'theta1_dot', 'q2', 'q2_dot', 'theta2', 'theta2_dot',
                 'v1', 'v2', 'u_dot1', 'u_dot2', 'u1', 'u2', 'tau1', 'tau2']
    system_states = pd.DataFrame(np.zeros((len(t_span), len(var_names))), columns=var_names)
    system_states['t'] = t_span

    # Start conditions
    current_x = np.array(x0)
    tau_m = np.zeros(2)
    # Save system states
    system_states = copySystemStatesToTable(system_states, 0, t_span[0], current_x, tau_m)

    # Augmented KF initialization
    # initial AKF state
    # initial system state known (uncertainty = 0), external torque unknown (uncertainty = 1)
    P_KF = block_diag(0.01 * np.eye(AKF.nom_model.dofs * 4), 
                      0.05 * np.eye(AKF.nom_model.distorder * AKF.nom_model.dofs))

    x_KF_hat = np.array([
        current_x[2], current_x[6], 
        current_x[0] - current_x[2] / AKF.nom_model.Nm[0], 
        current_x[4] - current_x[6] / AKF.nom_model.Nm[1],
        current_x[3], current_x[7], 
        current_x[1] - current_x[3] / AKF.nom_model.Nm[0], 
        current_x[5] - current_x[7] / AKF.nom_model.Nm[1],
        0, *np.zeros(AKF.nom_model.distorder - 1), 0.3800, *np.zeros(AKF.nom_model.distorder - 1)
    ])
    
    # initial error set (zero)
    X_0 = np.zeros((AKF.nom_model.dofs * (4 + AKF.nom_model.distorder), 
                    AKF.nom_model.dofs * (4 + AKF.nom_model.distorder)))
    
    # set AKF initial values
    AKF.initialize(x_KF_hat, P_KF, X_0)

    # setup plotting storage variables
    plots = init_plot_data(t_span)
    # initialize first plot value
    plots.x_KF_plot[0, :] = x_KF_hat[0:8]
    plots.tau_d_KF_hat_plot[0, :] = [x_KF_hat[8], x_KF_hat[8 + AKF.nom_model.distorder]]
    
    # initialize computing time storage
    tloggp = 0
    t_akf_pred = 0
    t_akf_upd = 0

    # start simulation loop
    for i in range(len(t_span) - 1):
        # Compute control for system
        theta_second_deriv, M, n = StateVariablesHigherDerivatives(current_x, tau_m, AKF.nom_model)
        tau_m = ctc_controller(AKF.nom_model, current_x, theta_second_deriv, M, n, x_ref, i, sim_phase)
        
        if sim_phase >= 2:
            # human becomes active
            tau_h[i, :] = ctc_controller_human(AKF.nom_model, current_x, theta_second_deriv, M, n, x_ref, i, sim_phase)
            if sim_phase >= 3:
                # active exo (additionally)
                tau_m = AKF.nom_model.Nminv @ np.array([tau_exo1[i], tau_exo2[i]])
            else:
                # passive exo
                tau_m = np.array([0.0, 0.0])

        # Save system states
        system_states = copySystemStatesToTable(system_states, i, t_span[i], current_x, tau_m)
        
        # wait for second step (numerical differentiation)
        if i > 0:
            # Get fresh measurements from system
            meas = get_measurements(system_states, current_x, i, sample_time)

            if sim_phase == 1:
                # LoG-GP torque residual learning
                if i == learning_start:
                    print('start training')
                
                if (i >= learning_start) and (i < learning_stop):
                    # check if current point should be added to training set
                    if (i - learning_start) % learning_step == 0:
                        if i <= remove_data_start or i >= remove_data_end:
                            # current state x
                            x_train = np.concatenate([meas.q, meas.qd, meas.qdd])
                            
                            start_time = time.time()
                            # update LoG-GP with new sample
                            y_train = AKF.train_log_gp(tau_m, x_train, meas.thetadd_m)
                            
                            tupdate = time.time() - start_time
                            tloggp = tloggp + tupdate
                            plots.gptime_plot[i:i+learning_step] = tupdate / 2
                            plots.q[i, :] = meas.q
                            plots.qd[i, :] = meas.qd
                            plots.qdd[i, :] = meas.qdd
                            
                            plots.xtrain[i, :] = x_train
                            plots.ytrain[i, :] = y_train

            else:
                # Kalman Filter augmented state estimation approach
                start_time = time.time()

                # AKF prediction (x_k|k-1)
                jacvec = AKF.predict(tau_m)

                tpredict = time.time() - start_time
                t_akf_pred = t_akf_pred + tpredict

                start_time = time.time()
                # AKF update step (x_k|k-1)->(x_k|k) using measurement
                # augmented KF measurement vector
                y_meas = np.concatenate([
                    meas.theta_m, 
                    meas.q - AKF.nom_model.Nminv @ meas.theta_m,
                    meas.thetad_m, 
                    meas.qd - AKF.nom_model.Nminv @ meas.thetad_m
                ])
                
                # update estimate using fresh measurement (y_meas)
                AKF.update(y_meas)

                tupdate = time.time() - start_time
                t_akf_upd = t_akf_upd + tupdate

                # Get state and covariance estimate from augmented state KF
                x_KF_hat = AKF.x_hat
                P_KF = AKF.P

                # save plot values
                plots.x_KF_plot[i, :] = x_KF_hat[0:8]
                plots.tau_d_KF_hat_plot[i, 0] = x_KF_hat[8]
                plots.tau_d_KF_hat_plot[i, 1] = x_KF_hat[8 + AKF.nom_model.distorder]
                
                plots.q[i, :] = meas.q
                plots.qd[i, :] = meas.qd
                plots.qdd[i, :] = meas.qdd
                plots.jacvec[i, :] = jacvec
                        
                # calculate confidence bounds for estimate plot
                # uncertainty sigma bounds
                P_KF_bounds = np.sqrt(AKF.delta * P_KF)
                # interval bounds from ellipsoid shape matrix
                X_mean_bounds = np.sqrt(np.diag(AKF.X_hat_est))
                # ids of estimated SEA states + active human torque
                ids = list(range(8)) + [8, 8 + AKF.nom_model.distorder]
                
                # calculate upper and lower bounds for each state
                for idx, k in enumerate(ids):
                    plots.AKF_ubs[i, idx] = x_KF_hat[k] + P_KF_bounds[k, k] + X_mean_bounds[k]
                    plots.AKF_lbs[i, idx] = x_KF_hat[k] - P_KF_bounds[k, k] - X_mean_bounds[k]
                    plots.AKF_cov_plot[i, idx] = P_KF_bounds[k, k]

        # Compute system at next time step i+1
        def system_dynamics(x, t):
            return twoDofPlanarRobotWithDamping(t, x, tau_m, tau_h[i, :], AKF.nom_model)
        
        x_sol = odeint(system_dynamics, current_x, [t_span[i], t_span[i+1]])
        print(f"{i} | {t_span[i+1]:.4f}")
        current_x = x_sol[-1, :]

    # Get final system states and computation times
    system_states = system_states.iloc[0:int(stop_time/sample_time)]
    x_ref = x_ref.iloc[0:int(stop_time/sample_time)] if hasattr(x_ref, 'iloc') else x_ref[0:int(stop_time/sample_time)]

    if sim_phase == 1:
        tloggp = tloggp / (learning_stop - learning_start)
        print(f'average LoG-GP update step time: {tloggp:.6f}s')
    else:
        t_akf_pred = t_akf_pred / (len(t_span) - 1)
        print(f'average AKF prediction step time: {t_akf_pred:.6f}s')
        t_akf_upd = t_akf_upd / (len(t_span) - 1)
        print(f'average AKF update step time: {t_akf_upd:.6f}s')

    # Plots and Animation
    if draw_system_states:
        fig_system_states = drawSystemStatesNew(system_states, x_ref, tau_h, plots)

    if animate_system:
        tau_m_array = system_states[['tau1', 'tau2']].values
        l = AKF.nom_model.l
        fig_simulation, video_handle = drawAnimatedSystem(system_states.t.values, 
                                                         system_states.iloc[:, 1:9].values, 
                                                         x_ref, l, tau_m_array, tau_h, plots)
        
    # save simulation results in file
    if save_results:
        tau_m_array = system_states[['tau1', 'tau2']].values
        t = system_states.t.values
        x = system_states.iloc[:, 1:9].values
        results_file = f'simdata_phase_{sim_phase}.mat'
        l = AKF.nom_model.l
        # 使用scipy.io.savemat保存为.mat文件
        from scipy.io import savemat
        savemat(results_file, {
            't': t, 'x': x, 'x_ref': x_ref, 'l': l, 
            'tau_m': tau_m_array, 'tau_h': tau_h, 'plots': plots
        })

    if save_training_data and sim_phase == 1:
        x_train_plot = plots.xtrain[learning_start:learning_stop-1, :]
        y_train_plot = plots.ytrain[learning_start:learning_stop-1, :]
        np.savez('loggptraindat.npz', x_train_plot=x_train_plot, y_train_plot=y_train_plot)

    return AKF