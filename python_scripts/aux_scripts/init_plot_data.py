import numpy as np

def init_plot_data(t):
    plots = {}

    # 初始化空的数组（与 MATLAB 中的 zeros 类似）
    plots['tau_d_KF_hat_plot'] = np.zeros((len(t), 2))
    plots['x_KF_plot'] = np.zeros((len(t), 8))

    plots['AKF_ubs'] = np.zeros((len(t), 10))
    plots['AKF_lbs'] = np.zeros((len(t), 10))
    plots['AKF_cov_plot'] = np.zeros((len(t), 10))

    plots['gptime_plot'] = np.zeros((len(t), 1))

    plots['q'] = np.zeros((len(t), 2))
    plots['qd'] = np.zeros((len(t), 2))
    plots['qdd'] = np.zeros((len(t), 2))

    plots['xtrain'] = np.zeros((len(t), 6))
    plots['ytrain'] = np.zeros((len(t), 2))

    plots['jacvec'] = np.zeros((len(t), 6))

    return plots