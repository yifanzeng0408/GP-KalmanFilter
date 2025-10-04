import numpy as np
import os
import scipy
from scipy.linalg import expm, inv
from MOE_LOG_GP_bounds import MOE_LOG_GP_bounds

# # 占位符函数 (需要你自己实现)
# def calculate_confidence_set(x_hat, X_hat_est, zero_center, P, delta):
#     # TODO: 实现置信集计算
#     return None, np.eye(len(x_hat))

# def compute_remainder_overapproximations(conf_set, l_mu, l_sigma, dofs):
#     # TODO: 实现余项界计算
#     return np.ones_like(l_mu), np.ones_like(l_sigma)

# def ellipsoid_from_rectangle(bounds):
#     # TODO: 将矩形界转换为椭球界
#     return np.diag(bounds.flatten())

# def sum_two_ellipsoids(center1, X1, center2, X2):
#     # TODO: 椭球 Minkowski 和的外包络
#     return None, X1 + X2

# # 主类
class GP_AEKF_bounds:
    """
    External torque estimation using augmented Kalman filter (AKF).
    Implements GP-AEKF with (debug version) Lipschitz bounds.
    """

    def __init__(self):
        # Parameters
        self.enable_learning = 1
        self.sample_time = None
        self.Q = None
        self.R = None

        # States
        self.x_hat = None
        self.P = None
        self.X_hat_pred = None
        self.X_hat_est = None
        self.delta = 0.1

        self.nom_model = None
        self.discretization_mode = 1

        # Protected attributes
        self.x_hat_pred = None
        self.P_pred = None
        self.x_hat_km1 = None
        self.state_eye = None
        self.disc_sys = None

        self.loggp = None
        self.mu_gp = None
        self.var_gp = None
        self.jac_gp = None
        self.dofs = None
        self.distorder = None

    def initialize(self, x0, P0, X0):
        print("Initializing augmented Kalman filter...")
        self.dofs = self.nom_model.dofs
        self.distorder = self.nom_model.distorder
        self.x_hat = x0
        self.P = P0
        self.X_hat_est = X0

        self.state_eye = np.eye(self.dofs * (4 + self.distorder))
        self.x_hat_km1 = self.x_hat
        self.jac_gp = np.zeros((self.dofs * 4, self.dofs))
        self.mu_gp = np.zeros((self.dofs, 1))
        self.var_gp = np.zeros((self.dofs, 1))

    def init_log_gp(self, Xte):
        print("Setup of MoE-LoG-GP ...")
        self.loggp = []
        for i in range(self.nom_model.dofs):
            gp_model = MOE_LOG_GP_bounds()
            # 构建文件名
            paramfile = f'hyperparam_dim_{i+1}.mat'
            
            # 检查文件是否存在
            if not os.path.exists(paramfile):
                print(f"Warning: Parameter file {paramfile} not found, using default values")
                # 使用默认值 - 创建 6x1 的数组
                ls = np.array([[1.0], [1.0], [1.0], [1.0], [1.0], [1.0]])
                sf = 1.0
                sn = 0.1
            else:
                # 加载.mat文件
                mat_data = scipy.io.loadmat(paramfile)
                
                # 提取参数
                ls = mat_data['ls']  # 保持为 (6, 1) 的数组
                sf = mat_data['sf'].item() if 'sf' in mat_data else 1.0
                sn = mat_data['sn'].item() if 'sn' in mat_data else 0.1
            
            # 设置GP超参数 - 对ls的每个元素取最小值
            # MATLAB: min(10^6, ls) 会对矩阵的每个元素操作
            ls_limited = np.minimum(10**6, ls)
            gp_model.sigL = ls_limited
            gp_model.sigF = sf
            gp_model.sigN = sn
            gp_model.pts = 100
            gp_model.loadHyp = False
            gp_model.wo = 100
            gp_model.divMethod = 1
            gp_model.xSize = 3 * self.nom_model.dofs
            gp_model.delta = self.delta
            gp_model.N = 10
            gp_model.setupData(Xte)
            self.loggp.append(gp_model)

    def train_log_gp(self, tau_m, x_train, theta_m_dd_meas):
        q = x_train[:self.dofs]
        qd = x_train[self.dofs:2*self.dofs]
        qdd = x_train[2*self.dofs:3*self.dofs]

        uhat = self.nom_model.inverse_dynamics(q, qd, qdd)
        u_motor = np.diag(self.nom_model.Nm) @ (tau_m - self.nom_model.J @ theta_m_dd_meas)
        f_h = u_motor - uhat

        for dim in range(self.dofs):
            self.loggp[dim].update(x_train, f_h[dim])
        return f_h

    def predict(self, tau_m):
        self.nom_model.x = self.x_hat
        ft = self.nom_model.fwd_dynamics(tau_m)
        A, B, C = self.nom_model.fwd_dyn_jacobian(tau_m)
        linsys = {"A": A, "B": B, "C": C}

        l_mu = np.ones((self.dofs * (4 + self.distorder), 1))
        Q_GP_KF = self.Q.copy()
        zero_center = np.zeros((self.dofs * (4 + self.distorder), 1))

        if self.enable_learning == 1:
            add_gp_trans, add_gp_jac, add_gp_var, eta, beta, l_sigma, Minv, jacvec = self.get_GP_prediction()
            ft[self.dofs*3:self.dofs*4] -= add_gp_trans.flatten()
            Q_GP_KF[self.dofs*3:self.dofs*4, self.dofs*3:self.dofs*4] += add_gp_var
            linsys["A"][6:8, 0:8] -= add_gp_jac

        self.disc_sys = self.get_discrete_linear_sys(linsys, Q_GP_KF)
        self.x_hat_pred = self.x_hat + self.sample_time * ft

        _, conf_set = calculate_confidence_set(self.x_hat, self.X_hat_est, zero_center, self.P, self.delta)
        ub_EKF_lin, ub_GP_sigma = compute_remainder_overapproximations(conf_set, l_mu, np.ones_like(l_mu), self.dofs)

        GP_err = eta
        GP_err = self.sample_time * Minv @ GP_err
        b_GP_err = zero_center.copy()
        b_GP_err[self.dofs*3:self.dofs*4] += GP_err

        X_GP_err = ellipsoid_from_rectangle(b_GP_err)
        X_lin_err = ellipsoid_from_rectangle(ub_EKF_lin)
        _, X_pred_err = sum_two_ellipsoids(zero_center, X_GP_err, zero_center, X_lin_err)

        X_pred_lin = self.disc_sys["A"] @ self.X_hat_est @ self.disc_sys["A"].T
        _, self.X_hat_pred = sum_two_ellipsoids(self.x_hat_pred, X_pred_lin, zero_center, X_pred_err)
        self.P_pred = self.disc_sys["A"] @ self.P @ self.disc_sys["A"].T + self.disc_sys["Q"]

    def get_discrete_linear_sys(self, linsys, Q_KF):
        disc_sys = {}
        if self.discretization_mode == 1:
            disc_sys["A"] = self.state_eye + linsys["A"] * self.sample_time
            disc_sys["B"] = linsys["B"] * self.sample_time
            disc_sys["Q"] = Q_KF * self.sample_time
        else:
            H1 = np.block([
                [linsys["A"], linsys["B"]],
                [np.zeros((linsys["B"].shape[1], linsys["A"].shape[0] + linsys["B"].shape[1]))]
            ])
            H2 = np.block([
                [-linsys["A"], Q_KF],
                [np.zeros_like(linsys["A"]), linsys["A"].T]
            ])
            E1 = expm(H1 * self.sample_time)
            E2 = expm(H2 * self.sample_time)

            disc_sys["A"] = E1[:linsys["A"].shape[0], :linsys["A"].shape[1]]
            disc_sys["B"] = E1[:linsys["B"].shape[0], linsys["A"].shape[1]:]
            M2 = E2[:linsys["A"].shape[0], linsys["A"].shape[1]:]
            M3 = E2[linsys["A"].shape[0]:, linsys["A"].shape[1]:]
            disc_sys["Q"] = M3.T @ M2

        disc_sys["R"] = self.R / self.sample_time
        disc_sys["C"] = linsys["C"]
        return disc_sys
