import numpy as np

def get_measurements(system_states, current_x, i, sample_time):
    qdd1meas = (current_x[1] - system_states.q1_dot[i-1]) / sample_time
    qdd2meas = (current_x[5] - system_states.q2_dot[i-1]) / sample_time
    
    class Meas:
        pass
    
    meas = Meas()
    meas.q = np.array([current_x[0], current_x[4]])
    meas.qd = np.array([current_x[1], current_x[5]])
    meas.qdd = np.array([qdd1meas, qdd2meas])
    meas.theta_m = np.array([current_x[2], current_x[6]])
    meas.thetad_m = np.array([current_x[3], current_x[7]])
    
    thetadd1meas = (current_x[3] - system_states.theta1_dot[i-1]) / sample_time
    thetadd2meas = (current_x[7] - system_states.theta2_dot[i-1]) / sample_time
    meas.thetadd_m = np.array([thetadd1meas, thetadd2meas])
    
    return meas