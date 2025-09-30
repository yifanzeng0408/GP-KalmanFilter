def copySystemStatesToTable(system_states_table, i, current_t, current_x, current_v, current_u_dot, current_u, current_tau, tau_enforced):
    """
    Copy system states to DataFrame table
    
    Parameters:
    -----------
    system_states_table : pandas.DataFrame
        DataFrame to store system states
    i : int
        Current time index
    current_t : float
        Current time
    current_x : array-like
        Current state vector [q1, q1_dot, theta1, theta1_dot, q2, q2_dot, theta2, theta2_dot]
    current_v : array-like
        Current voltage vector [v1, v2]
    current_u_dot : array-like
        Current control derivative vector [u_dot1, u_dot2]
    current_u : array-like
        Current control vector [u1, u2]
    current_tau : array-like
        Current torque vector [tau1, tau2]
    tau_enforced : array-like
        Enforced torque vector [tau1_enforced, tau2_enforced]
        
    Returns:
    --------
    system_states_table : pandas.DataFrame
        Updated DataFrame with system states
    """
    
    system_states_table.loc[i, 't'] = current_t
    
    # Joint 1 states
    system_states_table.loc[i, 'q1'] = current_x[0]
    system_states_table.loc[i, 'q1_dot'] = current_x[1]
    system_states_table.loc[i, 'theta1'] = current_x[2]
    system_states_table.loc[i, 'theta1_dot'] = current_x[3]
    
    # Joint 2 states (assuming current_x has 8 elements)
    if len(current_x) >= 8:
        system_states_table.loc[i, 'q2'] = current_x[4]
        system_states_table.loc[i, 'q2_dot'] = current_x[5]
        system_states_table.loc[i, 'theta2'] = current_x[6]
        system_states_table.loc[i, 'theta2_dot'] = current_x[7]
    
    # Control and torque variables
    system_states_table.loc[i, 'v1'] = current_v[0]
    system_states_table.loc[i, 'v2'] = current_v[1] if len(current_v) > 1 else 0
    
    system_states_table.loc[i, 'u_dot1'] = current_u_dot[0]
    system_states_table.loc[i, 'u_dot2'] = current_u_dot[1] if len(current_u_dot) > 1 else 0
    
    system_states_table.loc[i, 'u1'] = current_u[0]
    system_states_table.loc[i, 'u2'] = current_u[1] if len(current_u) > 1 else 0
    
    system_states_table.loc[i, 'tau1'] = current_tau[0]
    system_states_table.loc[i, 'tau2'] = current_tau[1] if len(current_tau) > 1 else 0
    
    system_states_table.loc[i, 'tau1_enforced'] = tau_enforced[0]
    system_states_table.loc[i, 'tau2_enforced'] = tau_enforced[1] if len(tau_enforced) > 1 else 0
    
    return system_states_table