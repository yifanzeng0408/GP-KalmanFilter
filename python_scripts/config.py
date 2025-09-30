import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add auxiliary scripts path
sys.path.append('aux_scripts')

class RobotSystem:
    """
    Robot System Class
    """
    def __init__(self):
        self.dofs = 0
        self.l = np.array([])  # Link lengths
        self.m = np.array([])  # Link masses
        self.r = np.array([])  # Radii
        self.k = np.array([])  # Stiffness coefficients
        self.d = np.array([])  # Damping coefficients
        self.j = np.array([])  # Moments of inertia
        self.Nm = np.array([]) # Motor parameters
        
        self.lh = np.array([]) # Human-related lengths
        self.mh = np.array([]) # Human-related masses
        self.rh = np.array([]) # Human-related radii
        
        self.distorder = 0     # Disturbance order
        self.S = None          # Disturbance system matrix
        self.H = None          # Disturbance observation matrix
    
    def initialize(self):
        """
        Initialize system parameters
        """
        print("Initializing robot system...")
        print(f"Degrees of freedom: {self.dofs}")
        print(f"Link lengths: {self.l}")
        print(f"Link masses: {self.m}")
        print(f"Disturbance order: {self.distorder}")
        
        # Validate parameter dimensions
        if len(self.l) != self.dofs:
            raise ValueError(f"Length array dimension mismatch: expected {self.dofs}, got {len(self.l)}")
        if len(self.m) != self.dofs:
            raise ValueError(f"Mass array dimension mismatch: expected {self.dofs}, got {len(self.m)}")
        
        # Initialize disturbance system matrices
        if self.distorder > 0:
            self._initialize_disturbance_system()
        
        print("Robot system initialized successfully")
    
    def _initialize_disturbance_system(self):
        if self.distorder > 1:
            # 等效于 MATLAB 的 [zeros(n-1,1) eye(n-1)]
            S_upper = np.hstack([np.zeros((self.distorder-1, 1)), 
                                np.eye(self.distorder-1)])
            
            # 等效于 MATLAB 的 [0 zeros(1,n-1)]
            # 需要将标量 0 扩展为 1x1 矩阵
            zero_scalar = np.array([[0]])  # 显式创建 1x1 矩阵
            S_lower = np.hstack([zero_scalar, np.zeros((1, self.distorder-1))])
            
            self.S = np.vstack([S_upper, S_lower])
        else:
            # 处理 distorder = 1 的情况
            self.S = np.array([[0]])
        
        self.H = np.hstack([1, np.zeros(self.distorder-1)]).reshape(1, -1)
    
    def get_system_info(self):
        """
        Get system information
        """
        info = {
            'dofs': self.dofs,
            'link_lengths': self.l,
            'link_masses': self.m,
            'disturbance_order': self.distorder,
            'S_matrix_shape': self.S.shape if self.S is not None else None,
            'H_matrix_shape': self.H.shape if self.H is not None else None
        }
        return info

def config():
    """
    System configuration function - equivalent to config.m in MATLAB
    """
    # Clear workspace (simulated in Python)
    print("Clearing workspace...")
    
    # Create robot system instance
    exo_system = RobotSystem()
    
    # Set system parameters
    exo_system.dofs = 2
    exo_system.l = np.array([0.3, 0.3])        # Link lengths
    exo_system.m = np.array([0.45, 0.45])      # Link masses
    exo_system.r = np.array([0.03, 0.03])      # Radii
    exo_system.k = np.array([10, 10])          # Stiffness coefficients
    exo_system.d = np.array([0.12, 0.12])      # Damping coefficients
    exo_system.j = np.array([0.001, 0.001])    # Moments of inertia
    exo_system.Nm = np.array([1, 1])           # Motor parameters
    
    # Set human-related parameters
    exo_system.lh = np.array([0.3, 0.4])       # Human-related lengths
    exo_system.mh = np.array([2.4, 2.0])       # Human-related masses
    exo_system.rh = np.array([0.06, 0.04])     # Human-related radii
    
    # Set disturbance order
    exo_system.distorder = 4
    
    # Initialize system
    exo_system.initialize()
    
    # Return system object (set in global scope)
    globals()['exo_system'] = exo_system
    
    # Print system information
    system_info = exo_system.get_system_info()
    print("\nSystem Configuration Summary:")
    print("=" * 40)
    for key, value in system_info.items():
        print(f"{key:20}: {value}")
    
    return exo_system

def test_system():
    """
    Test system configuration
    """
    print("\nTesting system configuration...")
    
    # Call configuration function
    system = config()
    
    # Validate system parameters
    assert system.dofs == 2, "DOFs should be 2"
    assert len(system.l) == 2, "Length array should have 2 elements"
    assert system.S.shape == (4, 4), "S matrix should be 4x4"
    assert system.H.shape == (4,), "H matrix should have 4 elements"
    
    print("All tests passed!")
    
    # Display system matrices
    print("\nDisturbance system matrix S:")
    print(system.S)
    print("\nObservation matrix H:")
    print(system.H)