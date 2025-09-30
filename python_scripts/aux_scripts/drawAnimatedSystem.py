import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import matplotlib.animation as animation
from matplotlib import rcParams

def drawAnimatedSystem(t, x, x_ref, l, tau, tau_d, plots):
    # Define primary TUM colors
    tum_blue = np.array([0, 1, 189]) / 255
    # Define secondary TUM colors
    tum_dark_gray = np.array([51, 51, 51]) / 255
    tum_gray = np.array([128, 128, 128]) / 255
    tum_light_gray = np.array([190, 190, 190]) / 255
    # Define accent TUM colors
    tum_green = np.array([162, 173, 0]) / 255
    tum_orange = np.array([227, 114, 34]) / 255
    tum_light_blue = np.array([152, 198, 234]) / 255
    
    human_color = np.array([250, 128, 114]) / 255
    human_joint_color = np.array([200, 30, 10]) / 255
    human_body_color = np.array([200, 200, 200]) / 255
    active_color = np.array([0, 205, 0]) / 255
    purple = np.array([128, 0, 128]) / 255
    
    # Load system parameters
    l1 = l[0]
    l2 = l[1]
    l_total = l1 + l2
    radius_joints = 0.12
    radius_man = radius_joints / 2
    l1h = l1 - 2 * radius_joints
    l2h = l2
    lhand = 0.35
    radiushand = radius_man * 1.3
    necksize = radius_joints * 3
    head_radius = radius_joints * 3
    
    y_body_pos = -l1 - l2 + radius_joints
    x_body_pos = (-l1 - l2) / 4
    y_neck_pos = radius_joints
    x_neck_pos = -necksize * 0.75 / 2
    x_head_pos = -head_radius
    y_head_pos = necksize * 1.2
    
    # Compute positions
    x1_pos_strap1 = (l1/4) * np.cos(x[:, 0])
    x2_pos_strap1 = x1_pos_strap1 + l1/10 * np.cos(x[:, 0])
    y1_pos_strap1 = (l1/4) * np.sin(x[:, 0])
    y2_pos_strap1 = y1_pos_strap1 + l1/10 * np.sin(x[:, 0])
    
    x1_pos_strap2 = (2*l1/3) * np.cos(x[:, 0])
    x2_pos_strap2 = x1_pos_strap2 + l1/10 * np.cos(x[:, 0])
    y1_pos_strap2 = (2*l1/3) * np.sin(x[:, 0])
    y2_pos_strap2 = y1_pos_strap2 + l1/10 * np.sin(x[:, 0])
    
    x1_pos_strap3 = l1 * np.cos(x[:, 0]) + l2/4 * np.cos(x[:, 0] + x[:, 4])
    x2_pos_strap3 = x1_pos_strap3 + l2/10 * np.cos(x[:, 0] + x[:, 4])
    y1_pos_strap3 = l1 * np.sin(x[:, 0]) + l2/4 * np.sin(x[:, 0] + x[:, 4])
    y2_pos_strap3 = y1_pos_strap3 + l2/10 * np.sin(x[:, 0] + x[:, 4])
    
    x1_pos_strap4 = l1 * np.cos(x[:, 0]) + (l2 - radius_man*2 - l2/10) * np.cos(x[:, 0] + x[:, 4])
    x2_pos_strap4 = x1_pos_strap4 + l2/10 * np.cos(x[:, 0] + x[:, 4])
    y1_pos_strap4 = l1 * np.sin(x[:, 0]) + (l2 - radius_man*2 - l2/10) * np.sin(x[:, 0] + x[:, 4])
    y2_pos_strap4 = y1_pos_strap4 + l2/10 * np.sin(x[:, 0] + x[:, 4])
    
    # Compute joint positions
    x_pos_link0 = radius_joints * np.cos(x[:, 0])
    y_pos_link0 = radius_joints * np.sin(x[:, 0])
    
    hx_pos_link0 = -2 * radius_joints * np.sin(x[:, 0])
    hy_pos_link0 = 2 * radius_joints * np.cos(x[:, 0])
    
    x_pos_link1 = l1 * np.cos(x[:, 0])
    y_pos_link1 = l1 * np.sin(x[:, 0])
    
    hx_pos_link1 = l1h * np.cos(x[:, 0]) - 2 * radius_joints * np.sin(x[:, 0])
    hy_pos_link1 = l1h * np.sin(x[:, 0]) + 2 * radius_joints * np.cos(x[:, 0])
    
    x_pos_link2 = l1 * np.cos(x[:, 0]) + (l2 - 0.5 * radius_joints) * np.cos(x[:, 0] + x[:, 4])
    y_pos_link2 = l1 * np.sin(x[:, 0]) + (l2 - 0.5 * radius_joints) * np.sin(x[:, 0] + x[:, 4])
    
    hx_pos_link2 = hx_pos_link1 + l2h * np.cos(x[:, 0] + x[:, 4])
    hy_pos_link2 = hy_pos_link1 + l2h * np.sin(x[:, 0] + x[:, 4])
    
    hx_pos_hand = l1 * np.cos(x[:, 0]) + l2h * np.cos(x[:, 0] + x[:, 4])
    hy_pos_hand = l1 * np.sin(x[:, 0]) + l2h * np.sin(x[:, 0] + x[:, 4])
    
    hx_pos_finger = hx_pos_hand + lhand * 0.6 * np.cos(x[:, 0] + x[:, 4])
    hy_pos_finger = hy_pos_hand + lhand * 0.6 * np.sin(x[:, 0] + x[:, 4])
    
    hx_pos_thumb = hx_pos_hand + lhand * 0.65 * np.cos(x[:, 0] + x[:, 4] + np.pi/6)
    hy_pos_thumb = hy_pos_hand + lhand * 0.65 * np.sin(x[:, 0] + x[:, 4] + np.pi/6)
    
    hx_pos_tip = hx_pos_finger + lhand * 0.5 * np.cos(x[:, 0] + x[:, 4] + np.pi/6)
    hy_pos_tip = hy_pos_finger + lhand * 0.5 * np.sin(x[:, 0] + x[:, 4] + np.pi/6)

    manipulator_positions_x = l1 * np.cos(x[:, 0]) + l2 * np.cos(x[:, 0] + x[:, 4])
    manipulator_positions_y = l1 * np.sin(x[:, 0]) + l2 * np.sin(x[:, 0] + x[:, 4])
    
    # Create figure
    fig_simulation = plt.figure('Simulation', figsize=(25.6, 14.4))
    fig_simulation.patch.set_facecolor('white')
    
    # Initialize video
    from matplotlib.animation import FFMpegWriter
    video_handle = FFMpegWriter(fps=15)
    
    labels = []
    increment = 10
    
    with video_handle.saving(fig_simulation, 'animation.mp4', 100):
        for i in range(0, len(t), increment):
            if i + increment >= len(t):
                break
                
            plt.clf()
            
            # Main robot plot
            ax1 = plt.subplot(2, 5, (1, 2, 3, 6, 7, 8))
            
            # Determine colors based on torque
            body_color = active_color if tau_d[i] != 0 else human_body_color
            man_color = active_color if tau[i] != 0 else tum_light_blue
            
            # Draw human torso
            rect_neck = Rectangle((x_neck_pos, y_neck_pos), necksize*0.75, necksize, 
                                linewidth=2, edgecolor=body_color, facecolor='white')
            ax1.add_patch(rect_neck)
            
            head = Circle((x_head_pos + head_radius, y_head_pos + head_radius), head_radius,
                         linewidth=2, edgecolor=body_color, facecolor='white')
            ax1.add_patch(head)
            
            rect_body = Rectangle((x_body_pos, y_body_pos), (l1+l2)/2, (l1+l2)*1.05,
                                linewidth=2, edgecolor=body_color, facecolor='white', 
                                curvature=(0.5, 1))
            ax1.add_patch(rect_body)
            
            # Plot links and trajectory
            ax1.plot([0, x_pos_link1[i]], [0, y_pos_link1[i]], color=human_color, linewidth=30)
            ax1.plot([l1*np.cos(x[i, 0]), hx_pos_hand[i]], [l1*np.sin(x[i, 0]), hy_pos_hand[i]],
                    color=human_color, linewidth=25)
            ax1.plot([hx_pos_hand[i], hx_pos_finger[i]], [hy_pos_hand[i], hy_pos_finger[i]],
                    color=human_color, linewidth=14, marker='o', markersize=2)
            ax1.plot([hx_pos_hand[i], hx_pos_thumb[i]], [hy_pos_hand[i], hy_pos_thumb[i]],
                    color=human_color, linewidth=11, marker='o', markersize=2)
            ax1.plot([hx_pos_finger[i], hx_pos_tip[i]], [hy_pos_finger[i], hy_pos_tip[i]],
                    color=human_color, linewidth=11, marker='o', markersize=2)
            
            # Plot exoskeleton links
            ax1.plot([x_pos_link0[i], x_pos_link1[i]], [y_pos_link0[i], y_pos_link1[i]],
                    color=tum_light_gray, linewidth=6)
            ax1.plot([l1*np.cos(x[i, 0]) + radius_joints*np.cos(x[i, 0] + x[i, 4]), x_pos_link2[i]],
                    [l1*np.sin(x[i, 0]) + radius_joints*np.sin(x[i, 0] + x[i, 4]), y_pos_link2[i]],
                    color=tum_light_gray, linewidth=6)
            
            # Plot straps
            ax1.plot([x1_pos_strap1[i], x2_pos_strap1[i]], [y1_pos_strap1[i], y2_pos_strap1[i]],
                    color=tum_gray, linewidth=30)
            ax1.plot([x1_pos_strap2[i], x2_pos_strap2[i]], [y1_pos_strap2[i], y2_pos_strap2[i]],
                    color=tum_gray, linewidth=30)
            ax1.plot([x1_pos_strap3[i], x2_pos_strap3[i]], [y1_pos_strap3[i], y2_pos_strap3[i]],
                    color=tum_gray, linewidth=25)
            ax1.plot([x1_pos_strap4[i], x2_pos_strap4[i]], [y1_pos_strap4[i], y2_pos_strap4[i]],
                    color=tum_gray, linewidth=25)
            
            # Plot joints
            base_joint = Circle((0, 0), radius_joints, facecolor=man_color)
            ax1.add_patch(base_joint)
            
            elbow_joint = Circle((l1*np.cos(x[i, 0]), l1*np.sin(x[i, 0])), radius_joints, facecolor=man_color)
            ax1.add_patch(elbow_joint)
            
            hand_joint = Circle((hx_pos_hand[i], hy_pos_hand[i]), radiushand, facecolor=human_color)
            ax1.add_patch(hand_joint)
            
            # Plot trajectory
            ax1.plot(manipulator_positions_x[:i], manipulator_positions_y[:i], color=tum_blue, linewidth=0.8)
            
            # Reference trajectory
            ref_x = l1 * np.cos(x_ref.q1) + l2 * np.cos(x_ref.q1 + x_ref.q2)
            ref_y = l1 * np.sin(x_ref.q1) + l2 * np.sin(x_ref.q1 + x_ref.q2)
            ax1.plot(ref_x, ref_y, color=tum_orange, linestyle='--', linewidth=0.3)
            
            # Motor angle indicators
            ax1.plot([0, radius_joints*np.cos(x[i, 2])], [0, radius_joints*np.sin(x[i, 2])], color='k')
            ax1.plot([l1*np.cos(x[i, 0]), l1*np.cos(x[i, 0]) + radius_joints*np.cos(x[i, 6])],
                    [l1*np.sin(x[i, 0]), l1*np.sin(x[i, 0]) + radius_joints*np.sin(x[i, 6])], color='k')
            
            ax1.set_xlim([-4/3*l_total, 4/3*l_total])
            ax1.set_ylim([-4/3*l_total, 4/3*l_total])
            ax1.set_xlabel('[m]')
            ax1.set_ylabel('[m]')
            ax1.grid(True)
            
            if i == 0:
                labels = ['Simulated trajectory', 'Reference trajectory', 'Motor angles']
                ax1.legend(labels, loc='upper left')
            
            # Torque plots
            xt = t[:i:increment]
            
            # Link1 torque
            ax2 = plt.subplot(2, 5, (4, 5))
            ax2.set_title('Link1 external torque estimation')
            ax2.plot(xt, tau[:i:increment, 0], color=human_joint_color, linewidth=2)
            
            if len(xt) > 0:
                x2 = np.concatenate([xt, np.flip(xt)])
                conf_region1 = np.concatenate([plots.AKF_lbs[:i:increment, 8], np.flip(plots.AKF_ubs[:i:increment, 8])])
                ax2.fill(x2, conf_region1, color=[0, 1, 1], alpha=0.3)
            
            ax2.plot(xt, plots.tau_d_KF_hat_plot[:i:increment, 0], 'b', linewidth=3)
            ax2.plot(xt, tau_d[:i:increment, 0], '--', color=tum_orange, linewidth=3)
            ax2.legend(['Motor torque $\\tau_{m,1}$', '$2\\sigma$ confidence region', 
                       'Estimate $\\hat{\\tau}_{ext,1}$', 'Ground truth $\\tau_{ext,1}$'])
            ax2.grid(True)
            ax2.set_xlim([t[0], t[-1]])
            ax2.set_ylabel('Torque [Nm]')
            ax2.set_xlabel('Time [s]')
            
            # Link2 torque
            ax3 = plt.subplot(2, 5, (9, 10))
            ax3.set_title('Link2 external torque estimation')
            ax3.plot(xt, tau[:i:increment, 1], color=human_joint_color, linewidth=2)
            
            if len(xt) > 0:
                conf_region2 = np.concatenate([plots.AKF_ubs[:i:increment, 9], np.flip(plots.AKF_lbs[:i:increment, 9])])
                ax3.fill(x2, conf_region2, color=[0, 1, 1], alpha=0.3)
            
            ax3.plot(xt, plots.tau_d_KF_hat_plot[:i:increment, 1], 'b', linewidth=3)
            ax3.plot(xt, tau_d[:i:increment, 1], '--', color=tum_orange, linewidth=3)
            ax3.legend(['Motor torque $\\tau_{m,2}$', '$2\\sigma$ confidence region', 
                       'Estimate $\\hat{\\tau}_{ext,2}$', 'Ground truth $\\tau_{ext,2}$'])
            ax3.grid(True)
            ax3.set_xlim([t[0], t[-1]])
            ax3.set_ylabel('Torque [Nm]')
            ax3.set_xlabel('Time [s]')
            
            # Text annotations
            ax1.text(0.8, 0.95, f"t={t[i]:.2f}s", transform=ax1.transAxes, fontsize=16)
            ax1.text(0.8, 0.85, f"q₁={x[i, 0]/np.pi*180:.1f}°", transform=ax1.transAxes, fontsize=16)
            ax1.text(0.8, 0.80, f"q₂={x[i, 4]/np.pi*180:.1f}°", transform=ax1.transAxes, fontsize=16)
            ax1.text(0.35, 0.95, f"LoG-GP update time: {plots.gptime_plot[i]:.1e}s", transform=ax1.transAxes, fontsize=16)
            
            plt.tight_layout()
            video_handle.grab_frame()
    
    return fig_simulation, video_handle