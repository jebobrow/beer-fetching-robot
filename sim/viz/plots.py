import numpy as np
import matplotlib.pyplot as plt
import os

def plot_diagnostics(logger, K, robot, save_path="viz/balance_lqi.png",
                     controller_name="LQI Controller"):
    """
    Generate 5-panel diagnostic plot from logged data.
    """
    data = logger.as_arrays()
    if len(data['t']) < 20:
        print(" Not enough data to plot.")
        return

    t = data['t']
    pitch = data['pitch_deg']
    x_cm = data['x_est_cm']
    vel = data['v_est_cms']
    rate = data['pitch_rate_est']
    wt = data['wheel_torque']
    arm = data['arm_deg']
    integ = data['integral']

    fig, axes = plt.subplots(5, 1, figsize=(11, 7.5), sharex=True)
    
    fig.suptitle(
        f"{controller_name}   K=[{K[0]:.1f}, {K[1]:.1f}, "
        f"{K[2]:.1f}, {K[3]:.1f}, {K[4]:.1f}]",
        fontsize=11, fontweight='bold')

    for ax in axes:
        ax.grid(True, alpha=0.3)

    # --- Panel 1: Pitch ---
    ax = axes[0]
    ax.plot(t, pitch, 'b-', lw=1.5)
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_ylabel("Pitch (deg)")
    ax.set_title("Chassis pitch angle", fontsize=10, pad=4)

    # --- Panel 2: X position ---
    ax = axes[1]
    ax.plot(t, x_cm, 'b-', lw=2.0)
    ax.axhline(0, color='gray', ls=':', lw=1.0)
    ax.set_ylabel("Position (cm)")
    ax.set_title("Robot X position estimate", fontsize=10, pad=4)

    # --- Panel 3: Wheel torque + integrator ---
    ax = axes[2]
    ax2 = ax.twinx()
    l1, = ax.plot(t, wt, 'r-', lw=1.2, alpha=0.8, label='wheel torque (Nm)')
    ax.axhline(robot['max_wheel_torque'], color='darkred', ls=':', alpha=0.3)
    ax.axhline(-robot['max_wheel_torque'], color='darkred', ls=':', alpha=0.3)
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    l2, = ax2.plot(t, integ, 'purple', lw=1.5, alpha=0.7, label='integrator ∫x·dt')
    ax.set_ylabel("Torque (Nm)", color='red')
    ax2.set_ylabel("∫x·dt (m·s)", color='purple')
    ax.tick_params(axis='y', labelcolor='red')
    ax2.tick_params(axis='y', labelcolor='purple')
    ax.set_title("Wheel torque and integrator state", fontsize=10, pad=4)
    ax.legend(handles=[l1, l2], loc='upper right', fontsize=8)

    # --- Panel 4: Pitch rate ---
    ax = axes[3]
    ax.plot(t, rate, 'r-', lw=1.2)
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_ylabel("Pitch rate (deg/s)")
    ax.set_title("Pitch rate used by K[3]", fontsize=10, pad=4)

    # --- Panel 5: Arm angle ---
    ax = axes[4]
    ax.plot(t, arm, 'b-', lw=1.5)
    ax.set_ylabel("Angle (deg)")
    ax.set_xlabel("Time (s)", fontweight='bold')
    ax.set_title("Swing arm (0° = down, 90° = forward/horizontal)", fontsize=10, pad=4)

    axes[0].set_xlim(0, t[-1])

    plt.tight_layout() 

    # Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n Plot saved → {save_path}")
    plt.show()
