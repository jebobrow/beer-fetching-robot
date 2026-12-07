"""Simulation settings and disturbance schedule for the CAD model."""

import numpy as np

DT = 0.005          # MuJoCo physics step (s), the same as the control period
CONTROL_DT = 0.005  # controller period: 200 Hz, as on the Pico (s)
SIM_TIME = 16.0  # 8 s of holding after the arm reaches 90 deg
SLOW = 1
INITIAL_PITCH = np.radians(15.0)
ARM_INITIAL = np.radians(0.0)  # SolidWorks Home Position / CAD zero pose

EVENTS = [
    {"time": 3.0, "type": "push", "force": 40.0, "duration": 0.15, "lever": 0.60},
    {"time": 6.0, "type": "arm", "target_deg": 90.0, "ramp": 2.0},
]
