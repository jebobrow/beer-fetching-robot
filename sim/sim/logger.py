"""
Data logging and export.
"""

import numpy as np
import os


class DataLogger:
    """Collects time-series data during simulation."""

    def __init__(self):
        self.data = {
            't': [], 'pitch_deg': [], 'x_est_cm': [],
            'v_est_cms': [], 'pitch_rate_est': [],
            'wheel_torque': [], 'arm_deg': [],
            'integral': [],
        }

    def record(self, t, pitch, x_hat, torque, arm_angle, integral):
        self.data['t'].append(t)
        self.data['pitch_deg'].append(np.degrees(pitch))
        self.data['x_est_cm'].append(x_hat[0] * 100)
        self.data['v_est_cms'].append(x_hat[1] * 100)
        self.data['pitch_rate_est'].append(np.degrees(x_hat[3]))
        self.data['wheel_torque'].append(torque)
        self.data['arm_deg'].append(np.degrees(arm_angle))
        self.data['integral'].append(integral)

    def as_arrays(self):
        return {k: np.array(v) for k, v in self.data.items()}

    def save_csv(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arrays = self.as_arrays()
        header = ','.join(arrays.keys())
        data = np.column_stack(list(arrays.values()))
        np.savetxt(path, data, delimiter=',', header=header, comments='')
        print(f"  Saved: {path}")

    def save_npz(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **self.as_arrays())
        print(f"  Saved: {path}")