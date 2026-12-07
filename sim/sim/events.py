"""
Disturbance event scheduler.
"""

import numpy as np


class EventScheduler:
    """Process timed disturbance events during simulation."""

    def __init__(self, events):
        self.events = events
        self.triggered = set()
        self.active_push = None
        self.arm_start = {}

    def process(self, t, data, chassis_id, controller):
        """Check and apply events at current time."""

        for i, event in enumerate(self.events):
            t_event = event["time"]

            if event["type"] == "push":
                duration = event["duration"]
                if t_event <= t < t_event + duration:
                    data.xfrc_applied[chassis_id, 0] = event["force"]
                    data.xfrc_applied[chassis_id, 4] = (event["force"]
                                                       * event["lever"])
                    if i not in self.triggered:
                        print(f"  t={t:.2f}s  >>> PUSH "
                              f"({event['force']:.0f}N × "
                              f"{duration*1000:.0f}ms)")
                        self.triggered.add(i)
                elif t >= t_event + duration and i in self.triggered:
                    data.xfrc_applied[chassis_id, :] = 0

            elif event["type"] == "arm":
                # Optional "ramp" (s): move the arm target along a
                # minimum-jerk path instead of stepping it.
                ramp = float(event.get("ramp", 0.0))
                if t >= t_event and i not in self.triggered:
                    self.arm_start[i] = controller.arm_target
                    print(f"  t={t:.2f}s  >>> ARM → "
                          f"{event['target_deg']:.0f}°"
                          + (f" over {ramp:.1f} s" if ramp > 0 else ""))
                    self.triggered.add(i)
                if i in self.triggered:
                    target = np.radians(event["target_deg"])
                    if ramp > 0.0:
                        tau = min(1.0, (t - t_event) / ramp)
                        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
                        start = self.arm_start[i]
                        controller.arm_target = start + (target - start) * s
                    else:
                        controller.arm_target = target