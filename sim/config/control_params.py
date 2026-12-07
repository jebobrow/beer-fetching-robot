"""LQI, arm, and yaw tuning parameters."""

# LQI cost weights: [x, x_dot, pitch, pitch_rate, integral(x)]
Q_DIAG = [200.0, 0.5, 80.0, 5.0, 15.0]
R_COST = 0.5

# Arm controller
ARM_KP = 40.0
ARM_KD = 10.0

# Yaw hold
KP_YAW = 5.0
KD_YAW = 2.0

# Balance gains: False (used for every result in the paper) = one gain vector
# designed with the arm down. True = LQI gains tabulated against arm angle
# (5 deg steps, 2 lb payload) and interpolated at the measured arm angle; an
# option for heavy payloads held up, see model/gain_schedule.py.
SCHEDULE_GAINS_ON_ARM_ANGLE = False
