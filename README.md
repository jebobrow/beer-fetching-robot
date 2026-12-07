# Beer-Fetching Balancing Robot (AKA: Personal Assistance Robot)

A two-wheeled balancing robot with a one-joint arm, built to carry a small load such as a drink
around a house and hand it to a person. This repository has the MuJoCo simulation built from the
SolidWorks CAD, the balance controller, the iLQR motion planner, the analysis scripts, and a paper
that explains how it all works.

![Simulated robot driving 2 m and stopping, then lifting its arm while turning in place](media/beer_robot.gif)

**Video:** [Simulation clip on the faculty site](https://jebobrow.eng.uci.edu/videos/beer-fetching-robot.html) (18 s)  
**Paper:** [paper/beer_paper.pdf](paper/beer_paper.pdf), *A Beer-Fetching Balancing Robot (AKA: Personal
Assistance Robot): Balance Control and iLQR Motion Planning in MuJoCo* (draft, December 2026)

## What the paper covers

- A MuJoCo model built directly from the SolidWorks mass properties (10.2 kg robot, 9 in wheels,
  forearm swinging through 120°, nominal 2 lb payload), and the planar wheeled-pendulum model used
  for balance design.
- An LQI balance controller with separate yaw and arm loops, designed in discrete time for a 200 Hz
  loop with one sample of delay, and how it handles pushes and payloads it was not designed for.
- Planning larger motions with iterative LQR (iLQR) on the full simulator step. We first tried
  analytic gradients of the equations of motion (Sohl and Bobrow's recursive dynamics and
  sensitivity algorithm); the paper explains why we changed to finite differences of MuJoCo's own
  step.
- Two planned motions, a 2 m stop-to-stop move and an arm lift while turning, and how they hold up
  when the payload changes.
- The contact model and a sensitivity study of its settings, the hardware design, and limitations.

## Main results (simulation)

| What | Result |
|---|---|
| Balance, 2 lb payload, 200 Hz control | recovers from a 15° initial tilt and a 40 N, 0.15 s push (peak pitch 42°, 0.71 m of travel) |
| Payload changes on fixed 2 lb gains | every payload from 1 to 20 lb recovers from the push; with the arm raised to 90° over 2 s, the robot holds up to 5 lb (4 lb with the Kalman filter) and falls with heavier payloads |
| 2 m move in 2.5 s | iLQR cuts the cost from 170,256 to 5.36 in 11 iterations (about 3 s); stops 4.3 mm from the goal, where the balance controller alone overshoots by 0.61 m |
| Arm lift 0° to 90° while turning 180° in 2 s | largest heading error falls from 15.3° to 0.11° in 7 iterations (about 2 s) |
| Planned motions replayed with 1 to 10 lb payloads | the move never falls and ends between 1.9 cm short (1 lb) and 8.2 cm long (10 lb); after the lift, the robot falls with 7 lb or more |
| Finite-difference settings | forward vs. centered differences, step size and solver tolerance do not change the result |
| Simulator time step | 5 ms, the same as the control period; a 1 ms step gives nearly the same results, a smaller difference than the modeling errors expected on the real robot |

Everything here is simulation; the robot is being built.

## Collaborate

I would like to work with engineers who want to help design this machine, and the others on my
[faculty page](https://jebobrow.eng.uci.edu/#shop), as open-source robots. Collaborators would be full
co-authors on the papers and designs, and since the designs are open, anyone is free to build the
robots or sell kits. If you have a strong background in dynamics and control and this interests you,
email me at [jebobrow@uci.edu](mailto:jebobrow@uci.edu). You can be anywhere in the world.

## Repository layout

```
sim/        the simulator (run everything from this folder)
  scripts/balance.py         balance with a push and an arm step, in MuJoCo's viewer
  scripts/move_forward.py    plan and replay the 2 m move with iLQR
  scripts/lift_with_turn.py  plan and replay the arm lift while turning
  config/                    gains, iLQR weights, payload, CAD-derived robot data
  model/                     MJCF builder, planar model, meshes
  control/                   LQI controller and state estimators
  optimization/              iLQR, equilibria, reference and seed trajectories
  cad/                       SolidWorks mass reports and joint geometry
  viz/                       the saved 2 lb trajectories (replay without re-planning)
  tests/                     pytest suite
analysis/   scripts that re-create every number, table and figure in the paper
  run_all.py                 runs everything (a few minutes)
paper/      the paper (LaTeX source, PDF and figures)
media/      GIF for this page
```

## Running the simulations

You need Python 3.10 or newer with MuJoCo 3.x or later, NumPy, SciPy and Matplotlib.

```
pip install -r requirements.txt
cd sim
python -m scripts.balance
python -m scripts.move_forward --replay-only
python -m scripts.lift_with_turn --replay-only
```

Leave out `--replay-only` to plan the motion again (a few seconds), or add `--no-view` to plan
without opening the viewer. In the viewer, Page Up and Page Down change the payload from 1 to
10 lb without changing the gains or the plan; see [sim/README.md](sim/README.md) for the other keys
and options.

To check the simulator:

```
cd sim
python -m pytest -q
```

To re-create the paper's numbers and figures without opening any windows:

```
python analysis/run_all.py
```

This writes the runs to `runs/` and redraws `paper/fig/` and `media/`. On a machine without a
display, MuJoCo's offscreen renderer needs EGL (the script sets `MUJOCO_GL=egl`).

## Building the paper

```
cd paper
latexmk -pdf beer_paper.tex
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The paper, figures, media and
CAD-derived meshes are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

J. E. Bobrow and Claude (Anthropic), *A Beer-Fetching Balancing Robot (AKA: Personal Assistance
Robot): Balance Control and iLQR Motion Planning in MuJoCo*, draft, University of California, Irvine,
December 2026.
