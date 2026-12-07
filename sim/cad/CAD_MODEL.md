# CAD input record

This folder records the SolidWorks inputs used by the simulator.

## SolidWorks reports

```text
solidworks/Frame_mass.txt
solidworks/Wheel_mass.txt
solidworks/Forearm_mass.txt
```

The reports use pounds, inches, and pound-inch-squared. The packaged parser
converts them to kilograms, meters, and kilogram-meter-squared. It uses the
inertia block labelled:

```text
Taken at the center of mass and aligned with the output coordinate system
```

It does not use the final block taken at the output-coordinate-system origin.

## Geometry record

`cad_geometry.json` records the manually accepted joint centers, joint-axis
signs, arm limits, zero-pose orientation, mesh scale, and calibrated contact
geometry.

The accepted dimensions are:

```text
left wheel center   [0, +5.5, 0] in
right wheel center  [0, -5.5, 0] in
arm hinge           [-0.144, 0, 21.18] in
```

## Forearm zero pose

The forearm STL was exported in `CS_ARM` while the assembly was in the
SolidWorks Home Position with the forearm straight down. Therefore:

```text
body quaternion at q=0  [1, 0, 0, 0]
joint axis                [0, -1, 0]
joint range               0 to 120 deg
q=0                       straight down
```

No URDF-derived transform is used.

## Updating the model

After replacing a SolidWorks report, update the converted values in
`config/rigid_bodies.json`, then run:

```powershell
python -m scripts.audit_cad_model
pytest
```

The audit fails if the report and configured mass, COM, or inertia tensor no
longer agree.

## Forearm visual mesh split

The SolidWorks forearm STL contains 216,722 triangles. MuJoCo accepts at most
200,000 triangles in one STL mesh, so the file is split without decimation into:

```text
model/meshes/forearm_part1.stl   108,361 triangles
model/meshes/forearm_part2.stl   108,361 triangles
```

Both parts use the same `CS_ARM` coordinates and are rendered on the same arm
body. The mass properties still come only from `Forearm_mass.txt`.
