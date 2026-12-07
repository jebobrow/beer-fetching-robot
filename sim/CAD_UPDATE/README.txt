SOLIDWORKS UPDATE DROP FOLDER
=============================

For an ordinary CAD change, overwrite these six files:

  Frame_mass.txt
  Wheel_mass.txt
  Forearm_mass.txt
  Frame.STL
  Wheel.STL
  Forearm.STL

Mass-property coordinate systems:

  Frame_mass.txt     -> CS_Frame
  Wheel_mass.txt     -> CS_Wheel
  Forearm_mass.txt   -> CS_ARM

STL export settings:

  Binary STL
  Units: millimeters
  Output coordinate system: the same coordinate system listed above
  Save all assembly components in one file
  Do not translate output data to positive space

Then, from the sim folder (with the Python environment that has MuJoCo), run:

  python -m scripts.update_cad

The script converts all mass properties to SI, updates the robot JSON, copies
or splits the STL files as needed for MuJoCo, updates fallback dimensions,
checks the complete model, and makes a backup first.

Only edit cad\CAD_SETTINGS.json when a joint center, joint axis, arm range,
or effective tire-contact size changes.
