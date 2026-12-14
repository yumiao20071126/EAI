"""Convert the reference SO-101 STL meshes into binary, decimated copies for MuJoCo.

The original assets are never modified. The ASCII camera-mount STL (in mm) is converted to a
binary STL in meters. Visual meshes are decimated to keep rendering fast.
"""
import glob
import os

import numpy as np
import trimesh

SRC = "/home/qhhu/yushi/track1_details/track1_reference_scripts/assets/SO101/assets/"
DST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "meshes")
TARGET_FACES = 4000

os.makedirs(DST, exist_ok=True)
for f in sorted(glob.glob(SRC + "*.stl")):
    name = os.path.basename(f)
    m = trimesh.load(f, force="mesh")
    if "Wrist_Cam" in name:
        m.apply_scale(0.001)
    n0 = len(m.faces)
    if n0 > TARGET_FACES:
        try:
            m = m.simplify_quadric_decimation(face_count=TARGET_FACES)
        except Exception as e:  # pragma: no cover
            print("decimation failed", name, e)
    m.export(os.path.join(DST, name))
    print(f"{name}: {n0} -> {len(m.faces)} faces, bounds {np.round(m.bounds, 4).tolist()}")
