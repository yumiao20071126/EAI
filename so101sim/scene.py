"""Build the MuJoCo MJCF model of the dual SO-101 tabletop scene directly from the reference URDF.

The URDF kinematics/inertials are converted body-by-body (two copies with prefixes `left/` and `right/`).
Robot meshes optionally collide with the opposite arm. Cube/table contacts use primitive pads on the two jaws plus
a few boxes approximating the gripper housing (much more stable grasps than mesh convex hulls).
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import layout as L

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
URDF_PATH = os.environ.get("SO101_URDF", os.path.join(
    os.path.dirname(PKG_DIR), "track1_reference_scripts", "assets", "SO101", "so101.urdf"))
MESH_DIR = os.path.join(PKG_DIR, "assets", "meshes")

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# ---- actuator / physics parameters (tuned in tests/test_physics.py) ----
ARM_KP = 40.0          # N m / rad
ARM_KV = 1.5           # N m s / rad
ARM_FORCE = 3.0        # N m  (STS3215 stall torque ~2.9 N m @ 12 V)
ARMATURE = 0.01        # reflected rotor inertia (1:345 gearbox)
JOINT_DAMPING = 0.05
GRIP_KP = 4.0
GRIP_KV = 0.15
GRIP_FORCE = 0.45      # N m -> ~7 N squeeze at the pads
TIMESTEP = 0.002

# Gripper-frame geometry (derived from the jaw meshes, see README):
#   fixed jaw inner face at x ~ -0.009, moving jaw inner face at x ~ +0.008..0.012 (q=0), fingertips z ~ -0.104.
GRASP_SITE_POS = (0.0125, 0.0, -0.088)     # grasp aim point: cube center when positioned for a grasp (gripper_link frame)


def _fmt(v):
    return " ".join(f"{float(x):.9g}" for x in np.atleast_1d(v))


def _quat_from_rpy(rpy):
    q = Rot.from_euler("xyz", rpy).as_quat()  # x y z w
    return np.array([q[3], q[0], q[1], q[2]])


def _parse_origin(el):
    if el is None:
        return np.zeros(3), np.zeros(3)
    xyz = np.array([float(x) for x in el.get("xyz", "0 0 0").split()])
    rpy = np.array([float(x) for x in el.get("rpy", "0 0 0").split()])
    return xyz, rpy


def _load_urdf():
    root = ET.parse(URDF_PATH).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = root.findall("joint")
    children = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)
    return links, joints, children


def _mesh_name(fname):
    return os.path.splitext(os.path.basename(fname))[0]


def _arm_xml(prefix: str, base_pos, base_quat=(1, 0, 0, 0), *, arm_contacts=False) -> str:
    links, joints, children = _load_urdf()
    out = []
    # Only the opposite arm can contact a link's convex mesh. Table and cube
    # contacts still use the original pads/hulls; no new self collisions.
    own, other = (8, 16) if prefix == "left/" else (16, 8)
    pair_mask = f'contype="{own}" conaffinity="{other}" ' if arm_contacts else ""

    def link_geoms(lname, indent):
        l = links[lname]
        s = []
        for vis in l.findall("visual"):
            xyz, rpy = _parse_origin(vis.find("origin"))
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            mat = vis.find("material").get("name") if vis.find("material") is not None else "printed"
            mat = "servo" if mat == "sts3215" else "printed"
            s.append(f'{indent}<geom class="visual" {pair_mask}type="mesh" mesh="{_mesh_name(mesh.get("filename"))}" '
                     f'material="{mat}" pos="{_fmt(xyz)}" quat="{_fmt(_quat_from_rpy(rpy))}"/>')
        inert = l.find("inertial")
        if inert is not None:
            xyz, rpy = _parse_origin(inert.find("origin"))
            m = float(inert.find("mass").get("value"))
            I = inert.find("inertia")
            ixx, iyy, izz, ixy, ixz, iyz = [float(I.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
            if m > 1e-4:
                s.append(f'{indent}<inertial pos="{_fmt(xyz)}" mass="{m:.6g}" '
                         f'fullinertia="{ixx:.6g} {iyy:.6g} {izz:.6g} {ixy:.6g} {ixz:.6g} {iyz:.6g}"/>')
        return s

    def extra_geoms(lname, indent):
        p = prefix
        s = []
        if lname == "gripper_link":
            # fixed jaw pad (inner face at x = -0.009)
            s.append(f'{indent}<geom name="{p}fixed_pad" class="pad" type="box" size="0.0035 0.0085 0.022" '
                     f'pos="-0.0125 0 -0.082"/>')
            # palm / housing between the jaws (keeps cubes from passing through the gripper body)
            s.append(f'{indent}<geom name="{p}palm" class="hull" type="box" size="0.022 0.016 0.012" pos="0 0 -0.045"/>')
            s.append(f'{indent}<geom name="{p}housing" class="hull" type="box" size="0.022 0.022 0.022" pos="0.002 0 -0.012"/>')
            # tcp & grasp sites
            s.append(f'{indent}<site name="{p}tcp" pos="-0.0079 -0.000218 -0.0981" size="0.003" rgba="1 0 1 0.0"/>')
            s.append(f'{indent}<site name="{p}grasp" pos="{_fmt(GRASP_SITE_POS)}" size="0.004" rgba="0 1 1 0.0"/>')
            # wrist camera: URDF camera_link pose, Sapien camera axes (x fwd, y left, z up) -> MuJoCo (-z fwd, y up)
            cxyz = np.array([0.0, -0.0383, -0.0680])
            R_link = Rot.from_euler("xyz", [-3.14159, 1.1344639, 1.5707968]).as_matrix()
            R_sap2mj = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)
            R_cam = R_link @ R_sap2mj
            q = Rot.from_matrix(R_cam).as_quat()
            s.append(f'{indent}<camera name="{p}wrist_cam" pos="{_fmt(cxyz)}" quat="{_fmt([q[3], q[0], q[1], q[2]])}" '
                     f'fovy="{L.WRIST_FOVY_DEG}"/>')
        if lname == "moving_jaw_so101_v1_link":
            s.append(f'{indent}<geom name="{p}moving_pad" class="pad" type="box" size="0.0035 0.019 0.0085" '
                     f'pos="-0.0075 -0.064 0.0188"/>')
            s.append(f'{indent}<geom name="{p}jaw_hull" class="hull" type="box" size="0.006 0.012 0.012" '
                     f'pos="0.001 -0.030 0.0188"/>')
        if lname == "wrist_link":
            s.append(f'{indent}<geom name="{p}wrist_hull" class="hull" type="box" size="0.02 0.03 0.02" pos="0 -0.03 0.02"/>')
        return s

    def body(lname, joint_el, indent):
        s = []
        if joint_el is None:
            s.append(f'{indent}<body name="{prefix}{lname}" pos="{_fmt(base_pos)}" quat="{_fmt(base_quat)}">')
        else:
            xyz, rpy = _parse_origin(joint_el.find("origin"))
            grav = ' gravcomp="1"'
            s.append(f'{indent}<body name="{prefix}{lname}" pos="{_fmt(xyz)}" quat="{_fmt(_quat_from_rpy(rpy))}"{grav}>')
            jt = joint_el.get("type")
            if jt == "revolute":
                ax = joint_el.find("axis").get("xyz")
                lim = joint_el.find("limit")
                lo, hi = float(lim.get("lower")), float(lim.get("upper"))
                jname = joint_el.get("name")
                s.append(f'{indent}  <joint name="{prefix}{jname}" type="hinge" axis="{ax}" range="{lo:.6g} {hi:.6g}" '
                         f'armature="{ARMATURE}" damping="{JOINT_DAMPING}" frictionloss="0.01"/>')
        s += link_geoms(lname, indent + "  ")
        s += extra_geoms(lname, indent + "  ")
        for cj in children.get(lname, []):
            if cj.get("type") == "fixed":
                continue  # camera_link / gripper_frame_link are represented as camera / sites above
            s += body(cj.find("child").get("link"), cj, indent + "  ")
        s.append(f"{indent}</body>")
        return s

    out += body("base_link", None, "    ")
    return "\n".join(out)


def build_mjcf(offwidth: int = 1280, offheight: int = 1024, *, arm_contacts=False) -> str:
    # macOS archive copies can add AppleDouble sidecars (._*.stl).
    meshes = sorted(f for f in os.listdir(MESH_DIR) if not f.startswith(".") and f.endswith(".stl"))
    mesh_assets = "\n".join(f'    <mesh name="{os.path.splitext(f)[0]}" file="{f}"/>' for f in meshes)

    tapes = []
    for i, (cx, cy, hx, hy) in enumerate(L.tape_segments()):
        tapes.append(f'    <geom name="tape{i}" class="visual" type="box" size="{hx:.5f} {hy:.5f} {L.TAPE_H / 2:.5f}" '
                     f'pos="{cx:.5f} {cy:.5f} {L.TAPE_H / 2 + 1e-5:.6f}" material="tape"/>')
    tapes = "\n".join(tapes)

    # front camera: MuJoCo camera frame x = image right, y = image up, -z = optical axis
    Rcv = L.FRONT_R_WORLD_CV
    Rmj = np.stack([Rcv[:, 0], -Rcv[:, 1], -Rcv[:, 2]], axis=1)
    qf = Rot.from_matrix(Rmj).as_quat()
    front_quat = [qf[3], qf[0], qf[1], qf[2]]

    left = _arm_xml("left/", L.ROBOT_BASE["left"], arm_contacts=arm_contacts)
    right = _arm_xml("right/", L.ROBOT_BASE["right"], arm_contacts=arm_contacts)
    h = L.CUBE_HALF
    xml = f"""<mujoco model="so101_dual_tabletop">
  <compiler angle="radian" meshdir="{MESH_DIR}" autolimits="true"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="2"/>
  <size memory="20M"/>
  <visual>
    <global offwidth="{offwidth}" offheight="{offheight}"/>
    <quality shadowsize="2048" offsamples="0"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.22 0.22 0.22" specular="0.03 0.03 0.03"/>
    <map znear="0.01" zfar="20"/>
  </visual>
  <default>
    <geom solref="0.01 1" solimp="0.95 0.99 0.001 0.5 2"/>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="2" density="0"/>
    </default>
    <default class="pad">
      <geom contype="4" conaffinity="3" group="3" condim="4" friction="1.2 0.02 0.0005" rgba="1 0.5 0 0.4" density="0"/>
    </default>
    <default class="hull">
      <geom contype="4" conaffinity="3" group="3" condim="3" friction="0.6 0.005 0.0001" rgba="0 0.5 1 0.3" density="0"/>
    </default>
  </default>
  <asset>
{mesh_assets}
    <material name="printed" rgba="0.92 0.92 0.92 1" specular="0.3" shininess="0.3"/>
    <material name="servo" rgba="0.08 0.08 0.08 1" specular="0.3"/>
    <material name="table" rgba="{_fmt(L.TABLE_RGBA)}" specular="0.15" shininess="0.1"/>
    <material name="tape" rgba="{_fmt(L.TAPE_RGBA)}" specular="0.05"/>
    <material name="floor" rgba="0.35 0.35 0.37 1"/>
    <material name="red" rgba="{_fmt(L.RED_RGBA)}" specular="0.1"/>
    <material name="green" rgba="{_fmt(L.GREEN_RGBA)}" specular="0.1"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.3 -0.3 1.2" dir="0.15 0.05 -1" directional="true" diffuse="0.40 0.40 0.40" specular="0.08 0.08 0.08" castshadow="true"/>
    <light name="fill" pos="-0.4 -0.3 1.0" dir="0.5 0 -1" directional="true" diffuse="0.10 0.10 0.10" specular="0 0 0" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 0 -0.75" size="3 3 0.1" material="floor" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="0.3 -0.5 -0.02" size="0.5 0.75 0.02" material="table" contype="1" conaffinity="6" condim="3" friction="0.5 0.005 0.0001"/>
{tapes}
    <camera name="front" pos="{_fmt(L.FRONT_CAM_POS)}" quat="{_fmt(front_quat)}" fovy="90"/>
    <body name="red_cube" pos="0.25 -0.48 {h}">
      <freejoint name="red_cube"/>
      <geom name="red_cube" type="box" size="{h} {h} {h}" mass="{L.CUBE_MASS}" material="red" contype="2" conaffinity="7" condim="4" friction="0.8 0.01 0.0002"/>
    </body>
    <body name="green_cube" pos="0.25 -0.40 {h}">
      <freejoint name="green_cube"/>
      <geom name="green_cube" type="box" size="{h} {h} {h}" mass="{L.CUBE_MASS}" material="green" contype="2" conaffinity="7" condim="4" friction="0.8 0.01 0.0002"/>
    </body>
{left}
{right}
  </worldbody>
  <contact>
    <exclude body1="left/gripper_link" body2="left/moving_jaw_so101_v1_link"/>
    <exclude body1="right/gripper_link" body2="right/moving_jaw_so101_v1_link"/>
  </contact>
  <actuator>
"""
    for side in ("left", "right"):
        for j in ARM_JOINTS:
            if j == "gripper":
                xml += (f'    <position name="{side}/{j}" joint="{side}/{j}" kp="{GRIP_KP}" kv="{GRIP_KV}" '
                        f'forcerange="-{GRIP_FORCE} {GRIP_FORCE}" inheritrange="1"/>\n')
            else:
                xml += (f'    <position name="{side}/{j}" joint="{side}/{j}" kp="{ARM_KP}" kv="{ARM_KV}" '
                        f'forcerange="-{ARM_FORCE} {ARM_FORCE}" inheritrange="1"/>\n')
    xml += "  </actuator>\n</mujoco>\n"
    return xml


if __name__ == "__main__":
    import mujoco
    xml = build_mjcf()
    m = mujoco.MjModel.from_xml_string(xml)
    print("nq", m.nq, "nu", m.nu, "nbody", m.nbody, "ngeom", m.ngeom)
