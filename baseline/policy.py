"""Rule-based visual inverse-kinematics baseline for the SO-101 Lift / Stack / Sort tasks.

Inputs used: obs["images"] (front camera, wrist cameras) and obs["state"] (reported joint positions).
NEVER uses info["priv"] or any simulator object state.  Calibration knowledge = nominal camera intrinsics /
extrinsics, nominal robot base placement, the URDF (everything a real engineer would have measured).

Pipeline per pick:
  front camera -> colour segmentation -> cube (x, y, yaw) on the table (nominal extrinsics)
  -> IK to a 'look' pose above the cube -> wrist-camera re-localisation (eye-in-hand; cancels most of the
     front-camera extrinsic error and the joint-calibration error) -> second closer look -> IK pre-grasp
  -> straight-line descent along the approach axis -> close -> lift -> grasp check (gripper opening from
     proprioception) -> [transfer + place] -> verification with the front camera -> retry.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

if __package__:
    from .kinematics import IKSolver, SO101Kinematics
    from .perception import (CUBE_SIZE, Camera, color_mask, detect_cubes, estimate_cube_from_contour,
                             find_blobs, wrap_quarter)
else:  # Legacy eval_baseline.py imports policy as a top-level module.
    from kinematics import IKSolver, SO101Kinematics
    from perception import (CUBE_SIZE, Camera, color_mask, detect_cubes, estimate_cube_from_contour,
                            find_blobs, wrap_quarter)

HZ = 20.0
ARMS = ("left", "right")
SL = {"left": slice(0, 6), "right": slice(6, 12)}
DOWN = np.array([0.0, 0.0, -1.0])

# OpenCV camera axes expressed in the URDF camera_link frame (Sapien camera: x fwd, y left, z up)
R_SAPIEN_CV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclasses.dataclass
class Calibration:
    """Nominal calibration (what the controller believes; a real engineer would have these numbers)."""
    front_K: np.ndarray
    front_dist: np.ndarray
    front_T: np.ndarray  # T_world_cam (OpenCV axes)
    base_T: dict  # arm -> 4x4 base_link pose in world
    wrist_K: np.ndarray
    wrist_T_link_cam: np.ndarray  # camera_link -> OpenCV camera
    boxes: dict  # name -> (xmin, xmax, ymin, ymax)
    front_wh: tuple = (640, 480)
    wrist_wh: tuple = (640, 480)


@dataclasses.dataclass
class Params:
    # all heights refer to the height of the cube centre (grasp point) above the table
    look_d0: tuple = (0.15, 0.13, 0.11)  # first wrist look: camera-cube distance candidates (look-at IK)
    look_d1: tuple = (0.10, 0.09, 0.08)  # second (closer) wrist look
    look_recenter: int = 2  # max re-centering looks when the cube is cut off by the image border
    pre_h: float = 0.05  # pre-grasp distance along the approach axis
    lift_h: float = 0.12  # cube centre height after lifting
    carry_h: float = 0.10  # cube-bottom clearance above the table while transferring
    grasp_depth: float = 0.096  # depth of the cube centre along the gripper axis (gripper_link -z)
    open_center_x: float = 0.019  # cube centre x in gripper_link when approaching (centre of the open gap)
    use_wrist: bool = True
    wrist_max_dev: float = 0.06  # wrist detection must be within this of the expected position
    max_tilt_deg: float = 45.0
    joint_speed: float = 1.5  # rad/s (peak of min-jerk) for transfer moves
    descend_speed: float = 0.10  # m/s for straight-line moves
    gripper_open: float = 0.90
    gripper_closed: float = -0.15
    close_steps: int = 10
    settle_max: int = 25
    grasp_ok_thresh: float = 0.08  # gripper q after closing above this -> something is held
    place_clear: float = 0.004  # gap between the held cube bottom and its support when releasing
    release_open: float = 0.45
    max_attempts: int = 3
    lift_speed: float = 0.18  # m/s straight-line lift after grasping
    sort_concurrent_sep: float = 0.08  # sort: both arms at once if red is this far on the right arm's side
    wrist_place_refine: bool = True  # stack: localise the green (support) cube with the wrist camera first


def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


class VisualIKPolicy:
    """Course `dummy_eval.py`-style policy: reset(); get_action(obs) -> float32[h, 12]."""

    def __init__(self, task: str, calib: Calibration, params: Params | None = None, horizon: int = 1):
        assert task in ("lift", "stack", "sort")
        self.task = task
        self.cal = calib
        self.p = params or Params()
        self.h = horizon
        self.kin = SO101Kinematics()
        self.ik = {a: IKSolver(self.kin, calib.base_T[a]) for a in ARMS}
        self.front = Camera(calib.front_K, calib.front_dist, calib.front_T, *calib.front_wh)
        self.reset()

    # ------------------------------------------------------------------ interface
    def reset(self, **kwargs):
        self.gen = None
        self.cmd = None
        self.obs = None
        self.home = None
        self.t = 0
        self.events = []
        self.flags = {}
        self.diag = {"front": {}, "wrist": [], "grasp_q": [], "attempts": {}, "place": []}

    def get_action(self, obs):
        self.obs = obs
        if self.cmd is None:
            self.home = {a: self._q(a).copy() for a in ARMS}
            self.cmd = np.concatenate([self.home[a] for a in ARMS]).astype(np.float64)
        out = []
        for _ in range(self.h):
            if self.gen is None:
                self.gen = self._script()
                a = next(self.gen)
            else:
                try:
                    a = self.gen.send(obs)
                except StopIteration:
                    self.gen = self._idle()
                    a = next(self.gen)
            out.append(np.asarray(a, np.float32))
            self.t += 1
        return np.stack(out)

    # ------------------------------------------------------------------ basic motion primitives
    def _q(self, arm):
        return np.asarray(self.obs["state"][f"{arm}_arm"], np.float64)

    def _note(self, msg):
        self.events.append((self.t, msg))

    def _idle(self):
        while True:
            yield self.cmd.copy()

    def _hold(self, n):
        for _ in range(int(n)):
            yield self.cmd.copy()

    def _n_steps(self, dq, speed, lo, hi):
        return int(np.clip(math.ceil(dq / speed * HZ * 1.875), lo, hi))  # 1.875 = min-jerk peak/mean

    def _move_joints(self, arm, q_goal, speed=None, min_steps=6, max_steps=80):
        """Min-jerk joint-space interpolation of the commanded target (5 arm joints + gripper)."""
        q0 = self.cmd[SL[arm]].copy()
        q_goal = np.asarray(q_goal, float)
        n = self._n_steps(np.abs(q_goal[:5] - q0[:5]).max(), speed or self.p.joint_speed, min_steps, max_steps)
        for i in range(1, n + 1):
            self.cmd[SL[arm]] = q0 + minjerk(i / n) * (q_goal - q0)
            yield self.cmd.copy()

    def _set_gripper(self, arm, value, steps):
        i0 = SL[arm].start + 5
        g0 = self.cmd[i0]
        for i in range(1, steps + 1):
            self.cmd[i0] = g0 + minjerk(i / steps) * (value - g0)
            yield self.cmd.copy()

    def _settle(self, arm, max_steps=None, vel_tol=0.003, min_steps=2):
        """Wait until the reported arm joints stop moving (or timeout)."""
        max_steps = max_steps or self.p.settle_max
        prev = self._q(arm).copy()
        for i in range(max_steps):
            yield self.cmd.copy()
            q = self._q(arm)
            if i + 1 >= min_steps and np.abs(q[:5] - prev[:5]).max() < vel_tol:
                return
            prev = q.copy()

    def _parallel(self, gens: dict):
        """Run several arm sub-scripts in lock-step (each updates its own slice of self.cmd per step)."""
        active = {k: g for k, g in gens.items()}
        started = set()
        results = {}
        while active:
            for k in list(active):
                g = active[k]
                try:
                    if k in started:
                        g.send(None)
                    else:
                        next(g)
                        started.add(k)
                except StopIteration as e:
                    results[k] = e.value
                    del active[k]
            if active:
                yield self.cmd.copy()
        return results

    def _wait_flag(self, name, max_steps=10 ** 6):
        for _ in range(max_steps):
            if self.flags.get(name):
                return
            yield self.cmd.copy()

    # ------------------------------------------------------------------ IK helpers
    def _local(self, closed=False, x=None):
        p = self.p
        if closed:
            return np.array([-0.009 + CUBE_SIZE / 2, 0.0, -p.grasp_depth])
        return np.array([p.open_center_x if x is None else x, 0.0, -p.grasp_depth])

    def _seeds(self, arm, p, q_hint=None):
        base = self.cal.base_T[arm][:3, 3]
        pan = math.atan2(p[1] - base[1], p[0] - base[0])
        seeds = [] if q_hint is None else [np.asarray(q_hint, float)[:5]]
        for s in ([0.0, 0.5, 1.2, 0.0], [0.6, -0.4, 1.4, 0.0], [0.0, 0.5, 1.2, 1.5], [0.0, 0.5, 1.2, -1.5]):
            seeds.append(np.r_[pan, s])
        return seeds

    def _ik_grasp(self, arm, p, xy, yaw, local, other_xy=None, q_hint=None, avoid_c=None):
        """Grasp frame for placing gripper-local point `local` at p: exact position, approach as close to
        vertical as reachable (soft orientation weight => least-tilted feasible solution), jaw closing axis
        along one of the cube face normals.  Returns dict(q, a, c, tilt) or None."""
        ik = self.ik[arm]
        cands = []
        for k in range(4):
            ang = yaw + k * math.pi / 2
            n = np.array([math.cos(ang), math.sin(ang), 0.0])
            seeds = self._seeds(arm, p, q_hint)
            if q_hint is None or k > 0:
                seeds = seeds[:3] if q_hint is None else seeds[:4]
            q, pe, oe = ik.solve(p, DOWN, n, seeds, w_ori=1.0, w_yaw=0.5, local=local)
            if pe > 0.0015 or oe > self.p.max_tilt_deg:
                continue
            _, Tg = ik.point(q)
            a, c = -Tg[:3, 2], Tg[:3, 0]
            ch = _unit(np.r_[c[:2], 0.0])
            yaw_err = math.degrees(math.acos(min(1.0, abs(float(np.dot(ch, n))))))
            cost = oe / 30.0 + yaw_err / 20.0 + 0.15 * abs(q[4])
            if q_hint is not None:
                cost += 0.1 * abs(q[4] - q_hint[4])
            if other_xy is not None:
                d = np.asarray(other_xy) - np.asarray(xy)
                if np.linalg.norm(d) < 0.09:
                    cost += 1.0 * abs(np.dot(ch[:2], _unit(d)))  # jaws should not swing toward the other cube
            if avoid_c is not None:  # retry after a missed grasp: prefer the jaw axis rotated by 90 deg
                cost += 1.5 * abs(np.dot(ch[:2], _unit(np.asarray(avoid_c)[:2])))
            cands.append((cost, q, a, c, math.radians(oe), yaw_err))
        if not cands:
            return None
        cands.sort(key=lambda s: s[0])
        _, q, a, c, tilt, yaw_err = cands[0]
        return dict(q=q, a=a, c=c, tilt=tilt, yaw_err=yaw_err)

    def _ik_keep(self, arm, p, a, c, local, q_hint):
        q, pe, oe = self.ik[arm].solve(p, a, c, [np.asarray(q_hint)[:5]] + self._seeds(arm, p)[1:3], local=local)
        return q, pe, oe

    def _move_cart(self, arm, p_goal, a, c, local, speed=None, min_steps=4):
        """Straight-line move of a gripper-local point to p_goal keeping the orientation (a, c)."""
        speed = speed or self.p.descend_speed
        q_start = self.cmd[SL[arm]][:5].copy()
        p0, _ = self.ik[arm].point(q_start, local)
        n = max(min_steps, int(math.ceil(np.linalg.norm(p_goal - p0) / speed * HZ * 1.875)))
        q_prev = q_start
        i0 = SL[arm].start
        for i in range(1, n + 1):
            p = p0 + minjerk(i / n) * (p_goal - p0)
            q, pe, oe = self.ik[arm].solve(p, a, c, [q_prev], local=local, max_iter=20)
            q_prev = q
            self.cmd[i0:i0 + 5] = q
            yield self.cmd.copy()

    # ------------------------------------------------------------------ perception helpers
    def _wrist_camera(self, arm):
        q = self._q(arm)
        fk = self.kin.fk_all(q[:5], self.cal.base_T[arm])
        return Camera(self.cal.wrist_K, None, fk["camera_link"] @ self.cal.wrist_T_link_cam, *self.cal.wrist_wh)

    def _workspace(self, margin=0.06):
        b = np.array(list(self.cal.boxes.values()))
        return ((b[:, 0].min() - margin, b[:, 1].max() + margin), (b[:, 2].min() - margin, b[:, 3].max() + margin))

    def _front_detect(self, colors):
        img = self.obs["images"]["front"]
        cam = self.front
        if img.shape[1] != cam.W or img.shape[0] != cam.H:
            cam = cam.scaled(img.shape[1], img.shape[0])
        return detect_cubes(img, cam, colors, xy_bounds=self._workspace())

    def _front_detect_robust(self, colors, n_frames=3):
        """Detect on a few consecutive frames (arms static) and take the median."""
        ests = {c: [] for c in colors}
        for i in range(n_frames):
            det = self._front_detect(colors)
            for c in colors:
                if det[c] is not None:
                    ests[c].append(det[c])
            if i < n_frames - 1:
                yield self.cmd.copy()
        out = {}
        for c in colors:
            if not ests[c]:
                out[c] = None
                continue
            xy = np.median(np.array([e.xy for e in ests[c]]), axis=0)
            best = min(ests[c], key=lambda e: np.linalg.norm(e.xy - xy))
            out[c] = best
        return out

    def _wrist_detect(self, arm, color, expect_xy=None, max_dev=None, allow_partial=False):
        """Cube estimate from the wrist camera. With allow_partial, blobs cut by the image border are returned
        too (est.reason = 'partial'); their position is biased but good enough to re-center the camera."""
        img = self.obs["images"].get(f"{arm}_wrist")
        if img is None:
            return None
        cam = self._wrist_camera(arm)
        if img.shape[1] != cam.W or img.shape[0] != cam.H:
            cam = cam.scaled(img.shape[1], img.shape[0])
        max_dev = max_dev or self.p.wrist_max_dev
        mask = color_mask(img, color)
        best = None
        H, W = img.shape[:2]
        for b in find_blobs(mask, min_area_px=0.0004 * H * W):
            x0, y0 = b.contour.min(0)
            x1, y1 = b.contour.max(0)
            touches = int(x0 <= 1) + int(y0 <= 1) + int(x1 >= W - 2) + int(y1 >= H - 2)
            if touches and not allow_partial:
                continue
            est = estimate_cube_from_contour(cam, b.contour, CUBE_SIZE)
            if not est.ok:
                continue
            if expect_xy is not None and np.linalg.norm(est.xy - expect_xy) > max_dev:
                continue
            if not touches and not (0.4 * CUBE_SIZE ** 2 < est.area_m2 < 3.0 * CUBE_SIZE ** 2):
                continue
            est.reason = "partial" if touches else "full"
            score = b.area_px * (0.3 if touches else 1.0)
            if best is None or score > best[1]:
                best = (est, score)
        return None if best is None else best[0]

    def _look_local(self, d):
        """gripper_link coordinates of the point at distance d on the wrist camera's optical axis."""
        T = self.kin.T_gripper_cam @ self.cal.wrist_T_link_cam
        return T[:3, :3] @ np.array([0.0, 0.0, d]) + T[:3, 3]

    def _ik_look(self, arm, target, d, c_dir, q_hint):
        """Look-at IK: wrist camera optical axis through `target` at distance d, gripper as vertical as
        possible, jaw closing axis close to c_dir (keeps the wrist roll of the planned grasp)."""
        loc = self._look_local(d)
        q_hint = np.asarray(q_hint, float)[:5]
        q, pe, oe = self.ik[arm].solve(target, DOWN, c_dir, [q_hint], w_ori=0.5, w_yaw=0.5, local=loc)
        if pe < 0.002 and oe < 50 and abs(q[4] - q_hint[4]) < 0.8:
            return q
        q, pe, oe = self.ik[arm].solve(target, DOWN, c_dir, self._seeds(arm, target)[1:], w_ori=0.5, w_yaw=0.5,
                                       local=loc)
        if pe > 0.002 or oe > 50:
            return None
        return q

    # ------------------------------------------------------------------ skills
    def _go_home(self, arm, speed=None):
        q = self.home[arm].copy()
        q[5] = self.cmd[SL[arm]][5]
        yield from self._move_joints(arm, q, speed=speed)

    def _retreat_up(self, arm, dz=0.06):
        """Move the gripper straight up by dz keeping the current orientation."""
        q = self.cmd[SL[arm]][:5].copy()
        _, Tg = self.ik[arm].point(q)
        loc = self._local(closed=True)
        p, _ = self.ik[arm].point(q, loc)
        a = -Tg[:3, 2]
        c = Tg[:3, 0]
        yield from self._move_cart(arm, p + np.array([0, 0, dz]), a, c, loc, speed=0.15)

    def _back_off(self, arm, p_grasp, a, c, loc, h, q_hint):
        """Pose with the gripper-local point `loc` at p_grasp - h*a (same orientation). Reduces h if needed."""
        for hh in (h, 0.8 * h, 0.6 * h, 0.45 * h):
            q, pe, oe = self._ik_keep(arm, p_grasp - a * hh, a, c, loc, q_hint)
            if pe < 0.002 and oe < 1.5:
                return q, hh
        return None, None

    def _refine(self, arm, color, xy, yaw, sol, other_xy=None, dists=None, avoid_c=None):
        """Eye-in-hand re-localisation of a cube on the table: look-at poses (far, then close) keeping the wrist
        roll of the planned grasp `sol`; re-centres on partially visible blobs. Returns (xy, yaw, sol)."""
        p = self.p
        zc = CUBE_SIZE / 2
        loc_open = self._local()
        for it, dlist in enumerate(dists or (p.look_d0, p.look_d1)):
            for k in range(1 + p.look_recenter):
                q_look = None
                for d in dlist:  # farthest feasible camera distance
                    q_look = self._ik_look(arm, np.r_[xy, zc], d, sol["c"], sol["q"])
                    if q_look is not None:
                        break
                if q_look is None:
                    self._note(f"{arm}: no IK look{it}")
                    break
                self._note(f"{arm}: look{it}.{k} {color} d={d:.2f}")
                g = self.cmd[SL[arm]][5] if color == "green" and self.task == "stack" else p.gripper_open
                yield from self._move_joints(arm, np.r_[q_look, g], speed=(None if it + k == 0 else 1.0))
                yield from self._settle(arm)
                w = self._wrist_detect(arm, color, expect_xy=xy, allow_partial=True)
                self.diag["wrist"].append(dict(arm=arm, color=color, it=it, k=k, prior=xy.tolist(),
                                               est=None if w is None else w.xy.tolist(),
                                               kind=None if w is None else w.reason))
                if w is None:
                    self._note(f"{arm}: wrist miss look{it}.{k}")
                    break
                xy = w.xy.copy()
                if w.reason == "partial":
                    continue  # re-center on the partial blob and look again
                yaw = yaw + wrap_quarter(w.yaw - yaw)
                sol2 = self._ik_grasp(arm, np.r_[xy, zc], xy, yaw, loc_open, other_xy, sol["q"], avoid_c)
                if sol2 is not None:
                    sol = sol2
                break
        return xy, yaw, sol

    def _pick(self, arm, color, est, other_xy=None, avoid_c=None):
        """Grasp the cube estimated at `est` and lift it. Returns dict(ok, xy, yaw, a, c, tilt)."""
        p = self.p
        xy, yaw = np.array(est.xy, float), float(est.yaw)
        zc = CUBE_SIZE / 2
        loc_open = self._local()
        g_open = p.gripper_open
        res = dict(ok=False, xy=xy, yaw=yaw)
        sol = self._ik_grasp(arm, np.r_[xy, zc], xy, yaw, loc_open, other_xy, None, avoid_c)
        if sol is None:
            self._note(f"{arm}: no IK grasp")
            return res
        # 1) wrist-camera looks (look-at IK, same wrist roll as the planned grasp), far then close
        if p.use_wrist:
            xy, yaw, sol = yield from self._refine(arm, color, xy, yaw, sol, other_xy, avoid_c=avoid_c)
        # 2) pre-grasp on the approach axis, straight-line descent
        p_grasp = np.r_[xy, zc]
        a, c = sol["a"], sol["c"]
        q_pre, _ = self._back_off(arm, p_grasp, a, c, loc_open, p.pre_h, sol["q"])
        if q_pre is None:
            q_pre = sol["q"]
        self._note(f"{arm}: pregrasp")
        yield from self._move_joints(arm, np.r_[q_pre, g_open], speed=1.0)
        yield from self._settle(arm, max_steps=12)
        self._note(f"{arm}: descend")
        yield from self._move_cart(arm, p_grasp, a, c, loc_open)
        yield from self._settle(arm, max_steps=10)
        # 3) close and lift
        self._note(f"{arm}: close")
        yield from self._set_gripper(arm, p.gripper_closed, p.close_steps)
        yield from self._settle(arm, max_steps=10)
        yield from self._hold(4)
        loc_c = self._local(closed=True)
        p_now, _ = self.ik[arm].point(self.cmd[SL[arm]][:5], loc_c)
        p_up = p_now.copy()
        p_up[2] = p.lift_h
        self._note(f"{arm}: lift")
        yield from self._move_cart(arm, p_up, a, c, loc_c, speed=p.lift_speed)
        yield from self._settle(arm, max_steps=8)
        g = float(self._q(arm)[5])
        self.diag["grasp_q"].append(g)
        res.update(ok=g > p.grasp_ok_thresh, xy=xy, yaw=yaw, a=a, c=c, tilt=sol["tilt"], q_gripper=g)
        self._note(f"{arm}: picked {color} gripper={g:.3f} ok={res['ok']}")
        return res

    def _place(self, arm, target_xyz, a_hint=None, yaw=None, carry_h=None):
        """Carry the held cube so its centre is at target_xyz (support below), release and retreat up."""
        p = self.p
        loc_c = self._local(closed=True)
        q_now = self.cmd[SL[arm]][:5].copy()
        _, Tg = self.ik[arm].point(q_now)
        c_now = Tg[:3, 0]
        xy = np.asarray(target_xyz[:2], float)
        # keep the cube's yaw (closing direction) if possible, else let the IK choose a feasible frame
        yaw_c = math.atan2(c_now[1], c_now[0]) if yaw is None else yaw
        above = np.r_[xy, max(target_xyz[2] + 0.05, carry_h or p.lift_h)]
        sol = self._ik_grasp(arm, above, xy, yaw_c, loc_c, None, q_now)
        if sol is None:
            self._note(f"{arm}: no IK place-above")
            return False
        yield from self._move_joints(arm, np.r_[sol["q"], self.cmd[SL[arm]][5]], speed=1.2)
        yield from self._settle(arm, max_steps=15)
        res = yield from self._place_descend(arm, target_xyz, sol["a"], sol["c"])
        return res

    def _place_descend(self, arm, target_xyz, a, c):
        p = self.p
        loc_c = self._local(closed=True)
        yield from self._move_cart(arm, np.asarray(target_xyz, float), a, c, loc_c, speed=0.08)
        yield from self._settle(arm, max_steps=10)
        yield from self._set_gripper(arm, p.release_open, 6)
        yield from self._hold(4)
        # retreat straight up along the approach axis
        loc_o = self._local()
        q = self.cmd[SL[arm]][:5]
        p_now, _ = self.ik[arm].point(q, loc_o)
        yield from self._move_cart(arm, p_now - a * 0.06, a, c, loc_o, speed=0.12)
        return True

    def _release_and_clear(self, arm):
        """After a failed grasp: open, go up, return home so the front camera sees the table."""
        yield from self._set_gripper(arm, self.p.gripper_open * 0.6, 5)
        yield from self._retreat_up(arm, 0.04)
        yield from self._go_home(arm)
        yield from self._settle(arm, max_steps=15)

    # ------------------------------------------------------------------ task scripts
    def _script(self):
        yield self.cmd.copy()  # first step: hold the home pose, image is captured with arms out of view
        if self.task == "lift":
            yield from self._task_lift()
        elif self.task == "stack":
            yield from self._task_stack()
        else:
            yield from self._task_sort()

    def _detect_initial(self, colors, tries=5):
        for _ in range(tries):
            det = yield from self._front_detect_robust(colors, n_frames=2)
            if all(det[c] is not None for c in colors):
                break
            yield from self._hold(2)
        for c in colors:
            self.diag["front"][c] = None if det[c] is None else dict(xy=det[c].xy.tolist(), yaw=det[c].yaw)
        return det

    def _task_lift(self):
        arm = "right"
        det = yield from self._detect_initial(("red",))
        est = det["red"]
        avoid_c = None
        for attempt in range(self.p.max_attempts):
            self.diag["attempts"][arm] = attempt + 1
            if est is None:
                self._note("lift: red not found")
                return
            res = yield from self._pick(arm, "red", est, avoid_c=avoid_c)
            if res["ok"]:
                yield from self._hold(10 ** 6)
                return
            avoid_c = res.get("c")
            yield from self._release_and_clear(arm)
            det = yield from self._front_detect_robust(("red",))
            est = det["red"]

    def _localize_green(self, arm, g_xy, g_yaw, other_xy):
        """Wrist-camera localisation of the (support) green cube before picking red (unoccluded view)."""
        loc_open = self._local()
        zc = CUBE_SIZE / 2
        if not self.p.wrist_place_refine:
            return g_xy, g_yaw
        sol = self._ik_grasp(arm, np.r_[g_xy, zc], g_xy, g_yaw, loc_open, other_xy, None)
        if sol is None:
            return g_xy, g_yaw
        xy, yaw, _ = yield from self._refine(arm, "green", g_xy, g_yaw, sol, other_xy)
        return xy, yaw

    def _task_stack(self):
        arm = "right"
        det = yield from self._detect_initial(("red", "green"))
        r0, g0 = det["red"], det["green"]
        if r0 is None or g0 is None:
            self._note("stack: cube not found")
            return
        r_est = r0
        g_xy, g_yaw = yield from self._localize_green(arm, g0.xy.copy(), g0.yaw, r0.xy)
        avoid_c = None
        for attempt in range(self.p.max_attempts):
            self.diag["attempts"][arm] = attempt + 1
            res = yield from self._pick(arm, "red", r_est, other_xy=g_xy, avoid_c=avoid_c)
            avoid_c = None if res["ok"] else res.get("c")
            if not res["ok"]:
                yield from self._release_and_clear(arm)
                det = yield from self._front_detect_robust(("red", "green"))
                if det["red"] is None:
                    return
                r_est = det["red"]
                continue
            z_place = CUBE_SIZE + CUBE_SIZE / 2 + self.p.place_clear
            yield from self._place_stack(arm, g_xy, z_place, g_yaw)
            # verify: go home and look with the front camera
            yield from self._go_home(arm)
            yield from self._settle(arm, max_steps=15)
            det = yield from self._front_detect_robust(("red", "green"))
            vr = det["red"]
            self.diag["place"].append(dict(attempt=attempt, target=g_xy.tolist(),
                                           red_after=None if vr is None else vr.xy.tolist()))
            if vr is None or self._red_on_green(vr):
                yield from self._hold(10 ** 6)
                return
            self._note("stack: red not on green -> retry")
            r_est = vr
            if det["green"] is not None:  # green may have been pushed: re-localise it
                g_xy, g_yaw = yield from self._localize_green(arm, det["green"].xy.copy(), det["green"].yaw, vr.xy)

    def _red_on_green(self, red_est):
        """Red cube top at z = 2s if stacked: re-estimate with the top plane at 2s and compare to green."""
        img = self.obs["images"]["front"]
        cam = self.front if img.shape[1] == self.front.W else self.front.scaled(img.shape[1], img.shape[0])
        mask = color_mask(img, "red")
        blobs = find_blobs(mask)
        gdet = detect_cubes(img, cam, ("green",), xy_bounds=self._workspace())["green"]
        if not blobs:
            return True
        est_hi = estimate_cube_from_contour(cam, blobs[0].contour, CUBE_SIZE, table_z=CUBE_SIZE)
        self._note(f"verify: red@2s {est_hi.xy} green {None if gdet is None else gdet.xy}")
        if gdet is None:
            return True  # green fully hidden under red
        return np.linalg.norm(est_hi.xy - gdet.xy) < 0.02

    def _place_stack(self, arm, tgt_xy, z_place, g_yaw):
        loc_c = self._local(closed=True)
        q_now = self.cmd[SL[arm]][:5].copy()
        # carry above the green cube; jaw closing axis along one of green's face normals (cubes end up aligned)
        sol = self._ik_grasp(arm, np.r_[tgt_xy, z_place], tgt_xy, g_yaw, loc_c, None, q_now)
        if sol is None:
            self._note("stack: no IK above green")
            return False
        q_above, _ = self._back_off(arm, np.r_[tgt_xy, z_place], sol["a"], sol["c"], loc_c, 0.06, sol["q"])
        self._note("stack: carry")
        yield from self._move_joints(arm, np.r_[q_above if q_above is not None else sol["q"],
                                                self.cmd[SL[arm]][5]], speed=1.2)
        yield from self._settle(arm, max_steps=15)
        self._note("stack: lower")
        ok = yield from self._place_descend(arm, np.r_[tgt_xy, z_place], sol["a"], sol["c"])
        return ok

    def _sort_arm(self, arm, color, est, other_xy, box, start_flag=None, done_flag=None, lifted_flag=None):
        if start_flag:
            yield from self._wait_flag(start_flag)
        tgt = self.cal.boxes[box]
        box_c = np.array([(tgt[0] + tgt[1]) / 2, (tgt[2] + tgt[3]) / 2])
        avoid_c = None
        for attempt in range(self.p.max_attempts):
            self.diag["attempts"][arm] = attempt + 1
            for _ in range(3):  # cube not seen (e.g. occluded by the other arm): wait and look again
                if est is not None:
                    break
                yield from self._hold(10)
                det = yield from self._front_detect_robust((color,))
                est = det[color]
            if est is None:
                break
            res = yield from self._pick(arm, color, est, other_xy=other_xy, avoid_c=avoid_c)
            avoid_c = res.get("c")
            if res["ok"]:
                if lifted_flag:
                    self.flags[lifted_flag] = True  # other arm may start once this cube is in the air
                z_place = CUBE_SIZE / 2 + self.p.place_clear + 0.004
                yield from self._place(arm, np.r_[box_c, z_place], carry_h=self.p.lift_h)
                yield from self._go_home(arm)
                yield from self._settle(arm, max_steps=10)
                break
            yield from self._release_and_clear(arm)
            det = yield from self._front_detect_robust((color,))
            est = det[color]
        if lifted_flag:
            self.flags[lifted_flag] = True  # give up -> let the other arm work
        if done_flag:
            self.flags[done_flag] = True

    def _task_sort(self):
        det = yield from self._detect_initial(("red", "green"))
        r, g = det["red"], det["green"]
        if r is None and g is None:
            return
        # The arms work concurrently when red lies clearly on the right arm's side of green (the arms cannot
        # cross); otherwise the right arm moves red first and the left arm starts once red has been lifted.
        concurrent = (r is not None and g is not None and
                      (r.xy[1] - g.xy[1]) * np.sign(self.cal.base_T["right"][1, 3] - self.cal.base_T["left"][1, 3])
                      > self.p.sort_concurrent_sep)
        self._note(f"sort: concurrent={concurrent}")
        gens = {
            "right": self._sort_arm("right", "red", r, None if g is None else g.xy, "right",
                                    lifted_flag="red_lifted", done_flag="right_done"),
            "left": self._sort_arm("left", "green", g, None if r is None else r.xy, "left",
                                   start_flag=None if concurrent else "red_lifted", done_flag="left_done"),
        }
        yield from self._parallel(gens)
        yield from self._hold(10 ** 6)
