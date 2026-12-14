"""Privileged, REACTIVE expert for lift / stack / sort.

The expert re-derives its phase from the current simulator state on every call (cube poses, whether a cube is
between / held by the jaws, gripper opening, end-effector pose). It therefore produces sensible corrective labels
on arbitrary states (DAgger) and automatically retries failed grasps. It is a teacher: it reads privileged state
(true cube poses, contacts, TRUE joint positions and the calibration offset under PerturbConfig.real()).
The only internal memory is an IK warm-start cache and `self.phase` (for logging) - neither affects decisions.

Motion: each call computes a Cartesian goal for the gripper `grasp` site, takes a bounded Cartesian step toward it
(<= V_MAX * dt), solves IK warm-started at the current true joints with the minimal feasible approach tilt
(top-down whenever the wrist limits allow), scales the joint step uniformly to <= DQ_MAX, and returns absolute
joint targets in the *measured* joint frame (true target + calibration offset) as required by env.step.
"""
from __future__ import annotations

import numpy as np

from . import layout as L
from .env import GRIPPER_CLOSED, GRIPPER_OPEN, HOME
from .ik import ArmIK, min_tilt, tilt_table, wrap_pi

DT = 0.05
V_MAX = 0.25            # m/s cartesian speed of the gripper site (1.25 cm / step)
V_MAX_SLOW = 0.10       # m/s for final descent / placing / retreat
DQ_MAX = 0.10           # rad per step joint-target change (uniformly scaled, arm joints)
DG_MAX = 0.25           # rad per step gripper change
PRE_H = 0.055           # pre-grasp height of the grasp site above the grasp point
CARRY_Z = 0.10          # carry height of the grasp site
GRASP_DZ = 0.003        # grasp site target above the cube center
GRASP_Z_MIN = 0.020     # pads reach ~1.85 cm below the grasp site: keep them clear of the table
SIDES = ("left", "right")


def _closing_yaw(R):
    c = R[:, 0]
    return np.arctan2(c[1], c[0])


class Expert:
    def __init__(self, task: str):
        assert task in ("lift", "stack", "sort"), task
        self.task = task
        self.iks = None
        self._model_id = None
        self.phase = {}
        self._feas = {}

    # ------------------------------------------------------------------ setup
    def reset(self, env=None):
        if env is not None:
            e = env.unwrapped
            if self._model_id != id(e.model):
                self.iks = {s: ArmIK(e.model, s) for s in SIDES}
                tilt_table(e.model)
                self._model_id = id(e.model)
        self.phase = {}

    # ------------------------------------------------------------------ geometry helpers
    @staticmethod
    def _cube_in_jaws(priv, side, c, tol_x=0.016, tol_y=0.013, tol_z=0.014):
        R = priv[f"{side}_ee_xmat"]
        rel = R.T @ (priv[f"{c}_pos"] - priv[f"{side}_ee_pos"])
        return abs(rel[0]) < tol_x and abs(rel[1]) < tol_y and abs(rel[2]) < tol_z

    def _choose_yaw(self, side, priv, c, q6, tilt_g=0.0):
        """Directed closing-axis yaw (fixed jaw -> moving jaw) among the 4 face-aligned options.

        Prefers options whose open moving jaw / fixed jaw stay clear of the other cube, within wrist-roll limits,
        then the smallest wrist rotation. Returns (yaw, |yaw error| of the current gripper w.r.t. it).
        """
        ik = self.iks[side]
        pc = priv[f"{c}_pos"]
        cur = _closing_yaw(priv[f"{side}_ee_xmat"])
        others = [priv[f"{o}_pos"] for o in priv["active_cubes"] if o != c]
        ik_err = self._yaw_ik_errors(side, pc, priv[f"{c}_yaw"], tilt_g)
        best, best_key = None, None
        for k in range(4):
            y = wrap_pi(priv[f"{c}_yaw"] + k * np.pi / 2)
            dy = wrap_pi(y - cur)
            roll = q6[4] + dy
            feasible = (ik.lo[4] + 0.05) < roll < (ik.hi[4] - 0.05) and ik_err[k] < 0.003
            u = np.array([np.cos(y), np.sin(y)])
            clear = 1.0
            for o in others:
                if abs(o[2] - pc[2]) > 0.05:
                    continue
                pm = pc[:2] + 0.045 * u      # moving jaw (open)
                pf = pc[:2] - 0.028 * u      # fixed jaw
                clear = min(clear, np.linalg.norm(o[:2] - pm) - 0.006, np.linalg.norm(o[:2] - pf) + 0.004)
            # tilted approach: keep the jaws level -> closing axis close to tangential (perpendicular to the arm plane)
            po = ik.pan_origin
            radial = np.arctan2(pc[1] - po[1], pc[0] - po[0])
            off_tan = abs(np.sin(y - radial))  # 0 when tangential
            key = (not feasible, clear < 0.038, -min(clear, 0.038), abs(dy) + 3.0 * tilt_g * off_tan)
            if best_key is None or key < best_key:
                best, best_key = y, key
        return best, abs(wrap_pi(best - cur))

    def _yaw_ik_errors(self, side, pc, cube_yaw, tilt_g):
        """IK position error (max of grasp and pre-grasp pose) for the 4 face-aligned directed yaws.
        Pure function of (side, cube pose) -> memoized (does not make the expert history dependent)."""
        key = (side, *np.round(np.asarray(pc) / 0.003).astype(int).tolist(), int(round(cube_yaw / 0.02)))
        if key in self._feas:
            return self._feas[key]
        ik = self.iks[side]
        p_grasp = np.array([pc[0], pc[1], max(pc[2] + GRASP_DZ, GRASP_Z_MIN)])
        a = ik.approach_dir(p_grasp, tilt_g)
        p_pre = p_grasp - a * PRE_H
        tilt_pre = max(self._tilt(side, p_pre), tilt_g)
        po = ik.pan_origin
        pan = np.arctan2(pc[1] - po[1], pc[0] - po[0])
        errs = []
        for k in range(4):
            y = wrap_pi(cube_yaw + k * np.pi / 2)
            q5, e1 = ik.solve(np.array([pan, 0.0, 0.4, 1.0, 0.0]), p_grasp, yaw=y, tilt=tilt_g, iters=150, directed=True)
            _, e2 = ik.solve(q5, p_pre, yaw=y, tilt=tilt_pre, iters=150, directed=True)
            errs.append(max(e1, e2))
        if len(self._feas) > 20000:
            self._feas.clear()
        self._feas[key] = errs
        return errs

    def _tilt(self, side, pos):
        po = self.iks[side].pan_origin
        r = float(np.linalg.norm(pos[:2] - po[:2]))
        return min_tilt(r, float(pos[2]))

    def _arm_step(self, side, q6, goal_pos, yaw, vmax, tilt_min=0.0):
        """Bounded cartesian step toward goal_pos; IK warm-started at the current true joints. Returns 5 joints.

        The approach tilt is the minimal feasible tilt at the next waypoint, but at least `tilt_min`."""
        ik = self.iks[side]
        p_cur, _ = ik.fk(q6[:5])
        delta = goal_pos - p_cur
        n = np.linalg.norm(delta)
        step = vmax * DT
        p_next = goal_pos if n <= step else p_cur + delta * (step / n)
        tilt = max(self._tilt(side, p_next), tilt_min)
        q5, err = ik.solve(q6, p_next, yaw=yaw, tilt=tilt, iters=50, directed=True)
        if err > 0.004:
            # local IK stuck (e.g. odd configuration reached by another policy): solve the final goal from a
            # canonical seed and move toward it in joint space
            po = ik.pan_origin
            pan = np.arctan2(goal_pos[1] - po[1], goal_pos[0] - po[0])
            seed = np.array([pan, 0.0, 0.4, 1.0, q6[4]])
            q5, err = ik.solve(seed, goal_pos, yaw=yaw, tilt=self._tilt(side, goal_pos), iters=150, directed=True)
        return self._limit(q6, q5)

    @staticmethod
    def _limit(q6, q5):
        dq = q5 - q6[:5]
        m = np.max(np.abs(dq))
        if m > DQ_MAX:
            dq *= DQ_MAX / m
        return q6[:5] + dq

    @staticmethod
    def _grip(g_cur, g_goal):
        return g_cur + np.clip(g_goal - g_cur, -DG_MAX, DG_MAX)

    def _home(self, q6, phase="home"):
        return np.r_[self._limit(q6, HOME[:5]), self._grip(q6[5], GRIPPER_OPEN if phase == "home" else HOME[5])]

    # ------------------------------------------------------------------ skills
    def _pick_place(self, priv, side, c, place, q6):
        """One arm: pick cube c and (optionally) place its center at `place` (xyz). place=None -> lift.

        Returns (q6_target_true, phase_name).
        """
        h = priv[f"{c}_half"]
        pc = priv[f"{c}_pos"]
        pee = priv[f"{side}_ee_pos"]
        Ree = priv[f"{side}_ee_xmat"]
        g = q6[5]
        grasped = priv[f"{side}_grasp_{c}"]
        in_jaws = self._cube_in_jaws(priv, side, c)
        cur_yaw = _closing_yaw(Ree)

        if grasped and in_jaws:
            close = GRIPPER_CLOSED
            if place is None:  # lift
                goal = np.array([pee[0], pee[1], 0.13])
                return np.r_[self._arm_step(side, q6, goal, None, V_MAX), self._grip(g, close)], "lift"
            tgt = place + np.array([0, 0, GRASP_DZ])
            dxy = np.linalg.norm(pc[:2] - place[:2])
            if dxy > 0.010:
                if pee[2] < CARRY_Z - 0.03 and dxy > 0.04:
                    goal = np.array([pee[0], pee[1], CARRY_Z])           # straight up first
                elif dxy > 0.03:
                    goal = np.array([tgt[0], tgt[1], max(CARRY_Z, tgt[2] + 0.04)])
                else:  # fine xy alignment, keep height
                    goal = np.array([tgt[0] + (pee[0] - pc[0]), tgt[1] + (pee[1] - pc[1]), max(pee[2], tgt[2] + 0.01)])
                return np.r_[self._arm_step(side, q6, goal, None, V_MAX), self._grip(g, close)], "carry"
            if self.task == "stack":
                touching_target = priv["cubes_touch"]
                surface = priv["green_pos"][2] + priv["green_half"]
            else:
                touching_target = priv[f"{c}_table_contact"]
                surface = 0.0
            gap = priv[f"{c}_bottom_z"] - surface        # lowest cube corner above the support surface
            if gap > 0.004 and not touching_target:
                goal = np.array([tgt[0] + (pee[0] - pc[0]), tgt[1] + (pee[1] - pc[1]), tgt[2] - 0.004])
                return np.r_[self._arm_step(side, q6, goal, None, V_MAX_SLOW), self._grip(g, close)], "lower"
            return np.r_[q6[:5], self._grip(g, GRIPPER_OPEN)], "release"

        # ---------------- not holding the cube
        if self._placed(priv, c, place):
            near = np.linalg.norm(pee[:2] - pc[:2]) < 0.06
            if near and pee[2] < pc[2] + h + 0.06:
                goal = np.array([pee[0], pee[1], pc[2] + h + 0.09])
                return np.r_[self._arm_step(side, q6, goal, None, V_MAX_SLOW), self._grip(g, GRIPPER_OPEN)], "retreat"
            return self._home(q6), "home"

        # need to (re)grasp: approach along the gripper axis of the grasp pose (top-down if feasible)
        p_grasp = np.array([pc[0], pc[1], max(pc[2] + GRASP_DZ, GRASP_Z_MIN)])
        tilt_g = self._tilt(side, p_grasp)
        a = self.iks[side].approach_dir(p_grasp, tilt_g)
        yaw, yaw_err = self._choose_yaw(side, priv, c, q6, tilt_g)
        p_pre = p_grasp - a * PRE_H
        rel = pee - p_grasp
        s_ax = -(rel @ a)                                 # distance above the grasp point along the approach axis
        d_perp = np.linalg.norm(rel + a * s_ax)           # distance from the approach axis
        dxy = np.linalg.norm(pee[:2] - p_grasp[:2])
        low = pee[2] < p_grasp[2] + 0.010

        if in_jaws and low and (g < GRIPPER_OPEN - 0.05 or d_perp < 0.006):
            return np.r_[self._arm_step(side, q6, p_grasp, yaw, V_MAX_SLOW, tilt_g), self._grip(g, GRIPPER_CLOSED)], "close"
        if g < GRIPPER_OPEN - 0.1 and not in_jaws:
            # missed / dropped: open the gripper and back off upward
            goal = np.array([pee[0], pee[1], max(pee[2], p_pre[2])])
            return np.r_[self._arm_step(side, q6, goal, yaw, V_MAX_SLOW), self._grip(g, GRIPPER_OPEN)], "reopen"
        blocked = priv[f"{side}_touch_{c}"] and not in_jaws and s_ax > 0.008
        if blocked:
            # a jaw rests on the cube: back off along the approach axis and re-align
            goal = p_grasp - a * (s_ax + 0.03)
            return np.r_[self._arm_step(side, q6, goal, yaw, V_MAX_SLOW, tilt_g), self._grip(g, GRIPPER_OPEN)], "backoff"
        if d_perp < 0.008 and s_ax > -0.004 and yaw_err < 0.15 and g > GRIPPER_OPEN - 0.15:
            vm = V_MAX if s_ax > 0.03 else V_MAX_SLOW
            goal = p_grasp - a * max(s_ax - 0.02, 0.0)   # next point ON the approach axis (fixes lateral error first)
            return np.r_[self._arm_step(side, q6, goal, yaw, vm, tilt_g), self._grip(g, GRIPPER_OPEN)], "descend"
        if pee[2] < p_pre[2] - 0.02 and dxy > 0.015:
            goal = np.array([pee[0], pee[1], p_pre[2]])
            po = self.iks[side].pan_origin
            if np.linalg.norm(pee[:2] - po[:2]) < 0.14:   # too close to the base to rise vertically: move out too
                goal[:2] = pee[:2] + 0.5 * (p_pre[:2] - pee[:2])
            return np.r_[self._arm_step(side, q6, goal, yaw, V_MAX), self._grip(g, GRIPPER_OPEN)], "up"
        vm = V_MAX if np.linalg.norm(pee - p_pre) > 0.03 else V_MAX_SLOW
        return np.r_[self._arm_step(side, q6, p_pre, yaw, vm, tilt_g), self._grip(g, GRIPPER_OPEN)], "approach"

    def _placed(self, priv, c, place):
        if place is None:
            return False
        pc = priv[f"{c}_pos"]
        if self.task == "stack":
            return np.linalg.norm(pc[:2] - place[:2]) < 0.013 and abs(pc[2] - place[2]) < 0.007
        if self.task == "sort":
            box = "right" if c == "red" else "left"
            return L.in_box(pc, box, margin=0.004) and pc[2] < priv[f"{c}_half"] + 0.004
        return False

    # ------------------------------------------------------------------ main
    def act(self, env) -> np.ndarray:
        e = env.unwrapped
        if self.iks is None or self._model_id != id(e.model):
            self.reset(env)
        priv = e.priv_state()
        q = priv["q_true"]
        qL, qR = q[:6].copy(), q[6:].copy()
        self.phase = {}
        if self.task == "lift":
            tR, self.phase["right"] = self._pick_place(priv, "right", "red", None, qR)
            tL, self.phase["left"] = self._home(qL, "idle"), "idle"
        elif self.task == "stack":
            pg = priv["green_pos"]
            place = np.array([pg[0], pg[1], pg[2] + priv["green_half"] + priv["red_half"] + 0.002])
            tR, self.phase["right"] = self._pick_place(priv, "right", "red", place, qR)
            tL, self.phase["left"] = self._home(qL, "idle"), "idle"
        else:  # sort
            placeR = self._place_in_box("right", priv["red_half"])
            placeL = self._place_in_box("left", priv["green_half"])
            tR, self.phase["right"] = self._pick_place(priv, "right", "red", placeR, qR)
            if self._left_may_go(priv):
                tL, self.phase["left"] = self._pick_place(priv, "left", "green", placeL, qL)
            else:
                tL, self.phase["left"] = self._home(qL), "wait"
        target_true = np.concatenate([tL, tR])
        return (target_true + priv["joint_offset"]).astype(np.float32)

    @staticmethod
    def _place_in_box(box, half):
        c = L.BOX_CENTERS[box]
        return np.array([c[0], c[1], half + 0.001])

    @staticmethod
    def _left_may_go(priv):
        """Sort coordination (state based): the left arm works in the middle box only when it cannot collide
        with the right arm: red already out of the middle box, or red clearly on the right side of green."""
        pr, pgr = priv["red_pos"], priv["green_pos"]
        if priv["left_grasp_green"]:
            return True
        if not L.in_box(pr, "middle", margin=-0.03):
            return True
        right_ee = priv["right_ee_pos"]
        lateral_ok = (pgr[1] - pr[1]) > 0.08 and (pgr[1] - right_ee[1]) > 0.08
        return bool(lateral_ok)


# =====================================================================================================================
# Teacher v2 (round 2, ADDITIVE): labels a student can learn.  make_expert(task, variant="v2").
# The default variant "v1" is the class `Expert` above, unchanged (bit-identical actions/states).
#
# Problem with v1 (round-1 audits): `_choose_yaw` ranks the 4 directed face-aligned grasp yaws by |rotation from the
# CURRENT gripper yaw| (plus a roll-limit check on the current roll), so when the wrist is ~45 deg between two options
# the label flips between rolling one way or the other; an L1-trained student averages the flips into ~0 roll and
# deadlocks with the jaws resting on the cube.
# v2: the choice is a function of the SCENE only (cube poses + arm geometry):
#   * each option k (closing yaw = cube_yaw + k*pi/2, moving jaw on the +yaw side) is mapped to the wrist roll that
#     realizes it at the grasp pose; the options are ranked by |that target roll - 0| (0 = HOME roll, "neutral"),
#   * feasibility = grasp + pre-grasp IK reachable AND target roll inside the joint limits (no current-roll test),
#   * clearance of the open jaws from the other cube and the tilted-approach term are kept as in v1 (scene only),
#   * the option table is memoized per cube-pose bin (3 mm, 0.02 rad) and computed at the BIN CENTRE, so it is a pure
#     function of the (quantized) cube pose: labels never depend on query history (DAgger relabeling is reactive).
#   * ONE documented, small hysteresis (the only robot-state dependence of the choice): when the cube is already
#     between the jaws (`_cube_in_jaws`) and the gripper is aligned (|yaw error| < 0.15 rad, the descend gate) with a
#     feasible, fully clear option whose cost is within V2_HYST = 0.10 rad of the best, that option is kept (prevents a
#     90-deg re-orientation in the middle of a close when a nudged cube sits at the 45-deg tie).
#   * when steering to the chosen yaw, the IK is seeded with the option's TARGET roll (not the current roll), so the
#     wrist always turns toward the scene-determined roll and never runs the "short way" into a roll limit.
# All phase logic (approach, descend, close, backoff, reopen, lift, carry, place, retreat) is inherited from v1.
# Measured (exp/teacher_v2/NOTES.md): teacher success = v1; label flips removed; NO student gain in a stack A/B.
V2_POS_BIN = 0.003      # m: cube-position quantization of the option table
V2_YAW_BIN = 0.02       # rad: cube-yaw quantization of the option table
V2_HYST = 0.10          # rad: tie margin of the hysteresis (see above)
V2_ALIGN_TOL = 0.15     # rad: "aligned" (= descend gate of v1)


class ExpertV2(Expert):
    """Teacher v2: scene-determined grasp-yaw choice (see the block comment above). Reactive like v1."""

    variant = "v2"

    def __init__(self, task: str):
        super().__init__(task)
        self._opt2 = {}
        self._roll_tgt = {}     # side -> target roll of the option chosen IN THE CURRENT _pick_place call (control)
        self.last_choice = {}   # logging only: side -> (k, yaw, target_roll); never read by the decision logic

    def _yaw_options_v2(self, side, pc, cube_yaw):
        """[(cost, feasible, target_roll)] for the 4 directed options k (closing yaw = cube_yaw + k*pi/2).

        Pure function of (side, cube pose bin): evaluated at the bin centre and memoized."""
        ip = np.round(np.asarray(pc, dtype=float) / V2_POS_BIN).astype(int)
        iy = int(np.round(float(cube_yaw) / V2_YAW_BIN))
        key = (side, *ip.tolist(), iy)
        hit = self._opt2.get(key)
        if hit is not None:
            return hit
        ik = self.iks[side]
        pcc = ip * V2_POS_BIN
        yc = iy * V2_YAW_BIN
        p_grasp = np.array([pcc[0], pcc[1], max(pcc[2] + GRASP_DZ, GRASP_Z_MIN)])
        tg = self._tilt(side, p_grasp)
        a = ik.approach_dir(p_grasp, tg)
        p_pre = p_grasp - a * PRE_H
        tilt_pre = max(self._tilt(side, p_pre), tg)
        po = ik.pan_origin
        pan = np.arctan2(pcc[1] - po[1], pcc[0] - po[0])
        # grasp pose with the NEUTRAL wrist roll (yaw=None keeps the roll at its seed value 0)
        q0, _ = ik.solve(np.array([pan, 0.0, 0.4, 1.0, 0.0]), p_grasp, yaw=None, tilt=tg, iters=150)
        q0 = q0.copy()
        q0[4] = 0.0
        _, R0 = ik.fk(q0)
        cy0 = _closing_yaw(R0)
        q1 = q0.copy()
        q1[4] = 0.1
        _, R1 = ik.fk(q1)
        sgn = 1.0 if wrap_pi(_closing_yaw(R1) - cy0) > 0 else -1.0
        out = []
        for k in range(4):
            y = wrap_pi(yc + k * np.pi / 2)
            d = float(wrap_pi(y - cy0))
            roll = sgn * d                               # target wrist roll realizing yaw y at the grasp pose
            inside = (ik.lo[4] + 0.05) < roll < (ik.hi[4] - 0.05)
            seed = np.r_[q0[:4], np.clip(roll, ik.lo[4], ik.hi[4])]
            q5, e1 = ik.solve(seed, p_grasp, yaw=y, tilt=tg, iters=150, directed=True)
            _, e2 = ik.solve(q5, p_pre, yaw=y, tilt=tilt_pre, iters=150, directed=True)
            out.append((abs(d), bool(inside and max(e1, e2) < 0.003), roll))
        if len(self._opt2) > 20000:
            self._opt2.clear()
        self._opt2[key] = out
        return out

    def _choose_yaw(self, side, priv, c, q6, tilt_g=0.0):
        ik = self.iks[side]
        pc = priv[f"{c}_pos"]
        cube_yaw = priv[f"{c}_yaw"]
        cur = _closing_yaw(priv[f"{side}_ee_xmat"])
        others = [priv[f"{o}_pos"] for o in priv["active_cubes"] if o != c]
        opts = self._yaw_options_v2(side, pc, cube_yaw)
        po = ik.pan_origin
        radial = np.arctan2(pc[1] - po[1], pc[0] - po[0])
        ys, keys = [], []
        for k in range(4):
            y = wrap_pi(cube_yaw + k * np.pi / 2)
            cost, feasible, _ = opts[k]
            u = np.array([np.cos(y), np.sin(y)])
            clear = 1.0
            for o in others:
                if abs(o[2] - pc[2]) > 0.05:
                    continue
                pm = pc[:2] + 0.045 * u      # moving jaw (open)
                pf = pc[:2] - 0.028 * u      # fixed jaw
                clear = min(clear, np.linalg.norm(o[:2] - pm) - 0.006, np.linalg.norm(o[:2] - pf) + 0.004)
            off_tan = abs(np.sin(y - radial))
            ys.append(y)
            keys.append((not feasible, clear < 0.038, -min(clear, 0.038), cost + 3.0 * tilt_g * off_tan))
        b = min(range(4), key=lambda k: keys[k])
        # hysteresis (documented above): only with the cube between the jaws and the gripper already aligned
        j = min(range(4), key=lambda k: abs(wrap_pi(ys[k] - cur)))
        if (j != b and abs(wrap_pi(ys[j] - cur)) < V2_ALIGN_TOL and not keys[j][0] and not keys[j][1]
                and not keys[b][1] and keys[j][3] <= keys[b][3] + V2_HYST and self._cube_in_jaws(priv, side, c)):
            b = j
        self.last_choice[side] = (b, ys[b], opts[b][2])
        self._roll_tgt[side] = float(np.clip(opts[b][2], ik.lo[4], ik.hi[4]))
        return ys[b], abs(wrap_pi(ys[b] - cur))

    def _pick_place(self, priv, side, c, place, q6):
        self._roll_tgt.pop(side, None)      # a target roll is only valid within the call that chose it
        return super()._pick_place(priv, side, c, place, q6)

    def _arm_step(self, side, q6, goal_pos, yaw, vmax, tilt_min=0.0):
        """v1's bounded cartesian step, but when steering to the chosen grasp yaw the IK is seeded with that option's
        TARGET wrist roll, so the wrist always turns toward the scene-determined roll (v1 seeds with the current roll
        and follows the shortest closing-yaw rotation, which - with a roll far from neutral, e.g. after a perturbed
        prefix or a student's motion - can run into the roll limit and stall there)."""
        r = self._roll_tgt.get(side) if yaw is not None else None
        if r is None:
            return super()._arm_step(side, q6, goal_pos, yaw, vmax, tilt_min)
        ik = self.iks[side]
        p_cur, _ = ik.fk(q6[:5])
        delta = goal_pos - p_cur
        n = np.linalg.norm(delta)
        step = vmax * DT
        p_next = goal_pos if n <= step else p_cur + delta * (step / n)
        tilt = max(self._tilt(side, p_next), tilt_min)
        seed = np.array(q6[:5], dtype=float)
        seed[4] = r
        q5, err = ik.solve(seed, p_next, yaw=yaw, tilt=tilt, iters=50, directed=True)
        if err > 0.004:
            po = ik.pan_origin
            pan = np.arctan2(goal_pos[1] - po[1], goal_pos[0] - po[0])
            seed = np.array([pan, 0.0, 0.4, 1.0, r])
            q5, err = ik.solve(seed, goal_pos, yaw=yaw, tilt=self._tilt(side, goal_pos), iters=150, directed=True)
        return self._limit(q6, q5)


class ExpertV2R(ExpertV2):
    """v2 + rotation-free recovery. In `backoff` (a jaw rests on the cube) and `reopen` (jaws closed on nothing) the
    wrist roll is HELD and the arm only translates (backoff: up along the approach axis; reopen: straight up to the
    pre-grasp height, gripper opening); re-orientation to the chosen grasp yaw happens only in `approach`, clear of the
    cube. Reason (replay of round-1 student deadlocks): v1/v2 scale the whole joint step to <= 0.1 rad, so a max-rate
    wrist-roll label left only ~0.5 mm/step of back-off translation -> the 'corrective' label was 'roll the wrist while
    the jaws press on the cube', i.e. it depended entirely on the (hard to perceive) roll direction."""

    variant = "v2r"

    def _pick_place(self, priv, side, c, place, q6):
        tgt, phase = super()._pick_place(priv, side, c, place, q6)
        if phase not in ("backoff", "reopen"):
            return tgt, phase
        pc = priv[f"{c}_pos"]
        pee = priv[f"{side}_ee_pos"]
        p_grasp = np.array([pc[0], pc[1], max(pc[2] + GRASP_DZ, GRASP_Z_MIN)])
        tilt_g = self._tilt(side, p_grasp)
        a = self.iks[side].approach_dir(p_grasp, tilt_g)
        if phase == "backoff":
            s_ax = -((pee - p_grasp) @ a)
            arm = self._arm_step(side, q6, p_grasp - a * (s_ax + 0.03), None, V_MAX_SLOW, tilt_g)
        else:
            p_pre = p_grasp - a * PRE_H
            arm = self._arm_step(side, q6, np.array([pee[0], pee[1], max(pee[2], p_pre[2])]), None, V_MAX_SLOW)
        return np.r_[arm, tgt[5]], phase


EXPERT_VARIANTS = ("v1", "v2", "v2r")


def make_expert(task: str, variant: str = "v1") -> Expert:
    """variant "v1" (default): the round-1 teacher, unchanged.  "v2": ExpertV2 (scene-determined grasp yaw).
    "v2r": ExpertV2R (v2 + rotation-free backoff/reopen)."""
    if variant == "v1":
        return Expert(task)
    if variant == "v2":
        return ExpertV2(task)
    if variant == "v2r":
        return ExpertV2R(task)
    raise ValueError(f"unknown expert variant {variant!r}; expected one of {EXPERT_VARIANTS}")
