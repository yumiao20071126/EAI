#!/usr/bin/env python3
"""Demo video of the frozen round-2 student policies (bc_dagger_v2, seed-0 runs, final DAgger iteration).

  MUJOCO_GL=egl /home/qhhu/yushi/proj/.venv/bin/python demo/make_policy_video.py --out /home/qhhu/yushi/Track1_policy_demo.mp4

Each episode is rolled out exactly like learn.evaluate does it: same env construction, CPU inference, 1 torch thread,
n_exec 2. The only addition is an extra free-camera renderer that reads the sim state for the video. Rendering does
not touch the physics. The script checks every episode's success and step count against the recorded per-episode result
in results/r2_<task>_confirm.json and prints a MISMATCH line if they differ.
Seeds are the first confirmatory test seed (100100), whatever the outcome. They are not picked for success.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CKPT = {
    "lift": "exp/r2_lift/s0/ckpt/iter6/ckpt_last.pt",
    "stack": "exp/r2_stack/seed0/ckpt/iter6/ckpt_last.pt",
    "sort": "exp/r2_sort/seed0/ckpt/iter6/ckpt_last.pt",
}
TASK_TEXT = {
    "lift": "Lift: pick up the red cube",
    "stack": "Stack: place the red cube on the green cube",
    "sort": "Sort: put each cube into its box (two arms)",
}
COND_TEXT = {
    "nominal": "no calibration error",
    "real_perturb": "realistic calibration errors (camera pose, joint offsets, gains, lighting)",
    "hard_perturb": "held-out stress test (~2x errors, wrist-cam mount error, servo deadband, latency)",
}
COND_SHORT = {"nominal": "nominal", "real_perturb": "realistic errors", "hard_perturb": "hard stress test"}

W, H = 1280, 720
MAIN_W = 960
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def recorded(task, cond, seed):
    d = json.load(open(PROJ / f"results/r2_{task}_confirm.json"))
    recs = d if isinstance(d, list) else d.get("records", [d])
    for r in recs:
        if r["method"] == "bc_dagger_v2" and r["condition"] == cond:
            for e in r["per_episode"]:
                if e["seed"] == seed:
                    return bool(e["success"]), int(e["steps"])
    return None


def free_camera(cfg):
    import mujoco
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cfg["lookat"]
    cam.distance = cfg["distance"]
    cam.azimuth = cfg["azimuth"]
    cam.elevation = cfg["elevation"]
    return cam


def compose(main_rgb, obs, policy_cams, lines, status=None, speed=1):
    canvas = Image.new("RGB", (W, H), (18, 18, 22))
    canvas.paste(Image.fromarray(main_rgb), (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    # caption box on the main view
    f1, f2 = font(24, True), font(19)
    d.rectangle([0, 0, MAIN_W, 30 + 26 * (len(lines) - 1) + 14], fill=(0, 0, 0, 150))
    y = 10
    for i, s in enumerate(lines):
        d.text((14, y), s, font=f1 if i == 0 else f2, fill=(255, 255, 255))
        y += 32 if i == 0 else 26
    if speed != 1:
        d.text((MAIN_W - 90, 12), f"{speed}x speed", font=font(19, True), fill=(255, 220, 90))
    if status is not None:
        ok = status == "SUCCESS"
        col = (40, 170, 70, 230) if ok else (200, 50, 40, 230)
        tw = d.textlength(status, font=font(40, True))
        x0, y0 = (MAIN_W - tw) / 2 - 24, H - 100
        d.rounded_rectangle([x0, y0, x0 + tw + 48, y0 + 66], 12, fill=col)
        d.text((x0 + 24, y0 + 8), status, font=font(40, True), fill=(255, 255, 255))
    # right column: what the policy actually sees
    d.text((MAIN_W + 14, 10), "Policy input (RGB only)", font=font(20, True), fill=(235, 235, 235))
    n = len(policy_cams)
    ph = min(240, (H - 50 - 28 * n) // n)
    pw = int(ph * 4 / 3)
    y = 44
    for c in policy_cams:
        img = Image.fromarray(obs["images"][c]).resize((pw, ph), Image.NEAREST)
        d.text((MAIN_W + 14, y), {"front": "front camera 96x128", "right_wrist": "right wrist camera 96x128",
                                  "left_wrist": "left wrist camera 96x128"}[c], font=font(16), fill=(190, 190, 190))
        canvas.paste(img, (MAIN_W + (320 - pw) // 2, y + 22))
        y += ph + 28 + 6
    return np.asarray(canvas)


def card(lines, sub=None):
    canvas = Image.new("RGB", (W, H), (18, 18, 22))
    d = ImageDraw.Draw(canvas)
    y = H // 2 - 30 * len(lines)
    for i, s in enumerate(lines):
        f = font(44 if i == 0 else 28, bold=(i == 0))
        tw = d.textlength(s, font=f)
        d.text(((W - tw) / 2, y), s, font=f, fill=(255, 255, 255) if i == 0 else (205, 205, 210))
        y += 66 if i == 0 else 44
    if sub:
        f = font(20)
        for s in sub:
            tw = d.textlength(s, font=f)
            d.text(((W - tw) / 2, y + 20), s, font=f, fill=(150, 150, 160))
            y += 30
    return np.asarray(canvas)


def table_card():
    """Success rates on the 100 confirmatory test seeds (100100-100199); numbers are read from results/*.json."""
    rows = [
        ("Ordinary rule-based (front camera)", "rule_based_front"),
        ("Rule-based + wrist camera", "rule_based"),
        ("Learned policy (this video)", "bc_dagger_v2"),
    ]
    conds = ["nominal", "real_perturb", "hard_perturb"]
    tasks = ["lift", "stack", "sort"]
    vals = {}
    for f in PROJ.glob("results/*.json"):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for r in (d if isinstance(d, list) else d.get("records", [d])):
            if isinstance(r, dict) and r.get("seeds") == [100100, 100199]:
                vals[(r.get("method"), r.get("task"), r.get("condition"))] = r.get("successes")
    canvas = Image.new("RGB", (W, H), (18, 18, 22))
    d = ImageDraw.Draw(canvas)
    d.text((60, 40), "Success rate on 100 unseen test seeds (%)", font=font(36, True), fill=(255, 255, 255))
    d.text((60, 92), "columns per task: nominal / realistic errors / hard stress test", font=font(22),
           fill=(180, 180, 190))
    x0, y0 = 60, 170
    d.text((x0 + 480, y0), "Lift", font=font(26, True), fill=(230, 230, 230))
    d.text((x0 + 720, y0), "Stack", font=font(26, True), fill=(230, 230, 230))
    d.text((x0 + 960, y0), "Sort", font=font(26, True), fill=(230, 230, 230))
    for i, (label, m) in enumerate(rows):
        y = y0 + 70 + 80 * i
        hl = m == "bc_dagger_v2"
        if hl:
            d.rectangle([x0 - 16, y - 14, W - 44, y + 48], fill=(34, 52, 40))
        d.text((x0, y), label, font=font(24, hl), fill=(255, 255, 255))
        for j, t in enumerate(tasks):
            s = " / ".join(str(vals.get((m, t, c), "-")) for c in conds)
            d.text((x0 + 480 + 240 * j, y), s, font=font(24, hl), fill=(255, 255, 255))
    notes = [
        "Learned policy: RGB-only student distilled from a privileged scripted teacher (DART + BC + DAgger), 0.99M params.",
        "It beats the ordinary rule-based controller under calibration errors (Lift, Stack, Sort-hard; p < 0.01),",
        "but not the stronger rule-based controller that also uses the wrist camera.",
        "Sort: arm-arm collisions are not simulated; see report for collision-adjusted numbers.",
    ]
    for k, s in enumerate(notes):
        d.text((x0, y0 + 330 + 34 * k), s, font=font(20), fill=(180, 180, 190))
    return np.asarray(canvas)


def rollout(task, cond, seed, cam_cfg, speed=1):
    import mujoco
    from learn.common import get_sim, make_env_retry, make_perturb
    from learn.policy import LearnedPolicy

    sim = get_sim("so101sim")
    pol = LearnedPolicy(str(PROJ / CKPT[task]), device="cpu", n_exec=2, num_threads=1, task=task)
    env = make_env_retry(sim, task=task, image_size=tuple(pol.image_size), cameras=tuple(pol.cameras),
                         perturb=make_perturb(sim, cond), max_steps=None)
    u = env.unwrapped
    ren = mujoco.Renderer(u.model, 720, MAIN_W)
    cam = free_camera(cam_cfg)

    def shot():
        ren.update_scene(u.data, camera=cam)
        return ren.render().copy()

    lines0 = ["Learned policy (RGB student, BC + DAgger)", TASK_TEXT[task],
              f"Condition: {COND_TEXT[cond]}", f"Unseen test seed {seed}"]
    obs, info = env.reset(seed=seed)
    pol.reset()
    frames = [compose(shot(), obs, pol.cameras, lines0 + ["t = 0.00 s"], speed=speed)]
    steps, success, done = 0, False, False
    while not done:
        seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
        for a in seq:
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            success = success or bool(info.get("success", False))
            done = bool(term or trunc)
            if steps % speed == 0 or done:
                frames.append(compose(shot(), obs, pol.cameras, lines0 + [f"t = {steps / 20:.2f} s  (step {steps})"],
                                      speed=speed))
            if done:
                break
    status = "SUCCESS" if success else "FAILED (time limit)"
    last = compose(shot(), obs, pol.cameras, lines0 + [f"t = {steps / 20:.2f} s  (step {steps})"], status, speed)
    frames += [last] * 30
    rec = recorded(task, cond, seed)
    tag = "OK" if rec == (success, steps) else f"MISMATCH recorded={rec}"
    print(f"{task} {cond} seed {seed}: success={success} steps={steps} [{tag}]", flush=True)
    env.close()
    ren.close()
    return frames, success, steps


def write_mp4(frames, path, fps=20):
    import av
    out = av.open(str(path), "w")
    st = out.add_stream("libx264", rate=fps)
    st.width, st.height, st.pix_fmt = W, H, "yuv420p"
    st.options = {"crf": "23", "preset": "medium", "movflags": "+faststart"}
    for f in frames:
        for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
            out.mux(p)
    for p in st.encode():
        out.mux(p)
    out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJ / "demo/policy_demo.mp4"))
    ap.add_argument("--clips", default="lift:real_perturb:1,stack:real_perturb:1,sort:real_perturb:1,"
                                       "lift:hard_perturb:1,stack:hard_perturb:1,sort:hard_perturb:3")
    ap.add_argument("--seed", type=int, default=100100)
    ap.add_argument("--azimuth", type=float, default=200)
    ap.add_argument("--elevation", type=float, default=-32)
    ap.add_argument("--distance", type=float, default=0.95)
    ap.add_argument("--lookat", default="0.17,-0.30,0.05")
    ap.add_argument("--still", default="", help="task:cond -> only save the first frame as PNG (camera tuning)")
    a = ap.parse_args()
    cam_cfg = dict(lookat=[float(v) for v in a.lookat.split(",")], distance=a.distance, azimuth=a.azimuth,
                   elevation=a.elevation)
    if a.still:
        import mujoco
        from learn.common import get_sim, make_env_retry, make_perturb
        task, cond = a.still.split(":")
        sim = get_sim("so101sim")
        env = make_env_retry(sim, task=task, image_size=(96, 128), cameras=("front", "left_wrist", "right_wrist"),
                             perturb=make_perturb(sim, cond), max_steps=None)
        obs, _ = env.reset(seed=a.seed)
        ren = mujoco.Renderer(env.unwrapped.model, 720, MAIN_W)
        ren.update_scene(env.unwrapped.data, camera=free_camera(cam_cfg))
        img = compose(ren.render().copy(), obs, ("front", "left_wrist", "right_wrist"), ["still", task, cond])
        Image.fromarray(img).save(a.out)
        print("wrote", a.out)
        return
    video = [card(["Track 1 (SO-101, simulation): learned policy demo",
                   "RGB-only student policy, frozen final model, unseen test seeds"],
                  ["Every episode below is the first test seed of its setting (not picked for success).",
                   "Left: scene view for humans. Right: the low-resolution images the policy actually receives."])] * 80
    summary = []
    for spec in a.clips.split(","):
        task, cond, speed = spec.split(":")
        speed = int(speed)
        video += [card([f"{task.capitalize()}  |  {COND_SHORT[cond]}", TASK_TEXT[task], COND_TEXT[cond]])] * 30
        fr, ok, steps = rollout(task, cond, a.seed, cam_cfg, speed)
        video += fr
        summary.append((task, cond, ok, steps))
    video += [table_card()] * 160
    write_mp4(video, a.out)
    print("wrote", a.out, f"{len(video)} frames = {len(video) / 20:.1f} s", summary)


if __name__ == "__main__":
    main()
