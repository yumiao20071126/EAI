"""Record the closed loop, including an observer camera never sent to the policy."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim2real.validate import ROOT, RATE, run

TASKS = {"lift": "Raise the red cube", "stack": "Place red on green", "sort": "Separate red and green"}
INK = "#f4f7f8"
MUTED = "#a5b6c4"
ACCENT = "#57e2be"


@lru_cache
def font(size, bold=False):
    for family in ("Arial", "DejaVuSans"):
        suffix = (" Bold" if family == "Arial" else "-Bold") if bold else ""
        try:
            return ImageFont.truetype(family + suffix + ".ttf", size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Recording:
    def __init__(self, output, stream, name, seed):
        self.output = output
        self.stream = stream
        self.name = name
        self.seed = seed
        self.renderer = None

    def close(self):
        if self.renderer:
            self.renderer.close()

    def __call__(self, env, obs, frame, success, timeout):
        import mujoco

        if self.renderer is None:
            self.renderer = mujoco.Renderer(env.model, 596, 968)
            self.camera = mujoco.MjvCamera()
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            dual = self.name == "sort"
            self.camera.lookat[:] = [0.17, -0.3 if dual else -0.46, 0.092]
            self.camera.azimuth = 196 if dual else 216
            self.camera.elevation = -34
            self.camera.distance = 0.89 if dual else 0.72

        self.renderer.update_scene(env.data, camera=self.camera)
        canvas = Image.new("RGB", (1280, 720), "#101a24")
        canvas.paste(Image.fromarray(self.renderer.render()), (16, 72))
        d = ImageDraw.Draw(canvas)
        n = list(TASKS).index(self.name) + 1
        d.text((18, 35), f"0{n} / 03", font=font(19, True), fill=ACCENT, anchor="lm")
        d.text((112, 34), self.name.title(), font=font(35, True), fill=INK, anchor="lm")
        d.text((246, 36), TASKS[self.name], font=font(21), fill=MUTED, anchor="lm")
        status = "SUCCESS" if success else "TIMEOUT" if timeout else "SIMULATION"
        d.text((812, 36), status, font=font(17, True), anchor="rm",
               fill=ACCENT if success else "#ffab87" if timeout else MUTED)
        d.text((977, 36), f"{frame/RATE:05.2f} s", font=font(25, True), fill=INK, anchor="rm")
        d.text((1008, 34), "RGB OBSERVATIONS", font=font(16, True), fill=ACCENT, anchor="lm")
        views = list(obs["images"].items())
        for i, (key, rgb) in enumerate(views):
            y = 68 + i * (213 if len(views) == 3 else 252)
            d.text((1008, y), key.replace("_", " ").upper(), font=font(15, True), fill=INK)
            image = cv2.resize(rgb, (248, 186), interpolation=cv2.INTER_AREA)
            canvas.paste(Image.fromarray(image), (1008, y + 22))
        d.text((18, 692), "SO-101    /    Visual IK    /    MuJoCo    /    Realistic perturbations",
               font=font(17, True), fill=INK, anchor="lm")
        d.text((978, 692), f"Seed {self.seed}    /    {RATE} Hz", font=font(17), fill=MUTED, anchor="rm")
        video_frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
        for _ in range(RATE if success or timeout else 1):
            for packet in self.stream.encode(video_frame):
                self.output.mux(packet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--out", type=Path, default=ROOT / "output/track1_visual_ik_demo.mp4")
    args = parser.parse_args()
    sys.path.insert(0, str(args.console.resolve() / "scripts"))
    import robot_console as console

    args.out.parent.mkdir(exist_ok=True, parents=True)
    adapter = console.PolicyFileAdapter(ROOT / "dummy_eval.py")
    with av.open(str(args.out), "w", options={"movflags": "+faststart"}) as output:
        stream = output.add_stream("libx264", rate=RATE)
        encoder = getattr(stream, "cctx", stream)
        encoder.width, encoder.height, encoder.pix_fmt = 1280, 720, "yuv420p"
        encoder.options = {"crf": "18", "preset": "veryfast"}
        for task in TASKS:
            recording = Recording(output, stream, task, args.seed)
            try:
                print(run(task, console.TASKS[task], adapter, args.seed, "real", 45, recording), flush=True)
            finally:
                recording.close()
        for packet in stream.encode():
            output.mux(packet)


if __name__ == "__main__":
    main()
