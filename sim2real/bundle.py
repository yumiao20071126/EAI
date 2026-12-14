"""Build a small, portable student policy, without server paths or dataset files."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import argparse

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "dummy_eval.py",
    "baseline/__init__.py", "baseline/calib.py", "baseline/kinematics.py",
    "baseline/perception.py", "baseline/policy.py",
    "so101sim/__init__.py", "so101sim/layout.py",
    "sim2real/__init__.py", "sim2real/adapter.py", "sim2real/board.py", "sim2real/controller.py",
    "sim2real/calibration.py", "sim2real/calibration.json", "sim2real/requirements.txt",
    "sim2real/guided.py", "learn/__init__.py", "learn/policy.py", "learn/train.py",
    "learn/models.py", "learn/common.py", "learn/dataset.py", "learn/joint_space.py",
    "track1_reference_scripts/assets/SO101/so101.urdf",
]


def build(output):
    output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as bundle:
        for name in FILES:
            bundle.write(ROOT / name, "track1_visual_ik/" + name)
        bundle.write(ROOT / "docs/visual-ik.md", "track1_visual_ik/README.md")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/track1_visual_ik.zip")
    build(parser.parse_args().output)
