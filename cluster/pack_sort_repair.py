"""Export the frozen first-round baseline plus only the Sort fixes and scheduling code."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZipFile

from cluster.sort_repair import BASE

ROOT = Path(__file__).resolve().parents[1]
PATCH = ("learn/collect.py", "so101sim/env.py", "sim2real/validate.py", "cluster/train.sbatch",
         "cluster/sort_repair.py", "cluster/submit_sort_repair.sh")
FILES = [":(glob)learn/*.py", ":(glob)so101sim/*.py", "so101sim/assets", ":(glob)baseline/*.py",
         ":(glob)cluster/*.py", ":(glob)cluster/*.sbatch", ":(glob)sim2real/*.py",
         "sim2real/calibration.json", "dummy_eval.py", "track1_reference_scripts/assets/SO101/so101.urdf",
         ":(glob)track1_reference_scripts/calibration/robot_joints/eai-robot-bi-follower_*.json",
         "exp/confirm_eval/tools/armprox.py"]


def pack(console, output):
    """Use a clean destination, never checking out or editing another branch."""
    output.mkdir(parents=True, exist_ok=False)
    snapshot = subprocess.check_output(["git", "archive", BASE, "--", *FILES], cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(snapshot)) as archive:
        archive.extractall(output, filter="data")
    for path in PATCH:
        (output / path).write_bytes((ROOT / path).read_bytes())
    with ZipFile(console) as z:
        for path in z.namelist():
            f = Path(path)
            if f.parent == Path("robot_console/scripts") and f.suffix == ".py" and not f.name.startswith("."):
                z.extract(path, output)
    if not (output / "robot_console/scripts/policy_adapter.py").is_file():
        raise ValueError("Expected the course V2 console ZIP")
    (output / "BASE_REVISION").write_text(BASE + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("console_zip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.console_zip, args.output)
