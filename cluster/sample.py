"""Generate a small directly trainable archive of calibrated simulation demonstrations."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from cluster.train_suite import Suite, TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.count <= 400:
        parser.error("Expected 1 to 400 episodes per task")
    if args.archive.exists():
        raise FileExistsError(args.archive)
    tasks = {}
    for task in TASKS:
        suite = Suite(task, args.work / "episodes", args.work / "reports", "sample",
                      reset_bank=args.profiles / f"{task}.json")
        folder = suite.demos("servo", dynamics=True, sample_count=args.count)
        report = json.loads((suite.output / "servo_collection.json").read_text())
        tasks[task] = (folder, report["quality"])
        print(task, "checked", report["quality"], flush=True)
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.archive.with_suffix(".partial.zip")
    with ZipFile(tmp, "x") as archive:
        for task, (folder, report) in tasks.items():
            for seed in report["accepted"]:
                name = f"ep_{seed:06d}.npz"
                archive.write(folder / name, f"{task}/{name}")
            archive.writestr(f"{task}/quality.json", json.dumps(report, indent=2, allow_nan=False))
        archive.writestr("README.txt",
            "Track 1 calibrated MuJoCo sample. Each task directory can be used as a single "
            "data_dirs entry with cluster.train_suite.parameters. RGB is JPEG 144x192 at 20 Hz. "
            "Use expert_action as the target. action contains injected exploration noise. "
            "domain_json is for auditing only. These training demonstrations are not test results.\n")
    tmp.replace(args.archive)
    print(args.archive)


if __name__ == "__main__":
    main()
