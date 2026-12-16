"""Verify the published tables, training receipts and checkpoints with Python 3.12+."""
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results/track1-round2"
WEIGHTS = ROOT / "checkpoints/track1-round2"
TASKS = ("lift", "stack", "sort")
MODELS = ("servo144", "dagger1", "dagger2", "mixed144", "finetune144")
CONDITIONS = ("nominal", "real_perturb", "hard_perturb")
CONTROLS = ("mixed-matched", "frozen-encoders")
DATASET = "a5fdbe5774d60cdd3e1e1791410e44f163126ab122407b45e706768b72ad71b8"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_table(name, rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    assert output.getvalue() == (SUMMARY / name).read_text(), name


def paired(rows):
    with (ROOT / "results/track1-round1/episodes.csv").open() as f:
        before = {(r["task"], r["policy"], r["condition"], int(r["seed"])):
                  int(r["console_passed"] or r["success"]) for r in csv.DictReader(f)}
    before.update({("sort", "mixed144", "hard_perturb", r["seed"]): r["success"]
                   for r in rows if r["seed"] >= 120000 and r["model"] == "mixed144"})
    counts = {}
    for r in rows:
        comparison = r["model"] == "calibrated-mixed144"
        if not comparison and (r["seed"] >= 101050 or r["model"] in CONTROLS):
            continue
        key = (r["task"], "mixed144" if comparison else r["model"], r["condition"])
        start = 120000 if comparison else 101000
        group = counts.setdefault((*key, start), dict(task=key[0], model=key[1], condition=key[2], seed_start=start,
                                             both=0, first_only=0, second_only=0, neither=0))
        old = before[(*key, r["seed"])]
        new = r["success"] if r["passed"] is None else r["passed"]
        group[("neither", "second_only", "first_only", "both")[2 * old + new]] += 1
    assert len(counts) == 43
    for r in counts.values():
        r["first"] = r["both"] + r["first_only"]
        r["second"] = r["both"] + r["second_only"]
        assert r["first"] + r["neither"] + r["second_only"] == 50
    return list(counts.values())


def training(folder, task, model, parent, losses):
    recipe = read(folder / "recipe.json")
    receipt = read(folder / "completed.json")
    result = receipt["result"]
    meta = result["meta"]
    assert meta["device"] == "cuda:0" and meta["task"] == task
    assert recipe["init_sha256"] == parent
    assert receipt["recipe"] == sha(folder / "recipe.json")
    assert recipe["config"] == read(folder / "config.json")["train"]
    assert set(receipt["files"]) == {"config.json", "log.json", "ckpt_last.pt", "ckpt_best.pt"}
    for name in ("config.json", "log.json"):
        assert receipt["files"][name] == sha(folder / name), folder / name
    checkpoint = WEIGHTS / model / task / "ckpt_last.pt"
    assert receipt["files"]["ckpt_last.pt"] == sha(checkpoint), checkpoint
    log = read(folder / "log.json")
    assert log["val"][-1] == result["final_val"]
    assert log["meta"]["total_steps"] == result["steps"] == log["val"][-1]["step"]
    for split in ("train", "val"):
        for point in log[split]:
            losses.append(dict(task=task, model=model, split=split, epoch=point["epoch"],
                               step=point["step"], loss=point["loss"]))
    if model == "frozen-encoders":
        assert recipe["config"]["experiment_sha256"] == sha(ROOT / "exp/mortis/frozen.py")
        assert recipe["config"]["frozen_module"] == "encoders"
        layers = read(folder / "verified_layers.json")
        assert layers["changed"] and all(not k.startswith("encoders.") for k in layers["changed"])
        reference = read(folder.parent / "finetune144/recipe.json")
        assert recipe["episodes_sha256"] == reference["episodes_sha256"]
        assert all(recipe["config"][k] == v for k, v in reference["config"].items() if k != "out_dir")
    return dict(task=task, model=model, steps=result["steps"], frames=meta["train_frames"],
                validation=meta["val_frames"], seconds=round(result["train_time_s"], 2),
                real_frames=meta["train_real_frames"], real_loss_fraction=meta["real_loss_fraction"],
                seed=recipe["config"]["seed"], keep_stats=recipe["config"]["keep_stats"],
                target=meta["joint_targets"], parent_sha256=parent,
                sha256=receipt["files"]["ckpt_last.pt"], recipe=receipt["recipe"])


def collection(records):
    rows = []
    for task in TASKS:
        audit = records / "data-audit" / task
        assert read(audit / "real/recipe.json")["dataset"] == DATASET
        real = read(audit / "real/manifest.json")
        resets = read(audit / "reset_audit.json")[task]
        assert real["counts"]["train"] == {"lift": 40, "stack": 80, "sort": 77}[task]
        for stage, count in (("servo", 400 if task == "sort" else 300),
                             ("rollout1", 150), ("rollout2", 150)):
            r = read(records / "results/real-start-v1" / task / f"{stage}_collection.json")
            original = read(audit / "sim" / stage / "collect_summary.json")
            assert all(r[k] == v for k, v in original.items())
            q = r["quality"]
            assert r["episodes"] == count and not r["errors"]
            assert r["successes"] + q["failed"] == count
            assert r["arm_contact_episodes"] == q["contacts"]
            assert len(set(q["accepted"])) == (r["successes_without_arm_contact"] if stage == "servo" else count)
            assert resets["resets_checked"] == (700 if task == "sort" else 600)
            rows.append(dict(task=task, stage=stage, episodes=count, frames=r["frames"], seconds=r["wall_time_s"],
                             successful=r["successes"], contacts=q["contacts"],
                             accepted=len(q["accepted"]), kept_frames=q["frames"], masked=q["masked"]))
    assert sum(r["episodes"] for r in rows) == 1900
    return rows


def heldout(results):
    rows = []
    for folder in [results / "stack-labels", *(results / "real-start-v1" / task for task in TASKS)]:
        task = "stack" if folder.name == "stack-labels" else folder.name
        files = sorted(folder.glob("*/heldout.json"), key=lambda p: p.parent.name)
        reference = read(files[0])
        for f in files:
            r = read(f)
            assert r["frames"] + r["masked_frames"] + r["rejected_frames"] == r["total_frames"]
            assert r["episodes"] + len(r["rejected_resets"]) == r["total_episodes"]
            assert r["rejected_resets"] == reference["rejected_resets"]
            rows.append(dict(task=task, model=f.parent.name, total=r["total_episodes"], replayed=r["episodes"],
                             emitted_frames=r["emitted_frames"], scored_frames=r["frames"],
                             command_mae_deg=r["all_emitted_vs_original"]["arm_mae_deg"]))
    assert len(rows) == 17
    return rows


def preflight(results, released):
    lift = read(results / "v2-checks/lift-replay.json")
    assert lift["frames"] == lift["degree_ticks"] == lift["normalized_ticks"] == 191
    assert lift["degrees_max_abs"] < 1e-4 and lift["gripper_percentage_points_max_abs"] == 0
    checks = read(results / "v2-checks/summary.json")
    assert checks["simulate"] and checks["operation"] == "check"
    expected = {(task, mode, norm) for task in TASKS for mode in ("ik", "hybrid") for norm in (True, False)}
    for r in checks["checks"]:
        expected.remove((r["task"], r["policy"], r["normalized"]))
        assert r["passed"] and r["returncode"] == 0
        assert r["sha256"] == (released[r["task"], "mixed144"] if r["policy"] == "hybrid" else None)
    assert not expected
    for task in TASKS:
        for condition in ("none", "real"):
            report = read(results / "real-start-v1" / task / "v2-hybrid" / f"{condition}.json")
            assert report["console"] == checks["console"]

    labels = results / "stack-labels"
    motion, bounded = (read(labels / m / "recipe.json") for m in ("motion", "bounded"))
    assert motion["episodes_sha256"] == bounded["episodes_sha256"]
    for recipe in (motion, bounded):
        recipe["config"].pop("out_dir")
        recipe["config"]["data"].pop("joint_targets")
        assert not recipe["config"]["keep_stats"]
    assert motion == bounded
    audit = read(labels / "label_audit.json")
    assert audit["episodes"] == 80 and audit["max_timestamp_error_s"] < 1e-6
    overall, *phases = audit["rows"]
    assert overall["phase"] == "all" and sum(r["frames"] for r in phases) == overall["frames"]
    for key in ("motion_deg", "bounded_deg"):
        mean = sum(r[key] * r["frames"] for r in phases) / overall["frames"]
        assert abs(mean - overall[key]) < 1e-7
    return audit["rows"]


def group(folder, task, model, condition, start, weight):
    v2 = model == "v2-hybrid"
    report = read(folder / f"{condition}.json")
    assert report["task"] == task and report["condition"] == condition
    assert report["checkpoint" if v2 else "sha256"] == weight
    assert report["episodes"] == len(report["per_episode"]) == 50
    assert report["seeds"] == (list(range(start, start+50)) if v2 else [start, start+49])
    if v2:
        assert report["mode"] == "hybrid" and report["hz"] == 30 and report["seconds"] == 45
    else:
        assert report["n_exec"] == 2 and report["mode"] == "raw" and report["device"] == "cpu"
        assert report["method"] == model
    path = folder / condition if v2 else folder / "episodes" / condition
    assert all(report[k] == v for k, v in read(path / "recipe.json").items())
    assert len(list(path.glob("[0-9]*.json"))) == 50
    records = []
    for seed, r in enumerate(report["per_episode"], start):
        assert r["seed"] == seed and read(path / f"{seed}.json") == r
        if v2:
            assert r["task"] == task and r["condition"] == condition
            expected = r["success"] and not r["arm_contact"] and (task != "sort" or r["min_hull_mm"] >= 10)
            assert r["passed"] == expected
            if "policy_stop" not in r:
                assert 0 < r["frames"] <= 45 * 30 and 0 <= r["bc_stats"]["assisted"] <= r["frames"]
        else:
            assert r["steps"] > 0 and (r["success"] or r["timeout"])
        objects = r.get("objects", {})
        row = dict(task=task, model=model, condition=condition, seed=seed,
                   success=int(r["success"]), passed=int(r["passed"]) if v2 else None,
                   contact=int(r["arm_contact"]) if "arm_contact" in r else None,
                   timeout=int(r["timeout"]) if "timeout" in r else None,
                   steps=r.get("frames" if v2 else "steps"), hz=30 if v2 else 20,
                   min_hull_mm=r.get("min_hull_mm"), clipped_steps=r.get("clipped_steps"),
                   policy_ms_p95=r.get("policy_ms_p95"), policy_ms_max=r.get("policy_ms_max"),
                   reset_resamples=r.get("reset_resamples"),
                   stop=r.get("policy_stop"), assisted=r.get("bc_stats", {}).get("assisted"))
        for color in ("red", "green"):
            for attr in ("touch", "grasp", "lift"):
                row[f"{color}_{attr}"] = int(objects[color][attr]) if color in objects else None
        records.append(row)
    successes = sum(r["success"] for r in records)
    contacts = sum(r["contact"] == 1 for r in records)
    passed = sum(r["passed"] for r in records) if v2 else None
    assert report["successes"] == successes
    if v2:
        assert report["passed"] == passed
        assert report["stops"] == sum("policy_stop" in r for r in report["per_episode"])
    else:
        assert report["contact_episodes"] == contacts
        assert report["successes_without_arm_contact"] == sum(r["success"] and not r["contact"] for r in records)
    distances = [r["min_hull_mm"] for r in records if r["min_hull_mm"] is not None]
    summary = dict(task=task, model=model, condition=condition, seed_start=start,
                   episodes=len(records), successes=successes, console_passed=passed,
                   successes_without_contact=sum(r["success"] and r["contact"] == 0 for r in records),
                   contacts=contacts, missing_contact=sum(r["contact"] is None for r in records),
                   timeouts=sum(r["timeout"] for r in records) if not v2 else None,
                   min_hull_mm=min(distances, default=None), below_10_mm=sum(d < 10 for d in distances) if distances else None,
                   stops=report.get("stops"),
                   assisted=sum(r["assisted"] or 0 for r in records) if v2 else None,
                   assisted_episodes=sum(bool(r["assisted"]) for r in records) if v2 else None,
                   reset_resamples=sum(r["reset_resamples"] or 0 for r in records) if v2 else None,
                   max_simulated_s=max((r["steps"] / r["hz"] for r in records if r["steps"]), default=None),
                   sha256=weight)
    return summary, records


def verify(records):
    if not __debug__:
        raise RuntimeError("Run without python -O to enable verification")
    results = records / "results"
    with (ROOT / "results/track1-round1/checkpoints.csv").open() as f:
        released = {}
        for row in csv.DictReader(f):
            if row["published_file"]:
                assert sha(ROOT / row["published_file"]) == row["published_sha256"]
                released[row["task"], row["model"]] = row["published_sha256"]
    env = read(SUMMARY / "environment.json")
    assert env["dataset_sha256"] == DATASET
    for name, digest in env["scripts"].items():
        assert sha(ROOT / "exp/mortis" / name) == digest, name
    codes = {read(p)["code"] for p in records.rglob("recipe.json")}
    assert codes == {env["code"]}
    training_rows, groups, episodes, losses = [], [], [], []

    def add(*args):
        summary, rows = group(*args)
        groups.append(summary)
        episodes.extend(rows)

    add(results / "sort-hard-120000", "sort", "mixed144", "hard_perturb", 120000,
        released["sort", "mixed144"])
    parent = released["stack", "dagger2"]
    labels = results / "stack-labels"
    add(labels / "parent", "stack", "parent", "nominal", 121000, parent)
    for model in ("motion", "bounded"):
        rec = training(labels / model, "stack", model, parent, losses)
        assert rec["steps"] == 1950 and rec["target"] == model
        training_rows.append(rec)
        add(labels / model, "stack", model, "nominal", 121000, rec["sha256"])

    for task in TASKS:
        root = results / "real-start-v1" / task
        weights = {}
        for model, source in zip(MODELS, (None, "servo144", "dagger1", "dagger2", "dagger2")):
            rec = training(root / model, task, model, weights.get(source), losses)
            weights[model] = rec["sha256"]
            training_rows.append(rec)
            if model != "dagger1":
                for condition in CONDITIONS:
                    add(root / model, task, model, condition, 101000, weights[model])
        for condition in ("none", "real"):
            add(root / "v2-hybrid", task, "v2-hybrid", condition, 101000, weights["mixed144"])
        if task == "sort":
            add(results / "sort-hard-calibrated-120000", task, "calibrated-mixed144", "hard_perturb",
                120000, weights["mixed144"])
        if task != "stack":
            continue
        for model in CONTROLS:
            rec = training(root / model, task, model, weights["dagger2"], losses)
            assert rec["steps"] == read(root / "finetune144/completed.json")["result"]["steps"]
            training_rows.append(rec)
            for condition in CONDITIONS:
                add(root / model, task, model, condition, 101000, rec["sha256"])
    assert (len(training_rows), len(groups), len(episodes)) == (19, 53, 2650)
    assert len({(r["task"], r["model"], r["condition"], r["seed"]) for r in episodes}) == 2650
    timings = read(results / "timing.json")
    assert len({r["stage"] for r in timings}) == len(timings) == 8
    for r in timings:
        elapsed = datetime.fromisoformat(r["end_utc"]) - datetime.fromisoformat(r["start_utc"])
        assert round(elapsed.total_seconds(), 2) == r["elapsed_s"] > 0
    tables = {"training": training_rows, "metrics": groups, "episodes": episodes, "loss": losses,
              "paired": paired(episodes), "collection": collection(records), "heldout": heldout(results),
              "label_phases": preflight(results, released), "timing": timings}
    for name, rows in tables.items():
        check_table(f"{name}.csv", rows)
    print("Verified 19 training runs and checkpoints, 53 groups, 2650 episodes and 9 tables")


if __name__ == "__main__":
    with zipfile.ZipFile(SUMMARY / "records.zip") as archive:
        verify(zipfile.Path(archive))
