"""Render the Stack parent and three equal-update comparisons."""
import csv

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from exp.mortis.verify import CONDITIONS, SUMMARY


def stack_rows(name):
    with (SUMMARY / name).open() as fp:
        return [r for r in csv.DictReader(fp) if r["task"] == "stack" and r["model"] in models]


for candidate in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei"):
    if candidate in font_manager.get_font_names():
        mpl.rcParams["font.family"] = candidate
        break
else:
    raise RuntimeError("Install a Simplified Chinese font, e.g. Noto Sans CJK SC")

models = ("dagger2", "finetune144", "frozen-encoders", "mixed-matched")
labels = ("原模型", "仅用录像微调", "仅用录像并冻结视觉卷积层", "仿真与录像混训")
colors = ("#697889", "#b54a26", "#7353a1", "#006f66")
training = {r["model"]: r for r in stack_rows("training.csv")}
scores = {r["model"]: r for r in stack_rows("heldout.csv")}
counts = {(r["model"], r["condition"]): int(r["successes"]) for r in stack_rows("metrics.csv")}
for name in models[1:]:
    assert training[name]["parent_sha256"] == training["dagger2"]["sha256"]
    assert int(training[name]["steps"]) == 1950
assert all(int(r["replayed"]) == 14 and int(r["emitted_frames"]) == 2278 for r in scores.values())

ink = "#142f40"
fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 6.6), gridspec_kw={"width_ratios": (1, 1.75)})
fig.subplots_adjust(left=.065, right=.968, bottom=.245, top=.695, wspace=.24)
title = (f"标准场景下，纯录像微调完成 {counts['finetune144', 'nominal']} 次堆叠，"
         f"混训完成 {counts['mixed-matched', 'nominal']} 次")
fig.text(.04, .89, title, color=ink, fontsize=23, weight="bold")
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
           loc="upper left", bbox_to_anchor=(.03, .86), frameon=False, ncol=4,
           fontsize=12, labelcolor=ink, handlelength=1.2, handleheight=.8, columnspacing=1.65)
for ax in (left, right):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor="#3c5262", labelsize=12, pad=7)
    ax.grid(axis="y", color="#d9e1e4", linewidth=.8)
    ax.set_axisbelow(True)
left.set_title("手臂指令平均绝对误差（度）", loc="left", fontsize=14, color=ink, pad=16)
left.set(ylim=(0, 3.6), yticks=range(4), xticks=[1.5], xticklabels=["留出录像"])
right.set_title("MuJoCo 闭环成功次数（每组 50 次）", loc="left", fontsize=14, color=ink, pad=16)
right.set(ylim=(0, 50), yticks=range(0, 51, 10), xticks=range(3),
          xticklabels=["标准场景", "模拟真机误差", "强扰动"])
for idx, (name, color) in enumerate(zip(models, colors)):
    error = float(scores[name]["command_mae_deg"])
    rect = left.bar(idx, error, width=.73, color=color)
    left.bar_label(rect, fmt="%.2f", padding=5, color=color, fontsize=13, weight="bold")
    values = [counts[name, condition] for condition in CONDITIONS]
    bars = right.bar([j + (idx-1.5)*.202 for j in range(3)], values, width=.18, color=color)
    right.bar_label(bars, padding=5, color=color, fontsize=13, weight="bold")
    for bar in bars:
        if bar.get_height() == 0:
            right.plot([bar.get_x(), bar.get_x()+bar.get_width()], [0, 0], color=color, lw=2, clip_on=False)
fig.text(.04, .115, "三组都从第二批 DAgger 模型出发，各更新 1,950 步。每档使用相同的 50 个仿真场景。", fontsize=11, color=ink)
fig.text(.04, .06, "录像误差按可回放的 14 条录像、2,278 帧计算。其余 6 条的起始姿态超出单步可达范围。", fontsize=11, color=ink)
fig.savefig(SUMMARY / "stack-budget.png", dpi=180)
