# EAI

Track 1 · 双臂 SO-101

## 第一批结果与模型（2026-12-15，含 Sort 补跑）

[查看两张成绩表与模型建议](results/track1-round1/README.md) · [下载 5 份推荐权重](checkpoints/track1-round1/README.md) · [逐回合记录](results/track1-round1/episodes.csv)

独立策略优先选 Lift、Stack 的 `dagger2` 和 Sort 的 `mixed144`。V2 Hybrid 三项均用 `mixed144`，备用视觉 IK 无需权重。两种控制模式各通过 300/300 次**虚拟控制台仿真**，实体机械臂尚待验证。

## 第二批校准实验（2026-12-16）

[实验结果与对照图](results/track1-round2/README.md) · [19 份实验权重](checkpoints/track1-round2/README.md) · [2,650 局记录](results/track1-round2/episodes.csv) · [复现步骤](exp/mortis/README.md)

用课程录像校准仿真起点后，两批 Hybrid 在虚拟控制台都通过 300/300 局。独立分拣模型在另 50 个强扰动场景中，第一批成功 17 次，第二批成功 3 次。现场联调继续选第一批。堆叠实验固定更新 1,950 步，纯录像微调完成 0/150 次，仿真与录像混训完成 79/150 次。

## 实验与部署资料

- [零分诊断与微调对照](docs/zero-score-analysis.md) · [Sort 修复和补跑说明](docs/sort-repair.md)
- [真实演示校准的仿真数据](docs/calibrated-data.md) · 生成训练样本、核验起点与运行独立对照。
- [dct 修复与验证结果](docs/dct-fixes.md) · BC 训练、仿真数据、评测与控制台入口。
- [视觉 IK 部署和现场预检](docs/visual-ik.md) · 控制台选择根目录 `dummy_eval.py`，用 `python -m sim2real.bundle` 生成便携包。
- [真实演示与闭环验证记录](docs/ik-validation.md) · 区分录像检查、MuJoCo 成功判据和真机测试。
- [期中成果及后续实验计划](docs/track1-sim2real-plan.md) · 包含 checkpoint 路径与哈希。
- [期中阶段的第二轮实验结论](results/ROUND2_CONCLUSIONS.md)
- [集群环境与单卡验证](docs/cluster.md)
- [三任务训练参数、作业号和输出路径](docs/training.md)
