# Track 1 第一批推荐权重

这 5 份 `ckpt_last.pt` 来自本组在 `llm` 上完成的第一批训练和 Sort 补跑。**单独运行学习模型**与**运行 V2 Hybrid**的选型不同，按下面两列取用。每个文件点开后可用 GitHub 的下载按钮保存。也可直接拉取 `dct` 分支，保留原目录结构。

| 任务 | 独立学习策略 | V2 Hybrid 实际使用 |
|---|---|---|
| Lift | [dagger2 · 4,200 步](dagger2/lift/ckpt_last.pt) | [mixed144 · 3,470 步](mixed144/lift/ckpt_last.pt) |
| Stack | [dagger2 · 5,000 步](dagger2/stack/ckpt_last.pt) | [mixed144 · 5,000 步](mixed144/stack/ckpt_last.pt) |
| Sort | [mixed144 · 5,000 步](mixed144/sort/ckpt_last.pt) | 同左，复用同一份文件 |

这里的步数是当前训练阶段的参数更新次数。每项任务的训练链为 `servo144 → dagger1 → dagger2 → mixed144`。起点 `servo144` 从随机初始化开始，未加载队友的期中权重。`dagger2` 是第一批的第二轮 DAgger 权重。纯视觉 IK 无需外部权重。

## 核验来源

| 任务 | 模型 | 训练作业 | 独立评测作业 | Hybrid 评测作业 | 集群原件 SHA-256 前 12 位 |
|---|---|---|---|---|---|
| Lift | dagger2 | 94125_0 | 94132_0 | — | `cf7a4923f3e3` |
| Stack | dagger2 | 94125_1 | 94132_1 | — | `4d8dd6a153d1` |
| Lift | mixed144 | 94126_0 | 94133_0 | 94136_0 | `3c32a3fa5002` |
| Stack | mixed144 | 94126_1 | 94133_1 | 94136_1 | `77c01ff33d9e` |
| Sort | mixed144 | 101963_2 | 101966_2 | 101968_2 | `710e5377297d` |

训练完成记录、上游模型摘要和评测记录已交叉核对。发布版将 `train_cfg`、`meta` 中的集群绝对路径改为相对路径，保留 EMA 权重、原始网络权重、归一化统计、模型配置和推理默认值。重新保存后文件哈希会变化。发布前已逐张量检查，并用相同观测确认动作输出完全一致。

[训练清单](../../results/track1-round1/checkpoints.csv)列出全部 24 份模型的原始摘要和 5 份发布文件的摘要。其余模型留在实验归档中。核验下载文件时，在仓库根目录运行以下命令。

```bash
shasum -a 256 -c checkpoints/track1-round1/SHA256SUMS
```

## 在仓库中验证

使用已有的 Track 1 Python 环境和助教 V2 的 `robot_console` 目录。下面的检查会在 MuJoCo 中用开发种子 41 运行三个任务，不连接机械臂。按实际位置调整 `--console`。这条命令用于快速检查接口，正式结果使用另外 50 个种子。

```bash
TRACK1_POLICY=hybrid \
TRACK1_CKPT_DIR="$PWD/checkpoints/track1-round1/mixed144" \
python -m sim2real.validate --console ../robot_console --condition real --seeds 41
```

独立模型通过 `LearnedPolicy` 加载。下面的例子只检查 Stack 权重和预期相机顺序。

```python
from learn.policy import LearnedPolicy

policy = LearnedPolicy("checkpoints/track1-round1/dagger2/stack/ckpt_last.pt",
                       task="stack", device="cpu")
print(policy.meta["task"], policy.cameras, policy.n_exec)
```

## 现场使用前

便携部署 ZIP 只包含代码。把整个 `mixed144` 文件夹另行复制到控制台主机，令 `TRACK1_CKPT_DIR` 指向包含 `lift/`、`stack/`、`sort/` 的这一层。使用 `TRACK1_POLICY=hybrid` 选择混合模式，或设为 `ik` 使用纯视觉方案。现场先按[部署说明](../../docs/visual-ik.md)核对相机、夹爪和实际从臂标定。V2 Lift 归一化模式还需提供对应的右臂校准文件。

所有成绩均来自仿真。参见[第一批完整成绩及限制](../../results/track1-round1/README.md)。
