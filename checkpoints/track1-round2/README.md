# Track 1 第二批实验权重

19 份文件均为本次训练的末轮 `ckpt_last.pt`，共约 156 MB。每个文件保留网络参数、指数移动平均参数、归一化统计、训练配置及推理设置。下表的数字是该阶段的更新次数，点击可打开对应文件。现场联调仍建议用[第一批推荐模型](../track1-round1/README.md)。

| 模型 | 来源 | Lift | Stack | Sort |
|---|---|---:|---:|---:|
| `servo144` | 带扰动的仿真示范 | [4640](servo144/lift/ckpt_last.pt) | [7408](servo144/stack/ckpt_last.pt) | [12000](servo144/sort/ckpt_last.pt) |
| `dagger1` | 第一轮纠偏，中间模型 | [3424](dagger1/lift/ckpt_last.pt) | [5000](dagger1/stack/ckpt_last.pt) | [5000](dagger1/sort/ckpt_last.pt) |
| `dagger2` | 第二轮纠偏 | [5000](dagger2/lift/ckpt_last.pt) | [5000](dagger2/stack/ckpt_last.pt) | [5000](dagger2/sort/ckpt_last.pt) |
| `mixed144` | 仿真与录像混训，供第二批 Hybrid 使用 | [3600](mixed144/lift/ckpt_last.pt) | [5000](mixed144/stack/ckpt_last.pt) | [5000](mixed144/sort/ckpt_last.pt) |
| `finetune144` | 纯录像微调 | [690](finetune144/lift/ckpt_last.pt) | [1950](finetune144/stack/ckpt_last.pt) | [2060](finetune144/sort/ckpt_last.pt) |
| `mixed-matched` | 与纯录像微调等步数的混训 | — | [1950](mixed-matched/stack/ckpt_last.pt) | — |
| `frozen-encoders` | 冻结视觉卷积层的纯录像微调 | — | [1950](frozen-encoders/stack/ckpt_last.pt) | — |
| `motion` | 第一批堆叠模型，下一帧关节位置监督 | — | [1950](motion/stack/ckpt_last.pt) | — |
| `bounded` | 第一批堆叠模型，记录指令监督 | — | [1950](bounded/stack/ckpt_last.pt) | — |

主实验依次训练 `servo144 → dagger1 → dagger2`。混训、纯录像微调和两个等步数对照各自从同任务的第二批 `dagger2` 开始。标签对照 `motion` 与 `bounded` 从第一批 Stack `dagger2` 开始，两者都重算归一化统计。19 份文件的 SHA-256 与原始训练记录一致。[训练清单与父模型摘要](../../results/track1-round2/training.csv)

## 校验与仿真

在仓库根目录执行。第一条在 macOS 和 Linux 上都可用。第二条使用已有的 Track 1 环境运行一个开发场景，CPU 负责推理，渲染方式见[运行环境与复现步骤](../../exp/mortis/README.md)。

```bash
shasum -a 256 -c checkpoints/track1-round2/SHA256SUMS
python -m cluster.rollout stack checkpoints/track1-round2/dagger2/stack/ckpt_last.pt \
  work/round2-check --method dagger2 --conditions nominal --start 41 --count 1 --cpu-policy
```

复核第二批 Hybrid 时将课程 V2 控制台解压到仓库根目录的 `robot_console/`。以下命令用虚拟传感器运行三个任务。

```bash
TRACK1_POLICY=hybrid TRACK1_CKPT_DIR="$PWD/checkpoints/track1-round2/mixed144" \
  python -m sim2real.validate --console robot_console --condition real --seeds 41
```

开发场景仅供检查接口。正式结果使用单独的种子组，详情见[闭环评测及失败分析](../../results/track1-round2/README.md)。
