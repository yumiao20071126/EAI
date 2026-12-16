# Track 1 第二批单卡复现

在包含本目录的仓库根目录执行。核心代码基于 `dct@ea233e4`，以下实验使用第一批的 5 份权重以及课程提供的资料。训练和仿真使用 Linux、Python 3.12、NVIDIA EGL 和 CUDA 版 PyTorch。其他依赖见[实验环境](../../results/track1-round2/environment.json)及 [cluster/prepare.sh](../../cluster/prepare.sh) 的软件包清单。闭环成绩全部来自 MuJoCo。

复核现成的[第二批记录](../../results/track1-round2/README.md)只需 Python 3.12 或更高版本和仓库中的文件。在根目录运行 `python -m exp.mortis.verify`，它会比对原始记录、脚本摘要、权重及九张表格。要直接测试已有权重，见[仿真命令](../../checkpoints/track1-round2/README.md)。下文为从数据开始重训的步骤。

## 第一批模型的补充评测

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TRACK1_REQUIRE_GPU_RENDER=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c checkpoints/track1-round1/SHA256SUMS
python -m cluster.rollout sort checkpoints/track1-round1/mixed144/sort/ckpt_last.pt \
  results/sort-hard-120000 --method mixed144 --conditions hard_perturb \
  --start 120000 --count 50 --cpu-policy
```

Sort 使用独立的 50 个强扰动场景。相机由 GPU 渲染，策略在 CPU 子进程运行。每条记录的 `objects` 表示回合内曾经触碰、抓取或抬起，成功仍按环境的最终入框、释放和稳定判据计算。

## 录像预处理与校准

将课程的 `dataset.zip` 放在根目录，V2 脚本放在 `robot_console/scripts/`。保持上面的环境变量。按完整回合留出录像，训练时只用训练划分。

```bash
echo 'a5fdbe5774d60cdd3e1e1791410e44f163126ab122407b45e706768b72ad71b8  dataset.zip' | sha256sum -c -
for task in stack lift sort; do
  base="work/real-start-v1/$task"
  python -m cluster.prepare_real dataset.zip "$task" "$base/real"
  python -m cluster.real_profile dataset.zip "$base/profiles" --tasks "$task"
  python -m cluster.audit_resets "$base/profiles" --tasks "$task" --output "$base/reset_audit.json"
done
```

## Stack 标签对照

```bash
python -m exp.mortis.run stack-labels
```

两组从同一份第一批 Stack `dagger2` 出发，种子 17、批量 64、学习率 0.00008，各更新 1,950 步。手臂标签分别取 20 Hz 序列的下一帧关节位置和同一时间戳的记录指令，两者都经过关节与步幅约束。夹爪始终使用记录指令。两组按各自训练目标重新估计归一化统计，因此与第一批沿用父模型统计的微调实验有差别。比较共同的原始指令误差，以及父模型和两组新模型在标准场景 121000–121049 的配对闭环结果。

运行 `python -m exp.mortis.label_audit` 可回查原录像表格行号、时间戳和预处理后的关节数组，并按共同可达掩码统计五个手臂关节相对当前姿态的目标步幅。按夹爪指令穿过 0.19 rad 的时刻粗分阶段，开合各取跨越前后三帧，其余按顺序记作接近、搬运和退出。若五关节读数和夹爪指令与前帧相同，单列为静止。无法识别单次闭合再张开的录像归入 `ambiguous`。这些阶段用于观察指令差异，物体抓取以仿真回合的接触和抓取记录为准。

## 第二批校准训练

```bash
for task in stack lift sort; do
  python -m exp.mortis.run "$task"
done
```

按 `cluster/final_stage.py` 配方依次训练 `servo144`、`dagger1`、`dagger2`，再由 `dagger2` 分别混训和微调。每项任务有四个独立模型各评测三档扰动，V2 Hybrid 搭配该任务新训练的混训权重评测两档，均用 101000–101049。输出在 `results/real-start-v1`。中断后可用同一命令继续，保留对应的 `work/` 与 `results/`。不同配置请使用独立项目副本。

复核分拣表现时，用新模型重放第一批补充测试的 50 个强扰动场景。

```bash
python -m cluster.rollout sort results/real-start-v1/sort/mixed144/ckpt_last.pt \
  results/sort-hard-calibrated-120000 --method calibrated-mixed144 --conditions hard_perturb \
  --start 120000 --count 50 --cpu-policy
```

## 补充对照

Stack 的第二批 `finetune144` 和父模型均完成后运行 `python -m exp.mortis.matched`。程序读取纯录像微调实际更新次数，给相同父模型的均衡混训设置相同上限。输出 `mixed-matched` 单独记分，三档共 150 局。两组的记录来源、每类样本数量及其在损失中的权重随训练方法变化。

同一前提下运行 `python -m exp.mortis.frozen`。这组使用纯录像微调的原配方，冻结前视和腕部相机的卷积编码器，继续更新视觉特征投影和控制部分。程序逐项核对优化器更新前后的原始参数，沿用仓库的指数移动平均权重做推理。输出 `frozen-encoders`，三档共 150 局。

## 官方 V2 录像检查

将课程录像解压到 `eai/<任务>/videos` 后，在项目根目录运行。这 12 次检查只加载官方适配器、策略和首条动作。每次使用录像和虚拟从臂，闭环成绩取自上面的仿真。

```bash
export TRACK1_CKPT_DIR="$PWD/checkpoints/track1-round1/mixed144"
for mode in ik hybrid; do
  for task in lift stack sort; do
    for units in '' --no-normalized; do
      TRACK1_POLICY="$mode" python robot_console/scripts/robot_console.py dummy_eval.py \
        --simulate --headless --operation check --task "$task" --recordings eai $units
    done
  done
done
```
