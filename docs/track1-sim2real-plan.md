# SO-101 期中代码核查与真机计划

> 这是接手时的评估记录。视觉 IK 适配、离线回放和控制台闭环测试的最新状态见 [部署说明](visual-ik.md)。原实验与新接口的控制频率不同，步数须分别统计。

2026-12-14 · 基于 `master@131a0fa` · 开发分支 `dct` · [后续修复与验证](dct-fixes.md)

**建议先把腕部视觉 IK 接上课程控制台，同时向队友取回三项任务的第六轮模型。** 两条路线共用相机、状态、动作和时序适配。若权重来不及到位，视觉 IK 仍可以独立推进。尚未连接真机，本文涉及真实数据的数字均来自离线检查。

## 1. 已有工作与可复用结果

| 模块 | 已有实现 | 还缺什么 |
|---|---|---|
| [仿真环境](../so101sim/env.py) | 三项 Gym 任务、种子、成功判据、相机、扰动、20 Hz 控制。专家读取物体真值做示教 | 两臂之间的物理接触和部署时的防碰撞控制 |
| [视觉控制](../baseline/policy.py) | 前视颜色分割、反投影、腕部二次定位、逆运动学、抓取确认与重试 | 现场标定、单臂格式转换、双臂时序及推理延迟验证 |
| [学习策略](../learn/policy.py) | 分任务训练的多视角 CNN、关节状态、10 步动作预测，第二轮每次执行 2 步 | 完整模型文件、真实演示读取与混训、控制台入口 |
| [第二轮实验](../results/ROUND2_CONCLUSIONS.md) | 新种子复测、两组训练种子、配对检验、Sort 距离复核 | 将第二轮结论写入终稿，补充新实验和真机证据 |

核对了 `results/confirm_*.json` 与 `results/r2_*_confirm.json` 中的 117 组结果，每组 100 个种子，汇总与 [统计表](../exp/audit_r2_protocol/confirm_stats.json) 一致。108 组有逐回合记录，9 组专家结果按失败种子表核对。第二轮确认集为 100100–100199。以下均为**仿真成功数 / 100**，每格按标准、Real 扰动、Hard 扰动排列。

| 方法 | Lift | Stack | Sort | Sort 排除两臂距离 < 1 cm 后 |
|---|---|---|---|---|
| 仅前置相机 IK | 100 / 87 / 41 | 100 / 66 / 17 | 100 / 80 / 21 | 89 / 73 / 20 |
| 腕部视觉 IK | 100 / 100 / 99 | 100 / 99 / 91 | 100 / 96 / 77 | 91 / 88 / 70 |
| 第二轮 BC + DAgger，种子 0 | 100 / 100 / 92 | 99 / 92 / 80 | 90 / 85 / 45 | 90 / 84 / 44 |
| 第二轮 BC + DAgger，种子 1 | 100 / 100 / 96 | 100 / 93 / 73 | 90 / 93 / 49 | 87 / 91 / 49 |

原始记录见 [Lift](../results/r2_lift_confirm.json)、[Stack](../results/r2_stack_confirm.json)、[Sort](../results/r2_sort_confirm.json)、[基线距离记录](../results/confirm_sort_collisions.json) 和 [第二轮距离记录](../exp/r2_sort/confirm_sort_collisions_r2.json)。1 cm 是团队事后统计口径，不能用来保证真机无碰撞。腕部 IK 在 Sort 的 Real 扰动下有 8 个回合两臂过近，其中 6 个达到团队的穿透判据。

第二轮的 `bc_dagger_v2` 表示第二轮配方，三个任务实际都用 v1 专家。v2 专家减少了抓取朝向标签跳变，未稳定改善学生成绩。Lift、Stack 每次训练为 300 条 DART 示范加 6 轮各 200 条，Sort 为 400 条加 6 轮各 150 条。各任务配方见 [Lift](../exp/r2_lift/RECIPE.md)、[Stack](../exp/r2_stack/RECIPE.md)、[Sort](../exp/r2_sort/RECIPE.md)。不应把学生描述成全面超过腕部 IK。

## 2. 现在要拿的文件与算力

优先拿下表种子 0 的三个完整文件，与 [视频脚本](../demo/make_policy_video.py) 默认路径一致。能拿齐六个最好。右侧为团队留下的 SHA-256 前 16 位，按种子 0、1 排列。

| 任务 | 相对项目根目录的路径 | 哈希前缀 |
|---|---|---|
| Lift | `exp/r2_lift/{s0,s1}/ckpt/iter6/ckpt_last.pt` | `196ccabf9ea38a59` / `edf2f1091a1ac99a` |
| Stack | `exp/r2_stack/{seed0,seed1}/ckpt/iter6/ckpt_last.pt` | `80e9d04a393076ba` / `b93148fb98839d95` |
| Sort | `exp/r2_sort/{seed0,seed1}/ckpt/iter6/ckpt_last.pt` | `c88d2775de975d4b` / `51e46b438c9d8262` |

哈希依据为 [Lift 记录](../exp/r2_lift/NOTES.md)、[Stack 记录](../exp/r2_stack/NOTES.md) 和 Sort 的 [种子 0](../exp/r2_sort/seed0/ckpt_sha256.txt)、[种子 1](../exp/r2_sort/seed1/ckpt_sha256.txt)。仓库 [.gitignore](../.gitignore) 排除了模型与示教文件。需保留完整的 `model_cfg`、EMA 和原始参数、`normalizer`、`policy_defaults`。仅取裸权重会丢失输入输出归一化信息。若需复现纯 BC，另取种子 0 的 `iter0`。模拟训练轨迹已按实验笔记清理，混训需另取备份或重采。

- **无独立 GPU、无权重也能做**。腕部 IK、标定、数据检查、接口回放均可做。MuJoCo 图像渲染仍需要能工作的图形后端。
- **有权重即可先用 CPU 推理**。原实验使用 CUDA 训练、CPU 评测。模型约 99 万或 114 万参数。Mac 上同结构随机权重单线程测试，含 480×640 输入缩放和动作还原，预热 20 次后 100 次调用的 P95 分别约 5.8、5.1、7.2 ms。只说明本机计算开销，不含采集、串口和机械响应。
- **重训或混训建议用一张 CUDA 卡**。现有训练配置的显存预算是每进程 1100 MB，渲染及其他进程另计。原机器每次训练含采集和验证用时约 21–22、30、29–35 分钟。换机器或加分辨率要重新测。先用一张 8 GB 级别的空闲卡试原分辨率和少量并行环境，不必等多卡。现场主机按课程资料是 4070 8 GB，别把现场时间用于训练。

## 3. 部署前的具体工作

### 第一优先级，按组内暂定 12 月 15 日晚联调

1. **统一接口**。在独立的 `dummy_eval.py` 导出 `DummyPolicyConfig`、`DummyPolicy`、`reset()`、`get_actions()`，让 `get_action()` 与其共用实现。两个单臂任务都传入 `single_arm`，按 prompt 区分任务。每次 reset 清空动作队列和阶段状态。控制台按文件加载，资源路径要相对文件定位。
2. **补齐单臂观测**。Lift、Stack 的 `wrist` 映射为 `right_wrist`，把缺失左臂用训练时的静止姿态补齐，验证补值对学习策略的影响。只返回右臂 6 维。Sort 输入前视和左右腕视，返回左 6 维再右 6 维。已复现 [状态解析](../learn/common.py) 对单臂 `right_arm` 和 6 维 `arm` 的报错。
3. **标定和动作**。控制台每臂前五项是度，最后一项是夹爪开度百分比。仿真使用弧度。先核对关节方向、零点、开合端点与实际夹持读数，按双向映射区分状态与指令。仿真 HOME 与控制台各任务的起点不同，不能从两者差值直接推定零偏。学习封装已在 [from_rel](../learn/dataset.py) 还原绝对目标，不要再加一次当前角度。检查指令是否有限、是否越界、相邻步变化及连续被裁剪次数。
4. **相机与节拍**。用桌面胶带角点复核前视外参、畸变和机器人基座，腕部画面单独验。按 [布局](../so101sim/layout.py)，机器人右侧对应前视画面左侧，Sort 正常终态为画面左红右绿。仿真 20 Hz，控制台标称 30 Hz。按实际时间插值或保持目标，避免每个回调直接推进一个 20 Hz 步长。控制台会消费整段动作，禁用整段 10 步开环下发。记录最慢调用与相机帧龄。
5. **Sort 先串行**。现实现会同时运动，或在红块刚被抬起时就启动左臂。先让右臂完成放置并退出共用区，确认退出后左臂重新定位再抓绿块。加入双臂最小距离和超时检查，先测冲突布局，再考虑重叠动作。
6. **核实现场版本**。当前 ZIP 为 Stack 13 秒、Sort 12 秒、Lift 循环等待停止。按 20 Hz 折算，腕部 IK 的 Real 扰动成功样本中有 18/99 个 Stack、89/96 个 Sort 超出对应旧限时。助教说会改到约 45 秒，需确认实际版本、测试时段、回合数和依赖安装方式。录像回放只能验证加载、格式、时序和异常处理。

### 期中计划尚需补齐的实验

- **高分辨率**。学习端有 `--render-full-res` 和 `--eval-full-res`，但第二轮六份配置都关闭了两项。先比较原生 96×128 与 480×640 经相同缩放后的输入，再决定是否提高网络实际输入尺寸。报告吞吐、成功率和延迟。
- **扰动与碰撞**。已有 Hard 测试和部分死区诊断。新增训练分布，独立消融死区、延迟及联合扰动，冻结后用未参与调参的新种子评测。保留原两批测试记录。为 Sort 补充真正的双臂接触建模与控制约束，同时报告原始成功率、距离违规率和校正成功率。
- **250 条真实轨迹**。LeRobot v3 的 Parquet + AV1 视频要按分片、回合和时间戳对齐。先按回合划分训练和验证，再按物理时间从 30 Hz 对齐到 20 Hz。确认动作标签用 `action`，统一相机名、单位、维度和预处理。复查 Sort 第 4、18、29 号轨迹，记录过滤依据。需要混训时可重新生成一批模拟示教，与真实数据按来源分层采样。
- **适配损失**。[数据集](../learn/dataset.py) 读取 `ep_*.npz`，还需 `expert_action` 等字段。真实演示没有仿真物体真值。当前 [训练入口](../learn/train.py) 在加载已有模型时会校验辅助维度，仅把 `aux_weight` 设成零仍可能报错。建议按来源屏蔽真实样本的辅助损失，单臂样本只监督右臂，并检查归一化是否合适。分别保留纯仿真、真实数据微调和混训结果。
- **现场与交付**。组内暂定 12 月 17 日下午，课程资料约 30 分钟。预先在 Linux Python 3.12 验证部署包，现场先核对标定和停止操作，再依次测试三项。按任务和策略记录尝试总数、成功数、用时、失败原因和视频。需补齐文献综述、方法与自定义任务的评分对应关系，可考虑指令指定目标区的 Sort 变体。12 月 30 日展示，2027 年 1 月 6 日前提交报告、源码、配置、权重和复现说明。

## 4. 本次在 Mac 上验证了什么

本地隔离环境为 Python 3.12、MuJoCo 4.0.1、OpenCV 4.11、PyTorch 2.8 CPU。原路径指向队友的 Linux 机器，测试时覆盖 [场景 URDF](../so101sim/scene.py) 和 [基线 URDF](../baseline/kinematics.py)，渲染用 macOS CGL。OpenCV 5.1 缺少此版本基线调用的 `undistortPointsIter`。

| 检查 | 结果 | 能说明什么 |
|---|---|---|
| 仿真专家，标准条件，种子 37、38、39 | 3 个任务共 9/9 成功 | 基本物理和任务逻辑可运行，专家使用真值 |
| 腕部视觉 IK，标准条件，种子 37 | Lift 114、Stack 274、Sort 411 步成功 | 三条 RGB 闭环已跑通，不代表批量成功率 |
| 原始检测器处理全部真实演示首帧 | 找齐所需颜色 49/50、100/100、99/100。所有中心投到仿真预期起始区 43/50、94/100、79/100 | 仅检查前视检测和名义投影，缺少位置真值，不能解释为定位准确率 |
| CPU 小模型 `learn.tests.test_mock` | 采集、BC、保存和加载、一轮 DAgger、评测流程跑通。最后的 mock 评测为 0/4 | 测试只断言流程与形状，不代表训练收敛或原模型性能 |

本机这条 Sort 样例中，腕部 IK 单次决策耗时 P95 约 4.9 ms，最长约 297 ms。少数重规划步骤远超标称 30 Hz 的 33 ms 周期。联调时应单独测最慢调用、图像新鲜度和实际执行频率，不能只看平均推理速度。

在项目根目录执行以下命令可复核视觉 IK 的单种子测试。需要可用的 macOS 图形上下文，Linux 使用可用的 EGL 后端。示例只在进程内覆盖路径，不写入原始结果。

```bash
MUJOCO_GL=cgl PYTHONPATH="$PWD:$PWD/baseline" SO101_URDF="$PWD/track1_reference_scripts/assets/SO101/so101.urdf" .venv/bin/python - <<'PY'
import os
from so101sim import make_env, scene
from calib import calibration_from_layout
from policy import VisualIKPolicy

scene.URDF_PATH = os.environ["SO101_URDF"]
for task in ("lift", "stack", "sort"):
    cams = ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "right_wrist")
    env = make_env(task, image_size=None, cameras=cams)
    try:
        policy = VisualIKPolicy(task, calibration_from_layout())
        obs, _ = env.reset(seed=37)
        for step in range(1, env.max_steps + 1):
            obs, _, done, timeout, info = env.step(policy.get_action(obs)[0])
            if done or timeout:
                break
        print(task, step, info["success"])
    finally:
        env.close()
PY
```
