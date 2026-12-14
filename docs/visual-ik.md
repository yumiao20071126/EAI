# Track 1 · SO-101 视觉 IK 与混合策略部署

把压缩包整体解压，控制台选择 **track1_visual_ik/dummy_eval.py**。保留同级目录和 URDF。两种策略都只接收 RGB、任务提示和关节位置，返回目标关节位置。默认视觉 IK 只依赖 NumPy 和 OpenCV，无需权重或 CUDA。

**状态**　已验证课程控制台的录像和虚拟从臂模式，并做了 MuJoCo 闭环检查。没有连接真实机械臂。配置来自课程演示数据，需在实际机器上核对左右标定、腕部画面方向、夹爪读数和现场限时。

## 策略选择

默认 `TRACK1_POLICY=ik`。可选 `hybrid` 由视觉 IK 决定阶段、抓取与放置时机，BC 仅在方向一致且目标接近时微调正在运动的关节。每个关节每个关键帧的修正最多 0.65°。请单列混合策略的成绩。

混合模式额外需要 PyTorch（本地验证为 2.8，使用 CPU）和对应任务的可信权重。按 `weights/lift/ckpt_last.pt`、`weights/stack/ckpt_last.pt`、`weights/sort/ckpt_last.pt` 放置，权重不随部署包分发。缺少文件、任务元数据冲突或相机顺序错误时，检查会报错。下面的命令在第一节设置好路径后运行。

```bash
TRACK1_POLICY=hybrid TRACK1_CKPT_DIR="$PWD/weights" \
  python "$CONSOLE" "$POLICY" --headless --simulate --recordings "$PWD/eai" --task stack --operation check
```

同样的两个环境变量也适用于仓库中的 `python -m sim2real.validate`。切换模式后重新启动控制台并先做预检。

## v2 变更（12 月 14 日）

新版压缩包解压后控制台文件夹叫 `robot_console`，三个任务均限时 45 秒。默认勾选 **Normalized**，前五关节输入和输出为 [−100, 100]，夹爪仍为百分比。策略内部先按对应臂的比例还原角度，再做关节标定和 IK，输出反向换算，不对夹爪做第二次转换。旧版或 v2 的 `--no-normalized` 走原度数接口。

- **Stack 和 Sort** 保持 Normalized，控制台在检查及运行时传入各台从臂的真实比例。
- **Lift** 当前 v2 只通知策略进入归一化模式，没有传入右臂比例。录像模式自动读取 v2 的模拟量程。现场可把 `TRACK1_LIFT_CALIBRATION` 指向与当前 Right calibration ID 一致的右臂校准 JSON 以使用归一化模式。拿不到该文件时，Lift 单独取消勾选 Normalized 或传 `--no-normalized`。缺少比例时策略会明确报错，不拿示范系数冒充现场标定。
- 不使用旧版 ZIP 的纯度数策略接收 v2 默认数据。课程演示转训练样本的预处理不受控制台开关影响。

## 一、只用录像验证

使用 Python 3.12。下例假定解压后的策略目录、官方控制台目录和数据目录 `eai/` 并列。控制台自带一条 Lift 录像，使用另外两项时解压课程 `dataset.zip`。仅使用控制台自带 Lift 时省略 `--recordings`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r robot_console/requirements.txt -r track1_visual_ik/sim2real/requirements.txt
POLICY="$PWD/track1_visual_ik/dummy_eval.py"
CONSOLE="$PWD/robot_console/scripts/robot_console.py"
for task in lift stack sort; do
  python "$CONSOLE" "$POLICY" --headless --simulate --recordings "$PWD/eai" --task "$task" --operation check
done
python "$CONSOLE" "$POLICY" --headless --simulate --recordings "$PWD/eai" --task sort --operation run
```

`check` 加载策略并检查第一个动作。首动作保持当前位置。录像模式的相机画面与策略输出无因果关系，虚拟夹爪没有夹持阻力，运行时可能出现重新抓取。Lift 在旧控制台会持续循环，用 Ctrl+C 停止。已有可用的现场 LeRobot 环境时，先确认 `cv2.undistortPointsIter` 存在，避免在共享环境上直接升级包。

## 二、现场预检和执行

1. 在助教提供的 Linux 环境使用课程控制台，确认最新版任务限时。12 月 9 日旧版为 Stack 13 秒、Sort 12 秒，优先选用 45 秒新版。按 30 Hz 仿真回放，串行 Sort 约 26–29 秒。不要通过加快真机动作来弥补旧限时。
2. 按上述任务选择单位，关节顺序为肩水平、肩俯仰、肘、腕俯仰、腕旋转，最后是夹爪百分比。检查桌面物品、支撑、停止方式及两台从臂的实际标定 ID，禁止把示例 JSON 直接写入机器。单臂只选右臂，双臂向量始终左臂在前。
3. 打开下列预览，选对摄像头和从臂后执行 **Check**。预览策略只返回位置保持指令。预览不会禁用控制台自身的 Reset、Release 等操作。初始姿态不符时按现场流程处理。核对终端打印的胶带拟合、方块坐标与实物。若夹爪读数、左右位置、腕部朝向或单位不符，先停止并调整配置。
4. 使用现场核对过的配置，退出预览进程。确认工作区清空且操作员能立即停止后，再开启正常模式。顺序建议 Lift、Stack、Sort。先 Check，再按现场规定决定何时 Run。每次变更配置后再次 Check。桌面 Esc 或无界面 Ctrl+C 停止继续发指令，已发出的动作可能完成，设备可能维持力矩。支撑好臂再由现场人员按要求释放。

```bash
# 使用上面定义的 POLICY 和 CONSOLE，现场须切换到实验室的 LeRobot 环境
TRACK1_IK_PREVIEW=1 python "$CONSOLE" "$POLICY"
# 预检通过后启动正常 GUI。启动 GUI 本身不等于按下 Run
python "$CONSOLE" "$POLICY"
# 无右臂校准文件时，仅 Lift 可采用以下度数模式启动
python "$CONSOLE" "$POLICY" --no-normalized
```

### 标定和故障排查

- 默认 `sim2real/calibration.json`，或将编辑后的副本路径设为环境变量 `TRACK1_IK_CONFIG`。每个任务读一次配置，reset 后重读。实际台架变动时要重新核对。仿真 HOME 与控制台各任务起点不同，不应把起点差直接当零偏。
- 前视相机输入为有畸变的 480×640 RGB。台面坐标 x 朝机械臂前方，y 向机械臂的左边。固定相机置于上方，机器人应在画面上沿。右臂的红块目标在画面左侧，左臂的绿块目标在画面右侧。自动配准识别中间框四条胶带并估算平移、平面旋转和高度。启动后持续找不到胶带或方块会原地保持，需要检查画面、光照和重置。仅在已经核准名义外参的情况下才考虑关闭 `auto_register`。
- `urdf_offset_deg` 用于前五关节，仿真角度等于控制台角度加该偏移，再转为弧度。输出取逆映射。夹爪 `gripper_pct` 三点依次为夹紧指令、实际夹住 3 cm 方块的反馈、张开指令，分别映射到 −0.15、0.19、0.90 rad。左右夹爪独立，必须严格递增。默认参数是示范估计值，夹持检测依赖实际读数。
- 实际录像腕部目标的水平运动与 URDF 预测相反，默认左右各旋转 180°。现场若画面已经对齐，改对应的 `rotate_wrist_180`。可在相机坐标下微调 `wrist_rpy_deg`、`wrist_shift_mm`，在世界坐标下改 `base_shift_mm`。前视图不要旋转。
- 单臂 `wrist` 映射到右腕。Lift 与 Stack 由 prompt 区分。控制台每次得到一个与当前输入单位一致的 6 维或 12 维绝对目标，按 30 次回调每秒对原 20 Hz 轨迹做插值。慢回调不会跳过中间目标。单次下发增量限制为 3 度或 3 个百分点。跟踪误差过大时暂停推进，持续异常则中止并要求重置。部分 IK 计算可能超过单帧预算，实际动作耗时会更长。
- Sort 依次停靠两臂、右臂取放并退出、重新定位绿色方块、左臂取放。检查实测停靠角度与两臂若干关键点的间距。这些检查不能替代完整碰撞检测。若手臂接近、相机错位、轨迹异常或夹爪未放开，应立即停止。

## 三、仓库内复现

以下命令在源码仓库根目录执行，部署包不含仿真器和测试依赖。将 `--console` 指向课程压缩包的解压目录。macOS 需要可用的 CGL 图形会话，Linux 使用 EGL。不要把 sim 的 `real` 扰动记作真机成绩。

```bash
python -m pip install -r sim2real/requirements.txt av pyarrow scipy gymnasium mujoco==4.0.1 pytest 'torch>=2.6'
python -m pytest -q tests
python -m sim2real.audit_demos ../dataset.zip
python -m sim2real.validate --console ../robot_console --seeds 37 38 39
python -m sim2real.validate --console ../robot_console --seeds 37 38 39 --condition real
python -m sim2real.bundle
```

验证器以原始 PolicyFileAdapter 加载策略，从控制台初始关节位置开始，仿真按 30 Hz 送观测，独立记录裁剪、步长、双臂是否同时受令和凸包间距。它模拟倒置的腕部摄像头，并用同一套标定在控制台单位和仿真单位间往返，测试接口一致性。实体电机零点、时延、相机安装误差与真实夹持仍需现场核对。默认 45 秒是本地测试预算，不会修改官方控制台。

真实示范审计使用每条演示的首帧和首次稳定夹持事件。示范中的从臂状态步长符合课程标定量程归一化，前五维按各电机量程还原为度，现场 degree 模式无需该转换。依据见 LeRobot 0.7.0 的 [从臂配置](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/robots/so_follower/config_so_follower.py)、[电机配置](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/robots/so_follower/so_follower.py) 和 [坐标换算](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/motors/motors_bus.py)。以回合编号被 5 整除的轨迹为留出组，拟合夹持时的正运动学中心与首帧方块位置之间的差异。方块可能在抓取中移动，残差仅用于估计初始偏移，不能当作实际定位精度。
