# GPU 环境与验证

视觉 IK 的部署包只需要 NumPy 和 OpenCV。以下流程用于验证后续视觉策略训练与 Linux 渲染环境。单卡检查不会写训练数据或模型，不会操作任何机械臂。

## 项目目录与隔离

- 使用指定的 `ssh llm` 登录，项目检查副本为 `~/projects/eai-track1/ik-131a0fa`。只含验证所需的项目源码、仿真资源、控制台 Python 脚本和测试，不含整个 Git 仓库、演示录像或其他作业。
- 独立环境为 `~/.venvs/eai-track1`。复用公共 `llmenv` 的 Python 3.12 和 PyTorch，新增包装在个人环境内。按本次下载抽测的结果，安装脚本先用中科大镜像，无法安装时用清华。只对当前安装命令生效。
- 登录节点只做安装、编辑和作业提交。后续持久化训练结果放在个人 `~/storage/eai-track1/` 下独立的实验目录，新实验不要写回期中结果。

## 如何检查

初次部署新副本时，在项目目录运行 `bash cluster/prepare.sh`。已配好的环境无需重复安装。若从完整仓库重新准备，需保留 `track1_reference_scripts/assets/SO101/so101.urdf`、`so101sim/assets/`、`exp/confirm_eval/tools/armprox.py`，并将官方 `track1_robot_console/` 解压在项目根目录。无需录像文件。

```bash
cd ~/projects/eai-track1/ik-131a0fa
squeue -u "$USER" -n eai-ik-check
# 仅在没有待运行的检查且需要重测时提交
sbatch cluster/probe.sbatch
```

[作业脚本](../cluster/probe.sbatch) 在 dev 分区申请单卡、4 CPU、12 GiB 内存，作业开始后最多运行 5 分钟。依次执行接口测试、[CUDA 检查程序](../cluster/probe.py)、开发种子 41 的三个扰动任务闭环。CUDA 检查使用和第二轮模型同结构的双视角和三视角网络，以随机输入验证前向及反向，记录 CUDA 设备、可用显存、分配峰值与输出维度。没有 CUDA 会报错，不会自动转到 CPU。

查看 `eai-ik-check-<作业号>.log` 和 `sacct -j <作业号>`。以退出码 0、完整三项结果和日志最后的 `EAI_PROBE_OK` 为通过依据。单卡检查无法代表正式训练的速度、显存峰值或成功率。正式训练应使用 gpu 分区和 normal QoS。
