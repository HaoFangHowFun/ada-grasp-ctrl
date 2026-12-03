# 三相机抓取与放置失败诊断

记录日期：2026-11-29。下文运行时间为 America/Los_Angeles 本地时间。

本文汇总本次排查时读取的运行记录和离线复现结果，是历史诊断记录，不是执行规范。后续运行或代码修改可能改变行为。

## 结论

网络推理不是这些运行的主要瓶颈。前三次推理子进程约 3 秒，最新一次约 3.53 秒。

- 18:05:34：没有候选通过完整端点筛选；能通过抓取检查的分支在放置端点 IK 检查中被拒绝。
- 19:11:51、19:16:47：抓取与放置端点筛选通过，但接近路径的终点发生禁止碰撞，RRT 在搜索前返回 `invalid_goal`。
- 19:25:47：抓取端点筛选本身失败，尚未进入放置端点检查和 RRT 路径规划。

本文中的“穿透”指保存的机器人姿态与物体碰撞模型之间的几何重叠，不是实机已经执行的物理穿透。这些被检查的尝试均未产生可执行的完整抓取与放置方案。

## 运行配置

工作目录：`/home/hao-fang/hugs-workspace/ada-grasp-ctrl`。

用户执行的命令如下，保留用于追溯；本文诊断没有重新执行该硬件命令。

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  PYTHONPATH=src MUJOCO_GL=egl \
  ROS_DOMAIN_ID=87 \
  FASTDDS_BUILTIN_TRANSPORTS=UDPv4 \
  FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/output/hardware/ego_pick_place_20261129_160456/camera_udp.xml" \
  .conda/bin/python -m ada_grasp_ctrl.pipeline.dual_runner \
  --config output/cube_alignment_20261129_171950/pipeline_config.yaml \
  --output-root "output/hardware/three_camera_grasp_$(date +%Y%m%d_%H%M%S)" \
  --environment hardware \
  --ros-domain-id 87 \
  --multi-camera \
  --selector hierarchical \
  --grasp-model native_multimode \
  --placement-aware \
  --placement-planner rrt_connect \
  --placement-execute
```

## 各次运行结果

运行目录均位于 `output/hardware/`，前缀为 `three_camera_grasp_20261129_`。

| 目录时间后缀 | 目标版本 | 推理子进程耗时 | 确认目标至筛选报告写出 | 结果 |
| --- | --- | ---: | ---: | --- |
| `180534` | `0033`、`0058` | 3.00 秒 | 9.76、6.49 秒 | `NO_FEASIBLE_GRASP`；部分分支通过抓取后，放置端点 IK 被拒绝 |
| `191151` | `0001`、`0013` | 3.01 秒 | 12.93、10.01 秒 | 2 个候选通过端点筛选；选中 `both_full:c0440`，接近终点碰撞 |
| `191647` | `0001` | 3.01 秒 | 9.16 秒 | 1 个候选通过端点筛选；选中 `both_full:c0413`，接近终点碰撞 |
| `192547` | `0026` | 3.53 秒 | 56.38 秒 | 10 个双手候选全部在抓取端点筛选中被拒绝 |

“确认目标至筛选报告写出”依据文件修改时间计算，包含首次推理、筛选和报告写入等开销，不是独立的 IK 精确计时。

## 19:11、19:16：接近路径为何失败

流程为：模型生成候选 → 检查抓取、预抓取、挤压及放置端点 → 选出候选 → 规划接近路径。

筛选器检查 `pregrasp` 时，机械臂和手指都使用模型预测的预抓取姿态。接近路径构造终点时，却只替换机械臂关节，手指保留采集时的姿态。因此，腕部到达预抓取位置时，手指可能已经深入物体碰撞模型。

此外，两个阶段的碰撞规则不同：预抓取筛选允许特定活动手部接触在 10 mm 范围内穿透；`approach` 使用严格的物体碰撞规则。即使手型一致，也不能直接认为通过预抓取筛选的姿态就是合法的接近终点。

使用两次运行保存的机器人快照、点云和候选进行离线静态碰撞复现，结果如下：

| 检查状态 | 19:11:51 | 19:16:47 |
| --- | ---: | ---: |
| 初始状态的禁止碰撞数 | 0 | 0 |
| 只移动机械臂后的接近终点：禁止碰撞数 | 32 | 26 |
| 上述终点最大穿透 | 54.249 mm | 59.110 mm |
| 完整预抓取姿态按严格接近规则检查：最大穿透 | 3.286 mm | 9.941 mm |
| 完整预抓取姿态按预抓取规则检查：禁止碰撞数 | 0 | 0 |

失败日志记录 `approach: invalid_goal`、`iterations: 0`，RRT 调用约 0.003 秒即返回。增加搜索时间无法修复一个已经被判定碰撞的目标状态。

当时的完整路径规划只尝试选中的候选；失败信息明确包含 `no fallback or candidate retry`。因此，19:11 那次虽然有两个候选通过端点筛选，路径失败后也没有继续尝试第二个候选。

## 19:25：最大穿透具体发生在哪个阶段

最新检查的运行是 `three_camera_grasp_20261129_192547`，目标版本为 `target_0026`。19:26:43 确认目标，19:27:39 写出筛选结果 `NO_FEASIBLE_GRASP`。

这次最大穿透发生在 **`pregrasp` 预抓取端点的静态碰撞检查**，不是 `approach` 路径搜索，也不是执行中的闭手或挤压阶段。

| 候选 | 阶段 | 穿透最大的机器人部件 | 最大穿透 | 结果 |
| --- | --- | --- | ---: | --- |
| `both_full:c0413` | `pregrasp` | 右手食指近节 `right_index_PP` | 29.84 mm | 超过预抓取允许的 10 mm，拒绝 |
| `both_full:c0440` | `pregrasp` | 右手拇指软垫 `right_thumb_elastomer` | 38.41 mm | 超过预抓取允许的 10 mm，拒绝 |

筛选器将机械臂和手指同时设置为模型预测的预抓取姿态后计算上述碰撞。该过程不发送机器人运动命令。

本次 10 个候选各记录 36 个左右臂初值组合，总计 360 条分支尝试记录：

| 拒绝原因 | 记录数 |
| --- | ---: |
| 左臂 IK 不满足误差要求 | 252 |
| 右臂 IK 不满足误差要求 | 24 |
| 抓取姿态碰撞 | 59 |
| 预抓取姿态碰撞 | 25 |

其中 210 条记录复用了已经确认的左臂 IK 拒绝结果，不能把 360 条记录解读为 360 次完整、独立的求解。抓取阶段的禁止碰撞涉及机械臂与桌面，预抓取阶段的禁止碰撞涉及手与物体。

没有分支完成抓取端点检查，所以没有进入放置端点检查。仅修改放置目标位置，不能直接修复这些源物体处的抓取姿态问题。

## 为什么没有单手回退

用户 YAML 配置了 `right_full → left_full` 的优先级及支持模式，但 `native_multimode` 路径会用网络模式评分重新构造选择器配置，覆盖这部分设置。

四次运行实际都只有 `both_full` 被列入 `ranked_available_modes`，各生成 10 个双手候选。模型使用的可用性阈值为 0.9；四次 `right_full` 分数分别约为 0.095、0.609、0.024、0.149，均未达到阈值。

因此，配置文件里的单手排序并未使这些运行实际产生单手回退候选。这里也没有通过降低阈值或更换模式进行修复验证。

## 如何理解等待时间和界面状态

- 神经网络推理子进程均在约 3–3.5 秒完成。
- 最新一次耗时集中在推理后的候选可行性筛选；从确认到筛选报告写出约 56 秒。但没有独立 profiler 数据，尚不能把变慢精确归因于某个 IK 调用或线程配置。
- 19:16 那次另有约 65 秒人工 ROI 选择时间，不属于推理计算。
- `pipeline_status.json` 可停留在最后一个子进程的 `inference_native: completed`，并不代表整个流水线仍在推理。
- 应结合 `run_report.json`、目标目录的 `hierarchical_selection.json` 和 `failure.json` 判断当前阶段。进程继续运行可能只是维持交互界面。

## 已验证范围与下一步

已验证：日志中的阶段与耗时、实际候选模式、最新一次的分支拒绝原因，以及前两次接近终点碰撞的离线复现。此次排查没有修改规划代码、放宽碰撞阈值或发送硬件运动命令。

尚未确定：最新一次候选穿透的更上游原因，究竟是预测姿态质量、融合点云几何、标定误差或其组合。碰撞检查使用观测点云构造的凸包，不能仅凭穿透数值认定真实物体或标定存在某一种错误。

建议后续依次处理：

1. 核对融合物体点云、凸包、桌面及机器人坐标关系，并叠加显示被拒绝的预抓取姿态。
2. 让候选检查覆盖真实接近终点的手型与碰撞规则，规划经过检查的手型调整及接近过程。
3. 路径失败后继续检查其他候选，并明确是否需要单手模式参与回退。
4. 分别记录 IK、碰撞筛选及路径规划耗时，让界面明确显示失败或等待编辑状态。

以上是建议，不是已经完成的修复；不建议通过直接放宽穿透容限掩盖当前几何问题。

## 证据位置

以下链接相对于本文所在目录：

- [18:05 目标 0033 筛选报告](../../output/hardware/three_camera_grasp_20261129_180534/placement/target_0033/hierarchical_selection.json)
- [19:11 接近路径失败日志](../../output/hardware/three_camera_grasp_20261129_191151/placement/target_0001/failure.json)
- [19:16 接近路径失败日志](../../output/hardware/three_camera_grasp_20261129_191647/placement/target_0001/failure.json)
- [19:25 目标 0026 筛选报告](../../output/hardware/three_camera_grasp_20261129_192547/placement/target_0026/hierarchical_selection.json)
- [19:25 推理报告](../../output/hardware/three_camera_grasp_20261129_192547/inference_native/run_report.json)
- [19:25 流水线阶段计时](../../output/hardware/three_camera_grasp_20261129_192547/timings.jsonl)
- [接近终点构造及路径失败处理](../../src/ada_grasp_ctrl/pipeline/nominal_placement.py)
- [阶段碰撞策略](../../src/ada_grasp_ctrl/motion_planning/placement_collision.py)
- [双手候选与 IK 分支筛选](../../src/ada_grasp_ctrl/grasp_selection/multi_arm.py)
- [native 模式覆盖选择器配置](../../src/ada_grasp_ctrl/pipeline/dual_selection.py)
- [native 模型可用性及候选生成](../../src/ada_grasp_ctrl/experiments/native_multimode_grasp.py)

运行产物位于本地 `output/`；若分享本文，需同时保留对应日志。源码在排查期间存在其他未提交修改，本文不把当前工作区视为不可变的历史版本。
