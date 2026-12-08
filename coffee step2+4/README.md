# Coffee Step2 + Step3 + Step4 联合切分

此目录包含 Step2、Step3 和 Step4 联合切分的网页、服务端、命令行检测脚本和启动脚本。Step3 检测独立实现在 `step3_detector.py`。Step2/3 边界从 Step2 重新夹取点之后（缺少 Step2 时从 episode 开头）检测右夹爪打开、左右夹爪均打开及双手回撤。Step3/4 边界从 Step4 lift onset（缺少 Step4 时从 episode 末尾）反向寻找双夹爪均打开且右腕横滚持续变化的位置，并将该翻转起点前移 1 秒作为切点。

Step2 取连续 6 帧 command < 6 的第一帧作为打开起点，且此前 2 秒内须有同一帧同时满足 command > 86 和右夹爪 ori_state < 50。重新夹取候选需 command > 6.5 连续 3 帧，且 1 秒内 command 净上升至少 10。候选之后 3 秒内，command > 86 和右夹爪 ori_state < 60 须同时连续满足 0.1 秒（30 Hz 下为 3 帧）。自动重新夹取切点从检测到的闭合起点随机前移 0–40 帧，最早取打开点的下一帧。同一条轨迹重复计算时偏移量一致。若最早“打开 → 重新夹取”候选不足 3 秒，则在后续候选中选择间隔最长的一组。

复核页支持按审核通过、需要重标及垃圾箱分类筛选。垃圾箱中的 episode 会在 Step2 LeRobot 导出时跳过。导出使用保存的 Step2 人工切点，输出到源数据集同级目录，生成的名称以 `_step2_annotated` 结尾。导出前需先保存未提交的切点修改。

## 启动网页

从项目根目录运行：

```sh
bash "coffee step2+4/start_review.sh"
```

网页默认扫描 `data/lerobot_output` 并使用 18818 端口。可以勾选参与联合切分的 Step1、Step2、Step3 和 Step4，默认全部启用。点击“加载切分”或“一键切分”后，`combined_cuts` 只包含所选步骤的方法切点。页面将可点击、拖动的总进度条放在单项切分轨道上方，两者等宽，色块带有阶段编号和描述，中英文阶段说明与帧范围可在页面下方展开查看。阶段3中间切点至 Step3/4 边界标注为拿走杯子，Step3/4 边界之后标注为拆洗手柄。可选择是否将这两段合并，并为萃取阶段选择 30 秒或 15 秒标注。Step4 默认检测最后两次抬起，也可选择只检测最后一次。选择两次时，先检测最后一次抬起，再在该节点之前的轨迹中搜索上一次抬起。可拖动单项切点、输入帧号、调整播放速度并保存人工边界。阶段切点缺失或顺序异常的 episode 会自动标记为“需要人工处理”，侧栏会显示异常条数并可按该标签筛选。完整阶段需要八个检测切点，导出脚本也会拒绝切点不足的 episode。Step2 两个切点可同时留空或按顺序填写，Step3 中间点在 Step3/4 边界之前检测夹杯后的底盘移动起点。

Step1 使用 `cartesian_pose_state` 中左手的实测位置和夹爪状态，不使用 command 或 `original_state`。需先确认闭合后的左手伸出至少 30 mm，再找到至少 2 秒、最大偏差不超过 10 mm 的静止段。静止基准位移超过 30 mm，并且 5 帧内移动至少 10 mm、连续满足 3 帧时，判为快速回退并输出切点。可单独运行 `python "coffee step2+4/step1_detector.py" <LeRobot数据集路径> --output step1_boundaries.json`。快速位移窗口和距离可通过 `--fast-retreat-window-frames` 与 `--fast-retreat-distance-mm` 调整。

可附加 `--port`、`--host`、`--no-browser`、`--datasets-root` 和 `--cache-dir` 参数。通过环境变量 `PYTHON` 指定 Python 解释器。

## 命令行生成切点

```sh
/home/astribot/miniconda3/envs/robot_learning/bin/python "coffee step2+4/segment_step2_step4.py" \
  "data/lerobot_output/<数据集>/lerobot_so3_data_30hz" \
  --output "/tmp/<数据集>_step2_step4_cuts.json"
```

输出 JSON 为每条 episode 分别保存三套检测结果，并按帧排序列出 `combined_cuts`。这份切点清单不生成新的阶段标签。可用 `--limit 5` 先处理前五条 episode，或用 `--max-gap-sec` 调整 Step2 稳定打开段结束后到重新夹取候选之间的最大间隔，默认 8 秒。

Step4 抬起次数可用 `--step4-lifts 1` 或 `--step4-lifts 2`（默认）设置。可用 `--steps 1 3 4` 控制写入 `combined_cuts` 的步骤方法。

网页上的“导出完整阶段 LeRobot”按钮会调用 `export_lerobot_with_stages.py`，按当前是否合并拿杯与拆洗阶段、当前萃取时长选项生成包含完整阶段编号和中英文名称的数据集。也可通过命令行运行该脚本。默认将两个阶段合并，萃取时长标为 30 秒。传入 `--separate-cup-and-handle` 可拆分阶段，`--extraction-duration 15` 可标注 15 秒萃取。例如：

```bash
python export_lerobot_with_stages.py \
  --source /path/to/lerobot_so3_data_30hz \
  --detections /path/to/combined_cuts_step1_state_v6_step2_grasp_v7_steps_1_2_3_4_step4_2.json \
  --state-dir /path/to/review_state \
  --output /path/to/coffee_stages_export
```
