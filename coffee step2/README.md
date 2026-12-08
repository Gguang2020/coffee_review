# coffee step2 摩擦切分与视频复核

## HDF5 批量转换网页

从项目根目录启动批量转换界面，默认调用 `dataset_tools/hdf5_to_lerobot/convert_hdf5_to_lerobot.py`。

```sh
/home/astribot/miniconda3/envs/robot_learning/bin/python dataset_tools/hdf5_to_lerobot/convert_batch.py
```

打开 http://127.0.0.1:18816/ 。浏览到数据目录的上一级，勾选一个或多个含有 `hdf5/` 子目录的任务目录，设置输出根目录后开始转换。网页会按输出数据集名称检查 `meta/info.json`、Parquet 文件和视频数量，并标记已转换、未转换或上次未完成。已转换的数据默认跳过，勾选“重新转换”才会删除并重建同名输出。每个 LeRobot 数据集写入 `<输出根目录>/<数据集名称>/lerobot_so3_data_30hz/`。任务串行执行，页面为每个数据集展示阶段、百分比和当前 episode 编号。默认启用“用上一帧 action 替换当前 state”和“保留原始 state（ori state）”。没有标注 JSON 的数据集会自动使用 `Complete the task` 作为任务提示，也可填写统一的 coarse prompt。网页服务默认使用 robot_learning 环境解释器及本地转换脚本，依赖模块从 robot-learning-framework 仓库加载，可传 `--python`、`--converter` 和 `--repo-root` 覆盖。转换脚本会更新输入 HDF5 中的 prompt 数据集。

勾选「转换时裁去开头静止帧」可按每条轨迹的运动起点裁剪。展开「裁剪阈值与抽样预览」，从已选任务中选择目录，每次可查看最多 10 条轨迹的运动曲线、触发条件和相机画面。抽样包含全目录开头静止帧数和实际裁去帧数的最小、最大值轨迹，并列时选一条代表，其余名额随机补齐。调整参数后预览会自动重算，开始转换时同一组参数应用到所有选中任务。对已有输出应用新参数时勾选「重新转换」。「转换时裁去结尾静止帧」可独立勾选。结尾检测从末帧向前应用同一组阈值；两端都勾选时，可切换检查开头或结尾的统计与画面。命令行可单独或同时传入 `--trim-static-prefix`、`--trim-static-suffix`。

从仓库根目录运行切分，输出每条 episode 的打开和重新夹取时间点。可传 LeRobot 数据集或包含 `.h5` / `.hdf5` 文件的目录。HDF5 输入直接读取夹爪信号和头部视频帧率，复用同一切分算法。

Step2 按“完全打开 → 重新夹取”生成候选区间。取连续 6 帧 command < 6 的第一帧作为打开起点，且此前 2 秒内须有同一帧同时满足 command > 86 和右夹爪 ori_state < 50。重新夹取候选需 command > 6.5 连续 3 帧，且 1 秒内 command 净上升至少 10。候选之后 3 秒内，command > 86 和右夹爪 ori_state < 60 须同时连续满足 0.1 秒（30 Hz 下为 3 帧）。自动重新夹取切点从检测到的闭合起点随机前移 0–40 帧，最早取打开点的下一帧。同一条轨迹重复计算时偏移量一致。搜索窗口从稳定打开段结束后起算，默认 8 秒。若最早候选的打开至重新夹取间隔不足 3 秒，会继续检查后续候选，并选择间隔最长的一组作为切分结果；若最早候选间隔达到 3 秒，则仍选最早候选。

```sh
/tmp/coffee-annotate-py311/bin/python "tools/coffee step2/detect_boundaries.py" \
  run_results/Coffee_top_protafilter_command_state_with_original_state_20261103_v2_annotated \
  --output /tmp/top_v2_boundaries.json
```

直接对本地 HDF5 目录运行切分：

```sh
/home/astribot/miniconda3/envs/robot_learning/bin/python "coffee step2/detect_boundaries.py" \
  "data cong/20261123_Cognition_demo_coffee_step1_S1_300_1_cloud/hdf5" \
  --output /tmp/coffee_step1_hdf5_boundaries.json
```

直接读取本地 HDF5 目录并打开复核页：

```sh
/home/astribot/miniconda3/envs/robot_learning/bin/python dataset_tools/hdf5_review.py
```

然后打开 http://127.0.0.1:18815/ 。页面默认展示上述 `hdf5/` 目录，HDF5 文件从本地直接读取，不会复制到下载缓存。打开每个文件时会使用切分脚本中的 `detect()` 自动计算打开点和重新夹取点。页面也支持浏览 KS3 目录，输入关键词可索引当前目录下的子目录名称，候选框支持 Ctrl/Shift 多选。下载 KS3 目录时，进度区显示下载状态，完成后列出 `.h5` 和 `.hdf5` 文件。人工切点保存在 `/tmp/coffee_step2_hdf5/`。

启动网页后打开 http://127.0.0.1:18814/ 。

```sh
python "tools/coffee step2/serve_raw.py"
```

网页默认读取现有的 303 条展示数据。将代码目录复制到其他位置后，可用 `--manifest /实际路径/raw_review/episodes.jsonl` 指定展示清单。清单引用的逐条 JSON 包含检测结果、夹爪波形和阶段条。播放器使用清单目录下的原片和播放缓存，按需调用 ffmpeg、ffprobe 及本机的 KS3 下载工具。

页面会在视频复核区上方显示 `data/lerobot_output/20261123_Cognition_demo_coffee_step1_S1_300_1_cloud/coffee_step2_boundaries.json` 中的 step2 自动切分结果，可展开查看每条 episode 的完全打开和重新夹取时间点。可用 `--split-results /实际路径/切分结果.json` 指定其他结果文件。

在复核页中选择 LeRobot 数据集、一键切分、查看视频与自动质检，并导出带 subtask 标注的数据集：

```sh
bash "coffee step2/start_review.sh"
```

在项目根目录运行后打开 http://127.0.0.1:18814/ 。也可不传 `--datasets-root`，在页面输入服务端可访问的目录后点击「扫描路径」。已有切分或人工复核结果会优先加载。页面侧边栏列出 episode，主区域显示头部相机视频、切分时间点和自动质检。点击「移入垃圾箱」可暂存不需要的 episode，在「垃圾箱」筛选中可恢复。导出时会跳过垃圾箱记录，并重建连续的 LeRobot episode 与帧索引。点击「导出带 subtask 的 LeRobot」会生成独立数据集目录，默认保存在原数据集旁边。视频文件以软连接指向源视频，不额外复制视频内容。点击「上传到 KS3」会上传 Parquet、元数据和视频内容到 `ks3://stardust/ks3-regular/gg/data/`。

页面标题旁可勾选「裁剪最后动作（双手开始回撤）」。未勾选时不会运行回撤检测。勾选后，打开某条 episode 才会检测并显示该条的回撤帧，视频下方时间轴用橙色竖线标出，点击「查看回撤起点」即可跳转。导出时会为参与导出的 episode 检测回撤并裁剪。检测器从后往前选取最近一次双手共同向后或向各自外侧移动的动作。按每只手在后外侧方向的投影判定，0.1 秒窗口内平均速度至少为 20 mm/s，且连续运动段每手位移均达到 30 mm。导出保留至回撤起点的前一帧，同步裁剪各路本地视频。重新夹取后无确认回撤的 episode 保留全长。命令行导出可传 `--trim-retreat`。

也可直接运行上传脚本。省略 `--destination` 时，脚本会根据输入数据集路径生成 `gg/data/<批次>/<导出目录>/lerobot_so3_data_30hz/` 目标路径。视频软连接会通过同文件系统中的临时硬链接上传为实际 KS3 视频对象。

```sh
python "coffee step2/upload_lerobot_to_ks3.py" \
  --dataset "/path/to/coffee_step2_annotated_x/lerobot_so3_data_30hz"
```

`serve_raw.py` 自动加载同目录的后端 `serve.py` 和页面 `index.html`。

在「摩擦检测」阶段条上拖动绿色区间两端的手柄即可调整切点，视频同步跳到对应帧。选中手柄后可用左右方向键逐帧微调。视频下方的「人工调整摩擦切点」支持直接输入帧号，也可暂停视频后将当前帧设为打开点或夹取点。摩擦区间包含打开帧，到开始夹取帧之前结束。点击「保存切点」后，网页按批次和 episode 将修订写入清单目录的 `review_state/manual_boundaries.json`。刷新页面会加载该修订。「恢复自动值」可预览检测器给出的切点，再点击保存即可生效。

点击页首「导出已保存的 LeRobot 标注」后可下载 ZIP。导出包含全部批次的 Parquet 和 meta，使用保存的人工切点或自动切点，ID 依次为 2 压粉、3 布粉、4 安装手柄。原始五路相机通过 KS3 地址引用，读取视频需使用具备 KS3 访问权限的读取器。导出的数据目录及 ZIP 保存在展示清单上一级的 `exports/`。可通过 `--source` 指定源 LeRobot 集合，通过 `--export-python` 指定安装了 PyArrow 和 NumPy 的解释器。
