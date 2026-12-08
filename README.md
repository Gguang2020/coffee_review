# Coffee Review · 咖啡机器人数据复核工具

本项目用于下载咖啡机器人轨迹、检查和裁剪 HDF5、转换为 LeRobot、复核动作切点，以及导出并上传带逐帧阶段标注的数据集。已有 LeRobot 数据时，可以直接从 Step2、Step4 或联合复核页开始。

## 网页启动速查

在项目根目录执行对应行的命令。网页在服务所在机器上访问，按 `Ctrl+C` 停止服务。

| 我想做什么 | 启动命令 | 默认访问地址 |
|---|---|---|
| 搜索 KS3 任务、预览视频、排队下载 | `bash dataset_tools/ks3_download/start_download.sh` | http://127.0.0.1:18837/ |
| 看原始 HDF5 相机帧、复核 Step2 切点 | `python dataset_tools/hdf5_review.py` | http://127.0.0.1:18815/ |
| 看静止帧曲线、调裁剪阈值 | `bash dataset_tools/trim/start_trim_review.sh` | 优先 18818，占用时见终端地址 |
| 批量转换 HDF5 或裁剪现有 LeRobot | `bash dataset_tools/hdf5_to_lerobot/start_convert_batch.sh` | 自动选择端口，见终端地址 |
| 复核 Step2 打开和重新夹取两个切点 | `bash "coffee step2/start_review.sh"` | http://127.0.0.1:18814/ |
| 复核 Step4 抬起起点 | `bash "coffee step4/start_review.sh"` | http://127.0.0.1:18817/ |
| 联合复核 Step1–4、导出完整阶段 | `bash "coffee step2+4/start_review.sh"` | http://127.0.0.1:18818/ |
| 选择 LeRobot 批次、上传并核对 KS3 文件 | `bash dataset_tools/ks3_upload/start_upload.sh` | http://127.0.0.1:18821/ |
| 递归查找数据集、指定 KS3 子目录、暂停或继续上传 | `python serve_ks3_upload.py` | http://127.0.0.1:18819/ |

## 环境与示例路径

使用已配置的 `robot_learning` 环境。数据处理按工具用到 NumPy、PyArrow、h5py、PyAV、OpenCV、Pillow 等包，视频处理用到 `ffmpeg` 和 `ffprobe`。HDF5 转换还依赖 PyTorch、项目所用的 LeRobot 版本和 robot-learning-framework 中的 `src.utils`。KS3 工具需要已配置访问权限的 `ks3util`，本机默认位置为 `/home/astribot/ks3/ks3util` 和 `~/.ks3utilconfig`。

下面的命令共用这组变量。先在仓库根目录激活环境，将 `TASK` 换成实际任务目录名。原始轨迹位于 `$RAW/hdf5/`，转换后的 `$DS` 内含 `meta/`、`data/` 和 `videos/`。

```bash
conda activate robot_learning
export PYTHON="$(command -v python)"
export ROBOT_LEARNING_PYTHON="$PYTHON"

TASK='20261203_Cognition_demo_coffee_r1_complete_S1_43_1_add_15_cloud'
RAW="$PWD/data/$TASK"
BATCHES="$PWD/data/lerobot_output"
DS="$BATCHES/$TASK/lerobot_so3_data_30hz"
REVIEW="$PWD/data/review/$TASK"
FRAMEWORK='/home/astribot/work/ImitationLearning/robot-learning-framework'
```

## 1. 从 KS3 下载与查看原始轨迹

下载网页可按任务名或动作描述搜索，预览 MP4 或 HDF5 相机画面，再将选中的任务加入队列。网页可调整优先级、暂停和继续下载。用 `--output` 指定本地数据根目录，例如 `bash dataset_tools/ks3_download/start_download.sh --output /data/robot --port 18837 --no-browser`。直接启动后端用 `python dataset_tools/ks3_download/serve_download.py`，其默认端口为 18836。

命令行下载源为 `ks3://stardust/astribot-data-production/data_production/trans_hdf5/`。整任务下载会增量获取 HDF5，并在有配套 LeRobot 数据时下载其 `data/` 和 `meta/`。配套数据的 `videos/` 会跳过。

```bash
DL=dataset_tools/ks3_download/download_hdf5.sh
bash "$DL" list                             # 列出远端任务
bash "$DL" list "$TASK"                     # 列出该任务内的 HDF5
bash "$DL" status "$TASK"                   # 检查是否有配套 LeRobot
bash "$DL" get "$TASK" "$PWD/data"          # 整个任务，写入 data/$TASK/
bash "$DL" dataset "$TASK" "$PWD/data"      # 只获取配套 LeRobot 的 data/ 和 meta/
bash "$DL" sync-hdf5 "$TASK" "$PWD/data"    # 只增量补齐 hdf5/

FILE='实际轨迹文件名.hdf5'                    # 从 list 输出中选一个文件名
bash "$DL" get "$TASK/hdf5/$FILE" "$PWD/data"
bash "$DL" compare-crc "$TASK/hdf5/$FILE" "$RAW/hdf5/$FILE"
```

`compare-crc` 在本地和远端的 CRC64 一致时输出 `crc-match`。下载脚本可通过 `KS3UTIL`、`KS3_CONFIG_FILE`、`KS3_JOBS`、`KS3_PARALLEL` 更改工具路径、配置和并发度。

直接复核 HDF5 时运行 `python dataset_tools/hdf5_review.py --port 18815`，在页面选择本地轨迹或浏览 KS3，打开 episode 后查看自动切点、逐帧调整并保存。人工标注写入 `--cache-dir`（默认 `/tmp/coffee_step2_hdf5`）下的 `*.annotation.json`。

## 2. 定位与裁剪静止帧

先用预览网页选择轨迹、调整阈值，查看触发运动的部位和切点前后画面。与联合复核页同时使用时，可给裁剪页单独分配端口。

```bash
bash dataset_tools/trim/start_trim_review.sh "$RAW" --port 18820
```

以下命令可按需单独执行。HDF5 扫描默认只打印开头切点，指定输出目录后写入同名 HDF5。裁剪已有 LeRobot 时，需要新的输出目录，并选择开头、结尾或两者。

```bash
python dataset_tools/trim/trim_static_prefix.py "$RAW"
python dataset_tools/trim/preview_static_prefix.py "$RAW/hdf5/$FILE" --camera head --output /tmp/coffee_cut.png
python dataset_tools/trim/trim_static_prefix.py "$RAW" --output "${RAW}_trimmed"
python dataset_tools/trim/trim_lerobot_static.py "$DS" \
  --trim-static-prefix --trim-static-suffix \
  --output "$BATCHES/${TASK}_trimmed/lerobot_so3_data_30hz"
```

`trim_static_prefix.py` 也接受同一组 LeRobot 输入与输出参数。裁剪 LeRobot 会同步处理 Parquet 和视频。预览图可选 `--camera head|left|right`，省略 `--output` 会打开图形窗口。网页后端为 `python dataset_tools/trim/serve_trim_review.py "$RAW"`。

| 运动检测参数 | 默认值 | 含义 |
|---|---|---|
| `--translation-mm`、`--rotation-deg`、`--gripper-delta` | 10、2、2 | 相对端点帧的平移、旋转和夹爪变化 |
| `--step-translation-mm`、`--step-rotation-deg`、`--step-gripper-delta` | 3、1、0.5 | 相隔 3 帧的变化 |
| `--rule` | `either` | 任一组比较达标即触发，`both` 要求两组均达标 |
| `--sustain`、`--keep-before` | 3、3 | 连续确认运动的帧数，以及边界外保留的帧数 |

## 3. 将 HDF5 转为 LeRobot

批量转换网页中，选择包含 `hdf5/` 的任务目录、设置输出根目录并开始转换。可选裁剪首尾静止段、使用配套 LeRobot 筛选 episode，或选择已有 LeRobot 进行裁剪。勾选「重新转换」会重建已有输出。可用以下命令指定框架路径和固定端口。

```bash
export PYTHONPATH="$FRAMEWORK${PYTHONPATH:+:$PYTHONPATH}"
bash dataset_tools/hdf5_to_lerobot/start_convert_batch.sh --repo-root "$FRAMEWORK" --port 18816
```

单任务命令如下。`--output-path` 是所有批次的父目录。示例使用新的批次名，结果在 `$BATCHES/${TASK}_converted/lerobot_so3_data_30hz/`。直接运行转换器时，同名目标数据集会被删除并重建。使用 JSON 标注时，转换器会将提示写回源 HDF5，源文件需要可写。下面的示例传入统一提示，转换器会跳过 JSON 标注处理。

```bash
PYTHONPATH="$FRAMEWORK${PYTHONPATH:+:$PYTHONPATH}" python dataset_tools/hdf5_to_lerobot/convert_hdf5_to_lerobot.py \
  --raw-path "$RAW" --output-path "$BATCHES" --dataset-name "${TASK}_converted" \
  --coarse-prompt 'Complete the task' --replace-state-with-action --save-original-state
```

`--save-original-state` 保留 Step2 检测所需的原始夹爪反馈。可附加 `--trim-static-prefix`、`--trim-static-suffix` 或 `--filter-lerobot-path "$RAW/lerobot_so3_data_30hz"`。默认帧率为 30，视频编码器可用 `--video-encoder libx264` 切到 CPU。直接启动批量后端用 `python dataset_tools/hdf5_to_lerobot/convert_batch.py --python "$PYTHON" --repo-root "$FRAMEWORK"`。要复核刚转换的批次，先设置 `DS="$BATCHES/${TASK}_converted/lerobot_so3_data_30hz"`。

## 4. Step2 打开与重新夹取

运行 `bash "coffee step2/start_review.sh" --datasets-root "$BATCHES"`，在网页选批次并加载或计算切分。拖动两个切点，或逐帧调整后点「保存切点」。打开帧是布粉的第一帧，重新夹取帧是安装手柄的第一帧。可以把无效轨迹移入垃圾箱，再导出带 subtask 的数据集。

命令行可分别生成切点 JSON、准备逐条标注和复核清单，再加载清单。下例显式指定复核状态目录，让网页保存的人工切点能被后面的导出命令读到。

```bash
python "coffee step2/detect_boundaries.py" "$DS" --output "$REVIEW/step2.json"
python "coffee step2/prepare_lerobot_review.py" "$DS" \
  --boundaries "$REVIEW/step2.json" --output "$REVIEW/step2"
python "coffee step2/serve.py" --manifest "$REVIEW/step2/episodes.jsonl" --check
python "coffee step2/serve.py" --manifest "$REVIEW/step2/episodes.jsonl" \
  --state-dir "$REVIEW/step2/review_state" --port 18814
```

检测器也支持将 `"$DS"` 换为 `"$RAW/hdf5"`，用 `--max-gap-sec` 调整打开后等待重新夹取的搜索窗口（默认 8 秒）。复核清单生成器需要 LeRobot 数据。已有 Top v2 原片展示清单时，使用其专用播放器，将下例的清单路径替换为实际路径。远端原片按需下载依赖播放器中配置的 KS3 客户端路径。

```bash
python "coffee step2/serve_raw.py" --manifest /path/to/raw_review/episodes.jsonl \
  --source "$BATCHES" --split-results "$REVIEW/step2.json" --port 18814
```

## 5. Step4 抬起起点

运行 `bash "coffee step4/start_review.sh" --datasets-root "$BATCHES"`，选批次后在视频和信号曲线上复核 lift onset，保存单个切点。也可从命令行准备清单，再在网页加载。

```bash
python "coffee step4/prepare_step4_review.py" "$DS" --output "$REVIEW/step4"
python "coffee step4/serve_step4.py" --manifest "$REVIEW/step4/episodes.jsonl" \
  --state-dir "$REVIEW/step4/review_state" --port 18817
```

有既有标注或信号片段时，准备清单可传 `--annotations /path/to/annotations`、`--signals /path/to/signal_segments`。文件按批次名和 `episode_NNNNNN.json` 配对。可用 `--limit 5` 抽查前五条，最终导出需要覆盖整个批次的清单。通过网页直接扫描数据集时，默认缓存位于 `/tmp/coffee_step4_datasets/`。

## 6. Step1–4 联合切分与复核

```bash
bash "coffee step2+4/start_review.sh" --datasets-root "$BATCHES" --cache-dir "$REVIEW/joint"
```

选择批次和参与检测的步骤，点「一键切分」，逐条检查标记为「需要人工处理」的 episode。Step1 检测接取后左手回撤，Step2 检测打开和重新夹取，Step3 检测回撤、拿杯和进入拆洗的边界，Step4 检测抬起。调整并保存切点后，可在页面直接导出完整阶段 LeRobot。默认检测四个步骤及最后两次抬起。直接启动后端用 `python "coffee step2+4/serve_step2_step4.py" --datasets-root "$BATCHES"`。

也可离线运行检测器，输出 JSON 供检查或导出。

```bash
mkdir -p "$REVIEW"
python "coffee step2+4/step1_detector.py" "$DS" --output "$REVIEW/step1.json"
python "coffee step2+4/segment_step2_step4.py" "$DS" \
  --steps 1 2 3 4 --step4-lifts 2 --output "$REVIEW/combined.json"
```

联合结果按 episode 保存各检测器的结果，`combined_cuts` 按帧号排序。只检查 Step3 时可用 `--steps 3 --limit 5`。只找末次抬起可用 `--step4-lifts 1`。完整阶段导出需要全量 episode 和各阶段的有效切点。

## 7. 导出逐帧标注

| 导出类型 | 输入 | 主要结果 |
|---|---|---|
| Step2 | 批次父目录、Step2 清单和人工切点 | 2 压粉、3 布粉、4 安装手柄 |
| Step4 | 单个 LeRobot 数据集、Step4 清单和人工切点 | 6 拆下并清洗手柄、7 结束清洗并放下手柄 |
| 完整阶段 | 单个 LeRobot 数据集、联合切点 JSON，可附联合复核状态目录 | 完整阶段编号、中英文描述和 `export.json` 统计 |

```bash
python export_lerobot_with_subtasks.py step2 --source "$BATCHES" \
  --manifest "$REVIEW/step2/episodes.jsonl" --state-dir "$REVIEW/step2/review_state" \
  --exports "$BATCHES" --name "${TASK}_step2_annotated"

python export_lerobot_with_subtasks.py step4 --source "$DS" \
  --manifest "$REVIEW/step4/episodes.jsonl" --state-dir "$REVIEW/step4/review_state" \
  --output "$BATCHES/${TASK}_step4_annotated"

python export_lerobot_with_stages.py --source "$DS" --detections "$REVIEW/combined.json" \
  --output "$BATCHES/${TASK}_stages_annotated"
```

上面最后一条使用离线检测结果。要采用网页上的人工修订和垃圾箱记录，可直接点击网页导出，或将 `--detections` 指向网页缓存中该批次和步骤组合的 `combined_cuts_*.json`。导出器默认读取该 JSON 同目录下的 `review_state/`，也可用 `--state-dir` 显式指定。缺失或乱序的必要切点需先在网页补齐并保存。

Step2 的 `--trim-retreat` 可从末次双手回撤起点裁掉结尾并同步裁剪视频。完整阶段支持 `--separate-cup-and-handle` 将拿杯与拆洗分开，`--extraction-duration 15` 将萃取描述设为 15 秒（默认 30 秒），`--merge-shutdown-and-cup` 将对应阶段起点移到关机前右臂上抬帧。Step2 和 Step4 也有兼容入口 `python "coffee step2/export_lerobot.py"` 和 `python "coffee step4/export_step4_lerobot.py"`，分别接上例子命令中子命令之后的参数。

导出会跳过垃圾箱中的轨迹、重编 episode 编号，在 Parquet 中写入 `subtask_index`、`subtask_start_frame`、`subtask_end_frame` 和 `subtask_segment_index`。标签和分段分别保存在数据集的 `meta/subtask.jsonl` 和 `meta/subtasks.jsonl`。本地未裁剪视频通常以软链接引用源文件，移动导出物时需保留链接目标。

## 8. 上传 LeRobot 到 KS3

批量上传网页和 CLI 接受批次目录名。默认远端前缀为 `ks3://stardust/ks3-regular/gg/data/make_coffee/`。上传器跟随文件软链接，按 CRC64 增量上传，再核对云端文件名和大小。

```bash
# 网页中勾选批次并查看进度
bash dataset_tools/ks3_upload/start_upload.sh --dataset-root "$BATCHES"

# 命令行上传一个或多个批次目录，省略批次名会选择脚本内置的六个批次
python dataset_tools/ks3_upload/upload_lerobot_datasets_to_ks3.py \
  --dataset-root "$BATCHES" --jobs 5 --retries 3 "${TASK}_stages_annotated"

# 单数据集上传器直接接收含 meta/ 的目录，可指定完整远端目标
python "coffee step2/upload_lerobot_to_ks3.py" \
  --dataset "$BATCHES/${TASK}_step2_annotated/lerobot_so3_data_30hz" \
  --destination "ks3://stardust/ks3-regular/gg/data/make_coffee/${TASK}_step2_annotated/lerobot_so3_data_30hz/"
```

直接启动批量网页后端用 `python dataset_tools/ks3_upload/upload_web.py --dataset-root "$BATCHES" --port 18821`。需要扫描任意深度的本地目录并在页面选择远端子目录时，运行 `python serve_ks3_upload.py --root "$PWD/data" --port 18819`。单数据集上传器省略 `--destination` 时，会根据本地路径在 `ks3://stardust/ks3-regular/gg/data/` 下生成目标。

## 工具参数与实现位置

每个 Python 命令都支持 `--help`，例如 `python export_lerobot_with_subtasks.py step2 --help`。下载命令的简表可用 `bash dataset_tools/ks3_download/download_hdf5.sh --help` 查看。

| 内部模块 | 调用它的工具 |
|---|---|
| `step2_retreat.py` | Step2 复核和导出的双手回撤检测 |
| `coffee step2+4/step3_detector.py`、`coffee step4/step4_detector.py` | 联合切分及对应阶段的检测 |
| `dataset_tools/hdf5_to_lerobot/episode_filter.py` | 转换时根据已有 LeRobot 筛选 HDF5 episode |
| `dataset_tools/ks3_download/download_queue.py`、`video_preview.py` | 下载网页的队列和视频预览 |
| `dataset_tools/ks3_progress.py` | 解析 KS3 传输速率 |

各目录还保留了检测规则和页面操作的详细说明。[通用数据工具](dataset_tools/README.md) · [Step2](coffee%20step2/README.md) · [Step4](coffee%20step4/README.md) · [联合切分](coffee%20step2%2B4/README.md)
