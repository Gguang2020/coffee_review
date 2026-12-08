# 数据集下载与转换工具

本目录提供从 KS3 下载原始 HDF5、预览和裁剪静止帧，以及将 HDF5 转换为 LeRobot 数据集的工具。

## 环境

- 网页和转换建议使用 `robot_learning` 环境。启动脚本会优先使用 `~/miniconda3/envs/robot_learning/bin/python`。
- KS3 下载需要本机 `/home/astribot/ks3/ks3util` 和 `~/.ks3utilconfig`。可用 `KS3UTIL` 与 `KS3_CONFIG_FILE` 环境变量指定其他位置。
- HDF5 → LeRobot 转换还需要 robot-learning-framework 仓库。批量网页默认从 `/home/astribot/work/ImitationLearning/robot-learning-framework` 加载依赖。

## KS3 搜索、视频预览与批量下载

从项目根目录启动网页：

```bash
./dataset_tools/ks3_download/start_download.sh
```

默认打开 `http://127.0.0.1:18819/`，浏览远端目录 `ks3://stardust/astribot-data-production/data_production/trans_hdf5/`。输入任务名或操作描述后勾选候选，再加入队列。网页支持同名任务查重、高/普通/低优先级、逐数据集下载、暂停和继续队列、单条停止、重新排队和移除。

搜索默认尝试调用 Claude Agent 理解模糊描述。Agent 不可用时会回退到本地关键词和内置中文动作词匹配，也可取消“使用 Agent 理解任务描述”直接搜索。

在搜索结果或下载队列点击「视频预览」，可预览 KS3 `Videos/` 目录中已有的 MP4。视频来源也可切换为 HDF5 相机轨迹，选择 episode 和相机进行预览。支持 0.5× 到 4× 的播放速度。HDF5 预览优先读取本地文件，云端轨迹首次预览时会缓存对应文件。

默认下载目录为 `data/<任务名>/hdf5/`，可用 `--output` 指定其他数据根目录。`--port` 更改网页端口，`--no-browser` 禁止启动后自动打开浏览器。

```bash
./dataset_tools/ks3_download/start_download.sh --output /data/robot --port 18819
```

按 `Ctrl+C` 停止网页服务。使用 `download_hdf5.sh` 可直接列出或下载 KS3 数据集：

```bash
# 列出远端任务
./dataset_tools/ks3_download/download_hdf5.sh list

# 列出任务中的 HDF5 文件
./dataset_tools/ks3_download/download_hdf5.sh list <任务名>

# 增量下载任务的全部 HDF5 到项目 data/ 目录
./dataset_tools/ks3_download/download_hdf5.sh get <任务名>

# 下载一条 HDF5，第二个参数是本地数据根目录
./dataset_tools/ks3_download/download_hdf5.sh get \
  <任务名>/hdf5/<文件名>.hdf5 /data/robot
```

若本地数据根目录指定为 `/data/robot`，单条文件会保存到 `/data/robot/<任务名>/hdf5/`。`ks3util cp -u` 会跳过目标中已有的最新文件。

## 上传 LeRobot 数据集到 KS3

默认将这次 coffee 数据上传到 `ks3://stardust/ks3-regular/gg/data/make_coffee/`。网页可以选择本地数据集并查看上传进度。底层脚本会跟随视频软链接上传目标文件，使用 CRC64 增量规则，在单个数据集有失败项时重试，并核对云端文件名和大小。启动网页：

```bash
./dataset_tools/ks3_upload/start_upload.sh
```

默认地址为 `http://127.0.0.1:18821/`。命令行上传时可指定一个或多个数据集目录名，源目录需位于默认 `data/lerobot_output/` 下：

```bash
python dataset_tools/ks3_upload/upload_lerobot_datasets_to_ks3.py \
  20261127_Cognition_demo_coffee_r1_complete_S1_43_2_add_cloud_stages_annotated
```

网页和命令行均可用 `--dataset-root`、`--destination-root`、`--ks3util` 和 `--config-file` 覆盖默认路径。网页支持 `--host` 和 `--port` 设置监听地址和端口，`--retries` 设置首次上传之外的重试次数。

## HDF5 静止帧裁剪

### 可视化阈值和切点

```bash
./dataset_tools/trim/start_trim_review.sh
```

网页可以调整相对开头和相对 3 帧前的平移、旋转及夹爪变化阈值，并显示触发部位、切点曲线和前后相机画面。抽样结果包含静止帧数及实际裁剪帧数的最小和最大轨迹。对两端都启用裁剪时，可以切换检查开头或结尾。

### 命令行扫描或裁剪

不传 `--output` 时只显示切点，不修改源文件：

```bash
python dataset_tools/trim/trim_static_prefix.py data/<任务名>
```

添加 `--output` 会把裁剪后的 episode 写入新目录下的 `hdf5/`，源文件保留：

```bash
python dataset_tools/trim/trim_static_prefix.py \
  data/<任务名> --output data/<任务名>_trimmed
```

输入可为单个 `.h5`/`.hdf5` 文件、包含 episode 的 `hdf5/` 目录或任务目录。只扫描开头静止帧。要同时裁剪结尾，可使用下方 HDF5 → LeRobot 转换工具的选项。

对已有 LeRobot 数据集，可使用同一组静止检测阈值直接裁剪 Parquet 与视频，并将更新后的数据集写入新目录。视频帧数会与 Parquet 同步，发生裁剪的 MP4 会重编码，未发生裁剪的 MP4 直接复制：

```bash
python dataset_tools/trim/trim_static_prefix.py \
  data/lerobot_output/<数据集名>/lerobot_so3_data_30hz \
  --output data/lerobot_output/<数据集名>_trimmed/lerobot_so3_data_30hz \
  --trim-static-prefix --trim-static-suffix
```

至少指定一个裁剪方向。输出目录必须不存在，输入数据集保持不变。

默认检测参数如下。

| 比较 | 平移 | 旋转 | 夹爪变化 |
|---|---:|---:|---:|
| 当前帧相对端点帧 | 10 mm | 2° | 2 原始单位 |
| 当前帧相对前/后 3 帧 | 3 mm | 1° | 0.5 原始单位 |

默认是任一比较达标即可，连续 3 帧确认运动，并在边界外保留 3 帧。命令行可用 `--translation-mm`、`--rotation-deg`、`--gripper-delta`、`--step-translation-mm`、`--step-rotation-deg`、`--step-gripper-delta`、`--rule`、`--sustain` 和 `--keep-before` 覆盖参数。`--rule both` 表示两项同时达标，默认 `either` 表示任一项达标。

独立导出切点图像可使用 `preview_static_prefix.py`：

```bash
python dataset_tools/trim/preview_static_prefix.py \
  data/<任务名>/hdf5/<episode>.hdf5 --output /tmp/trim_preview.png
```

不传 `--output` 时会打开图形窗口。`--camera` 可切换 `head`、`left` 或 `right` 等相机。

## HDF5 转换为 LeRobot

### 批量转换网页

```bash
./dataset_tools/hdf5_to_lerobot/start_convert_batch.sh
```

启动脚本会自动选择空闲端口并打开转换页面。选择上一步下载到本地的数据目录，检查输出目录和转换设置，再开始转换。网页可批量选任务、查看转换进度，并检测已有输出。若要用新设置重新生成已有数据集，请勾选「重新转换」。服务按 `Ctrl+C` 停止。需要固定端口时可传 `--port <端口>`。

也可在目录浏览器中选择已有 LeRobot 数据集目录。勾选开头或结尾静止帧选项后，网页会直接裁剪该数据集并输出到新目录，使用相同的裁剪阈值设置。发生帧裁剪的视频会重编码，输入数据保持不变。

勾选「转换时裁去开头静止帧」和「转换时裁去结尾静止帧」可单独或同时裁剪。展开裁剪预览后可调整上述阈值、抽样检查极值轨迹，并查看整目录的最小值、中位数和最大值。只有选择了重新转换，新的裁剪设置才会应用于已存在的输出。

转换默认将 JSON 标注写回源 HDF5 的 prompt 数据集。没有标注 JSON 时，网页会使用 `Complete the task` 提示。转换输出保存到 `<输出根目录>/<数据集名>/lerobot_so3_data_30hz/`。

### 命令行转换

```bash
python dataset_tools/hdf5_to_lerobot/convert_hdf5_to_lerobot.py \
  --raw-path data/<任务名> \
  --output-path data/lerobot_output \
  --dataset-name <输出数据集名> \
  --coarse-prompt "Complete the task" \
  --replace-state-with-action \
  --save-original-state
```

输入目录需要有 `hdf5/`，如有标注也可放在 `Labels/`。省略 `--raw-path` 时使用 `data/<数据集名>/`，省略 `--output-path` 时使用 `data/lerobot_output/`。核心脚本应从 robot-learning-framework 根目录运行，批量网页会自动设置这个工作目录。

命令行转换时裁剪开头或结尾的静止段：

```bash
python dataset_tools/hdf5_to_lerobot/convert_hdf5_to_lerobot.py \
  --raw-path data/<任务名> \
  --output-path data/lerobot_output \
  --dataset-name <输出数据集名> \
  --coarse-prompt "Complete the task" \
  --trim-static-prefix \
  --trim-static-suffix
```

转换器的阈值参数和静止帧检测脚本相同，可运行 `python dataset_tools/hdf5_to_lerobot/convert_hdf5_to_lerobot.py --help` 查看完整参数。

## 文件索引

| 目录 | 入口 | 用途 |
|---|---|---|
| `ks3_download/` | `start_download.sh` | 模糊搜索、现成视频预览和排队下载网页 |
| `ks3_download/` | `download_hdf5.sh` | KS3 任务和 HDF5 的命令行列出、下载 |
| `ks3_upload/` | `start_upload.sh` | 启动 KS3 数据集上传网页 |
| `ks3_upload/` | `upload_lerobot_datasets_to_ks3.py` | 命令行批量上传并核对 LeRobot 数据集 |
| `trim/` | `start_trim_review.sh` | 开头/结尾静止段检测与可视化网页 |
| `trim/` | `trim_static_prefix.py` | 扫描或导出裁剪后的 HDF5 |
| `trim/` | `preview_static_prefix.py` | 单条轨迹的 PNG 切点图 |
| `hdf5_to_lerobot/` | `start_convert_batch.sh` | 批量转换网页，内含裁剪参数和抽样预览 |
| `hdf5_to_lerobot/` | `convert_hdf5_to_lerobot.py` | 单数据集 HDF5 → LeRobot 转换器 |
