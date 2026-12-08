# Coffee Step4 复核与 LeRobot 导出

Step4 使用独立的单切点复核页面标注 lift onset。自动活动阈值是每帧平移变化大于 1 mm 或姿态表示变化大于 0.01，信号使用 7 帧窗口平滑。候选是静止至少 0.25 秒后持续活动至少 0.20 秒的转折。候选供人工复核使用。

启动独立网页，默认扫描 `data/lerobot_output`：

```sh
bash "coffee step4/start_review.sh"
```

打开 http://127.0.0.1:18817/ ，扫描数据根目录，选择 LeRobot 批次后可加载现有 Step4 切分或一键重新计算。页面提供 Step2 同款的批次/状态筛选、自动质检、审核通过、重标、垃圾箱、连续播放、数据集导出和 KS3 上传操作。Step4 使用单个 lift onset 切点，信号图、进度条与视频播放位置同步。浏览器不支持的原始 MP4 编码会自动转成缓存的 H.264 视频。人工切点保存在 `/tmp/coffee_step4_datasets/<数据集缓存键>/review_state/manual_boundaries.json`。导出会跳过垃圾箱 episode，并重新编号保留的数据。

已有 step4 标注和 `signal_segments` 时，可在启动服务时传入 `--annotations /path/to/annotations --signals /path/to/signal_segments`。文件按 `<目录>/<LeRobot 数据集父目录名>/episode_NNNNNN.json` 配对。也可直接加载已生成的清单：

```sh
/home/astribot/miniconda3/envs/robot_learning/bin/python "coffee step4/serve_step4.py" \
  --manifest "/home/astribot/work/dataset_tool/data_review/coffee_review/data/step4_review/episodes.jsonl" \
  --state-dir "/home/astribot/work/dataset_tool/data_review/coffee_review/data/step4_review/review_state"
```

切点复核完成后导出新的 LeRobot 数据集：

```sh
/home/astribot/miniconda3/envs/robot_learning/bin/python export_lerobot_with_subtasks.py step4 \
  --source "/home/astribot/work/dataset_tool/data_review/coffee_review/data/lerobot_output/20261117_Cognition_Coffee_v4_add2_S1_30_1_new_cloud/lerobot_so3_data_30hz" \
  --manifest "/home/astribot/work/dataset_tool/data_review/coffee_review/data/step4_review/episodes.jsonl" \
  --output "/home/astribot/work/dataset_tool/data_review/coffee_review/data/step4_export"
```

导出使用与 Step2 相同的四个逐帧字段：`subtask_index`、`subtask_start_frame`、`subtask_end_frame` 和 `subtask_segment_index`。切点前为“拆下并清洗手柄”（6），从切点帧起为“结束清洗并放下手柄”（7）。`meta/subtask.jsonl` 保存标签，`meta/subtasks.jsonl` 保存每条轨迹的分段。数据集位于 `<output>/lerobot_so3_data_30hz/`，本地视频使用指向源文件的软链接。
