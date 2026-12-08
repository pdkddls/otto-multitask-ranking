# 这个模型做什么，怎样运行

## 用途

这是一个 OTTO 电商会话多目标推荐项目。给定用户当前已经发生的浏览、加购、下单历史，为候选商品分别计算 clicks、carts、orders 三个排序分数，输出三个任务各自的 Top-20 商品列表。

模型回答的是“接下来可能点击、加购、下单哪些商品”。输出是商品 ID 和排序分数；不能把负采样、加权 BCE 训练后的分数直接解释成校准后的行为概率。

## 全链路如何运行

1. 读取 OTTO train.jsonl，统一时间戳，按时间划分训练、验证、测试。
2. 将一个 session 划分为已观测历史与未来行为；未来行为只构成训练/评估标签，不作为模型输入。
3. History、Covisitation、ItemCF、Word2Vec、Popularity、Transition 六路召回合并候选，最多保留 500 个。
4. 三个 LambdaRank 粗排器各取 Top-60 后求并集，每个 session 最多 180 个候选。
5. 为历史事件计算相邻行为的秒级间隔，做 32 桶对数编码；128 维、4 层历史 Transformer 只编码一次。每候选自动生成 4 个特征 Token，内部交互后合成一个 Query，2 层 Cross-Attention 并行读取共享历史。
6. 三个轻量任务头输出原始 `logit_*` 分数，分别排序；同分按商品 ID 升序。`p_*` 保存 sigmoid 分数供辅助诊断。
7. 分别计算三个 Recall@20，再按 0.1、0.3、0.6 加权评估。

精排模型本身是第 5、6 步。召回、粗排与精排合起来才是全链路。DIN-PLE 只是另一个精排基线，与最终精排二选一。

## 先跑无需 OTTO 数据的演示

在项目根目录、依赖完整的 Python 环境中运行：

```bash
python scripts/run_demo.py --config configs/request_unified.yaml --sessions 120 --items 100 --epochs 2 --output artifacts/request_demo
```

该命令使用同一个最终架构，只把输入换成少量合成数据并缩短训练轮数，不是另一个模型尺寸。支持 CPU；无需下载 OTTO 数据。

演示目录包含：

- `demo_run_summary.json`：实际架构、数据量、耗时和一条输入历史对应的推荐列表；
- `demo_test_predictions.csv` / `demo_validation_predictions.csv`：每个 session-candidate 的三任务分数；
- `demo_model.pt`：演示用精排权重；
- `demo_vocab.json` / `demo_scaler.npz`：演示商品索引和特征标准化参数；
- `demo_training.json` / `demo_metrics.json`：演示训练与评估日志。

demo 权重和指标只验证软件流程，不是正式 OTTO 训练结果。小商品池的 Top-20 覆盖率很高，不适合据此判断算法精度。

## 本次实际执行记录（2026-11-04）

- 最终架构：128 维、8 个 heads、4 层历史编码、2 层候选交叉注意力，结构参数未缩小；
- 输入：120 个合成 session，1,107 条行为；
- 时间划分：84 / 18 / 18 个 session；过滤边界后验证、测试各 17 个 query；
- 深排训练：949 条候选样本；验证 374 条，测试 378 条；候选特征 59 列；
- 包含时间编码、四 Token 与原始分数排序修复的 v8 完成 2 轮训练，CPU 全链路约 4.64 秒；当前环境 PyTorch 2.5.1+cpu，这不是 GPU 吞吐，也不能与此前 2.15.0+cpu 的耗时作为受控速度比较；
- 测试 session 103：已观测点击商品 93，随后多次点击商品 97；粗排留下 22 个候选；
- 点击 Top-5：97、93、14、52、62；加购 Top-5：97、28、65、4、40；下单 Top-5：97、36、65、4、15。

当前原始记录见 `validation/request_demo_summary_v8_20261104.json`；v6/v7 记录保留供追溯。本次合成数据上，粗排测试加权 Recall@20 为 1.00，精排为 0.90（差值 -0.10），没有验证出收益。商品池仅 100 个、每 query 约 22 个候选、只训练 2 轮，这些结果不适合判断真实算法强弱。

## 在 AutoDL 跑真实数据

解压后进入 `otto_din_ple_recsys`，使用现有依赖完整的 `venv_otto_full` 环境。先确认当前 Python 能使用 GPU：

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

若项目环境和数据尚未准备，可按 README 设置 Kaggle 凭据或上传原始 OTTO 数据，再运行 `bash scripts/prepare_autodl.sh`。不要用演示生成的数据替代正式数据。

已有 `data/train_sample_400000.jsonl` 时，先用同一最终模型做小数据检查：

```bash
python scripts/run_full.py --config configs/request_unified.yaml --data data/train_sample_400000.jsonl --max-sessions 2000 --output artifacts/request_smoke
```

检查通过后，只运行基线与最终版两组：

```bash
python scripts/run_full.py --config configs/din_ple_baseline.yaml --data data/train_sample_400000.jsonl --output artifacts/din_ple_baseline
python scripts/run_full.py --config configs/request_unified.yaml --data data/train_sample_400000.jsonl --output artifacts/request_unified_final
```

程序自动使用可用 GPU；没有 GPU 时会退回 CPU。正式运行会重复执行召回训练、OOF、粗排和精排，不只是加载一个 Transformer，因此真实耗时远大于本次小数据演示。

## 正式运行后查看什么

每组输出目录保存：

- `full_metrics.json`：验证/测试的三任务 Recall@20、加权结果、粗排直接取 Top-20 的参考和精排相对它的差值；
- `full_training.json`：每轮损失、验证选择指标、参数量、训练吞吐与候选数量；
- `full_model.pt`、`full_vocab.json`、`full_scaler.npz`：精排权重与预处理参数；
- `full_test_predictions.parquet`、`full_validation_predictions.parquet`：候选分数；缺少 Parquet 引擎时保存 CSV。

最终效果看未用于模型选择的测试加权 Recall@20。输入文件来自 400K 样本，不能把本地留出结果当作 Kaggle 隐藏测试排行榜成绩。

当前保存的是精排模型、词表、标准化器与离线候选分数，并非直接部署的全链路在线服务。线上处理新 session 还需要召回资产、粗排模型及相同的候选特征构造流程。

预测文件新增 `logit_clicks/carts/orders`；训练日志与 checkpoint 记录 `ranking_score=raw_task_logit`、`ranking_tie_break=aid_ascending`。手动调用 `predict_model` 时，排序需要 `return_logits=True`；默认仍返回 sigmoid 分数以兼容旧调用。只有 `p_*` 的旧预测表可以读取，但已丢失的排序精度需要加载模型重新打分才能恢复。

v8 没有改变 v7 的网络或参数形状，v7 权重可配合其原词表和标准化器重新打分；此前按饱和分数选择的 epoch 无法通过单纯重打分保证正确，需要按新验证规则重新选择。更早的不含时间编码/Auto-Split 的权重仍与当前结构不兼容。

新版 checkpoint 标记 `checkpoint_format_version=2` 和 `history_time_encoding=log_bucket_inter_event_gap_seconds`。手动调用时必须传入与 `history_items` 同形的 `history_time_gaps`（非负、有限、单位为秒；右侧 padding 为 0）。第一条已观测行为的 gap 为 0，截断到最近 50 条之前先计算相邻间隔。旧精排权重与新结构不兼容，应重新训练。
