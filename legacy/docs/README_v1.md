# OTTO 多目标全链路推荐系统

多路召回、任务级 LambdaRank 粗排与请求级 Transformer 精排的完整推荐链路。

精排的核心结构是“历史共享、候选分化”。同一请求内的会话历史只经过一次因果 Transformer 编码，所有候选复用这份历史表示。每个候选将商品、召回、粗排和历史交互特征组织为多 Token 表示，再通过候选到历史的交叉注意力提取自身相关的行为线索，分别预测点击、加购和下单。

本项目固定使用 **OTTO Multi-Objective Recommender System**。预测一个 Session 后续的 `clicks`、`carts`、`orders`，适合用于推荐算法实习项目展示。

用途、实际运行演示与可复制命令见 `HOW_TO_RUN.md`。`run_demo.py` 和 `run_full.py` 默认启动固定尺寸的最终请求级模型；DIN-PLE 基线需显式指定 `configs/din_ple_baseline.yaml`。

## 当前主链路

```text
OTTO train.jsonl
  → 时间戳毫秒统一转秒
  → 按 session end 时间构造 Train / Validation / Test
  → validation/test 只保留观测前缀已到达时间边界的 query
  → session prefix / future labels
  → expanding-window time-aware OOF 多路召回
     History / Covisitation / ItemCF / Word2Vec / Popularity / Transition
  → Click、Cart、Order 三个 LightGBM LambdaRank 粗排器
  → task-wise TopK union
  → 精排二选一：DIN-PLE 基线 / Request-level Ranker 最终模型
  → 每任务独立排序
  → Recall@20、NDCG@20、MRR@20、官方加权 Recall
```

## 重要设计

- `ts` 在数据加载入口统一转换成秒；所有时间衰减和 recency 特征均使用秒。
- `TransitionRecall` 分开学习 `click→cart`、`click→order`、`cart→order`，召回时保留源行为类型，且使用条件转移分数与低支持度收缩。
- 时间 OOF 的召回参考事件严格早于 query 开始；粗排分数也通过前序 fold 生成 OOF 特征。
- Validation/Test 不按真实标签补回被粗排淘汰的正样本。
- `PAD=0`、`OOV=1`、已知商品索引从 2 开始。
- Early stopping 默认依据 Validation 官方 Weighted Recall@20，不用 Test 选 epoch。
- OTTO 没有 impression log，因此候选集 AUC/PR-AUC 不是曝光 CTR/CVR 指标。

## 任务定义

OTTO 的目标是根据截断的电商会话历史，预测用户后续发生的 `clicks`、`carts` 和 `orders` 商品。系统分别为三类行为生成 Top-20 推荐，并以三类行为加权的 Recall@20 作为整体评价指标。

## 评估协议

- 按会话结束时间划分训练、验证和测试窗口，保留请求发生时已经到达的历史前缀。
- 使用 expanding-window time-aware OOF 生成召回候选和粗排分数，训练特征只引用当前 query 开始前的事件。
- 验证集和测试集沿用真实候选生成与粗排流程，不使用未来标签补回被淘汰的正样本。
- 整体结果报告 Weighted Recall@20，同时报告 clicks、carts、orders 的 Recall@20、NDCG@20 和 MRR@20。

## 全链路工程亮点

通过 History、Covisitation、ItemCF、Word2Vec、Popularity 和 Transition 六路召回扩大候选覆盖，使用 Click、Cart、Order 三个任务级 LambdaRank 粗排器控制候选规模，再由请求级 Transformer 精排模型对候选进行多目标联合打分。

## AutoDL 部署

### 1. 配置 Kaggle API

在 AutoDL 终端进入项目根目录：

```bash
cd /root/autodl-tmp/otto_din_ple_recsys
```

在 Kaggle 账户设置创建 API Token，将 `kaggle.json` 上传到 `/root/autodl-tmp/kaggle.json`，再运行：

```bash
mkdir -p ~/.kaggle
cp /root/autodl-tmp/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

不要把 API token 上传到 GitHub 或分享给其他人。

### 2. 下载数据并准备环境

```bash
bash scripts/prepare_autodl.sh
```

脚本会先检查 AutoDL 当前 PyTorch 是否能使用 CUDA，再安装其余依赖，避免通用 `pip install -r requirements.txt` 覆盖镜像自带的 PyTorch。随后下载 OTTO `train.jsonl`、生成 400K 随机 Session 样本，并检查样本的时间覆盖。当前训练和本地时间留出评估使用 `train.jsonl`，因此下载脚本不会解压官方无标签 `test.jsonl`，以节省磁盘空间。

### 3. 先跑真实数据 smoke

```bash
python scripts/run_full.py --config configs/real_smoke.yaml
```

### 4. 运行 400K profile

```bash
python scripts/run_full.py --config configs/full.yaml
```

`full.yaml` 是 400K-session 实验 profile，不是官方 12.9M session 全量训练。500 候选/Session、时间 OOF、多路召回和三路 LambdaRank 仍可能占用大量 RAM/CPU；先跑 smoke，并观察 `free -h` 与磁盘空间。训练配置默认不把所有候选特征再次拼接成一个输出 DataFrame，以降低内存峰值。

### 5. 任务断连时保留进程

```bash
tmux new -s otto
# 在 tmux 内执行训练命令
# Ctrl+B 然后 D：detach
tmux attach -t otto
```

## Baseline 与类型转移召回消融

在固定数据、时间切分和训练参数的前提下，先跑不带类型转移召回，再跑带类型转移召回：

```bash
bash scripts/run_transition_ablation.sh
```

脚本会分别把结果写入 `artifacts/without_transition/` 与 `artifacts/with_transition/`。只有这组控制变量实验才能估计类型转移召回的独立贡献；E3/E5 的旧结果同时改变了多个条件，不能直接用于归因。

## Baseline 与最终模型对比

最终对比使用相同的新增特征、召回和粗排参数；`full.yaml` 保留为历史配置，不能直接用来归因精排架构的收益。

```bash
python scripts/run_full.py --config configs/din_ple_baseline.yaml --output artifacts/din_ple_baseline
python scripts/run_full.py --config configs/request_unified.yaml --output artifacts/request_unified_final
```

以下 Popularity 和 Shared-Bottom/MMoE/PLE 比较工具保留作历史辅助，不是最终两模型对比的必做项。

```bash
python scripts/run_popularity_baseline.py \
  --data data/train_sample_400000.jsonl \
  --max-sessions 400000 \
  --output artifacts/popularity_baseline.json
```

```bash
python scripts/compare_models.py \
  --config configs/real_smoke.yaml \
  --data data/train_sample_400000.jsonl \
  --max-sessions 10000 \
  --output artifacts/model_comparison_smoke.json
```

## 测试

```bash
python -m compileall -q src scripts
pytest -q
python scripts/run_demo.py
```

Synthetic demo 只用于验证软件链路，不能当作真实 OTTO 成绩。

## 6.3–6.5 启发的改进精排

推荐用于实习项目展示的是 `configs/request_unified.yaml`。它把同一 session 的历史和全部候选组织成请求级 batch：历史由共享 causal Transformer 编码一次，候选通过 Candidate-to-History Cross-Attention 并行读取历史，再由三个轻量任务头预测 clicks、carts、orders。最终模型不再使用 DIN 或 PLE，DIN-PLE 只保留为传统强基线：

- 历史事件加入相邻行为时间间隔的对数桶 embedding（32 桶），与位置、商品、行为类型共同输入历史编码器；
- 候选商品与 dense 特征通过 MLP 自动投影为 4 个潜在特征 Token，只在该候选内部做一层注意力交互，再池化为一个历史 Query；输入包括召回/粗排分数、历史交互、时间衰减和召回来源特征；
- 共享历史编码避免为每个候选重复执行 history self-attention；
- 通过 `unified_model_dim`、`unified_history_layers`、`unified_cross_layers`、`unified_num_heads` 和历史长度进行 scaling 实验。

`model.use_cross_features` 可设为 `false` 做交叉特征消融。

`configs/din_cross_ple.yaml` 是不启用显式高阶交互的稳健对照组。

`configs/llm_style_unified_small.yaml` 和 `configs/llm_style_unified_medium.yaml` 保留为旧的逐候选 Transformer 原型；`configs/request_unified.yaml` 是新的请求级最终结构。

最终只保留 `request_unified.yaml` 一个尺寸：128 维、8 个注意力头、4 层历史编码、2 层候选交叉注意力。训练 batch 为 32 个 session，学习率 0.0006。固定模型与基线的对比说明见 `FINAL_EXPERIMENT.md`；本项目不要求进行规模实验，也不声称已验证 scaling law。

`configs/din_strategy_gate.yaml` 和 `configs/din_fm_interaction.yaml` 分别用于拆分两个新增模块的贡献。

`configs/mtgr_rankmixer.yaml` 是实验分支，用于单独测试统一 token 和 token mixing 的影响。它不是 MTGR、RankMixer 或 OneTrans 的完整复现，不能直接作为最终结论。

项目创新可表述为“带时间间隔编码和候选 Auto-Split 的共享历史多目标精排”，不要表述为复现某个大厂模型。

`configs/strategy_aware_din_ple.yaml` 是不使用统一 Transformer 的强对照组，用于证明提升来自 unified backbone 还是来自策略交互。

该骨干仍使用时间 OOF、query prefix 历史和多目标判别式损失。架构对比应使用特征一致的 `configs/din_ple_baseline.yaml`。完整边界见 `AUDIT_20261103.md`。

请求级 Dataset 使用右侧补零，模型拒绝空历史和左侧补零输入，以避免 causal mask 的全屏蔽行引起评估 NaN。新版 `forward` 还必须传入 `history_time_gaps`（秒）。旧请求模型权重与新 tokenizer/时间 embedding 不兼容，需重新训练；DIN-PLE 基线继续使用原来的左侧补零。

时间与 Auto-Split 初次引入时的来源、35 项测试和 CPU 成本见 `AUDIT_20261104_TIME_AUTOSPLIT.md`；后续修复与当前 42 项测试见下面的排序审查报告。已验证结构与软件可运行，尚未验证真实 OTTO 收益；小合成演示中精排也没有胜过粗排。Auto-Split 有额外计算成本，不应宣传为免费提升。

`rough_rank.mode: per_task` 时，`topk: 60` 表示三个任务各取 Top-60 再取并集，每 session 最多 180 个候选，不是固定 60 个。训练日志保存各 split 的实际候选数量。请求模型 `batch_size` 单位是 session，DIN 基线的单位是候选行。

当前评估分别按 `logit_clicks`、`logit_carts`、`logit_orders` 原始任务分数排序，同分按商品 ID 升序，再按 `0.1/0.3/0.6` 加权三个 Recall。验证选 epoch、最终指标和演示推荐列表使用相同规则。`p_*` 保留 sigmoid 分数供辅助诊断；旧 `final_score` 不用于官方加权指标。负采样和正样本加权训练后的 sigmoid 值不能直接当作校准后的曝光行为概率。

本次进一步审查修复了 sigmoid 饱和丢失排序精度、DIN 验证数据打乱时的行对齐，以及 Git 忽略规则误排除数据处理源码的问题。42 项测试通过，完整最终配置两轮合成演示已运行。证据与限制见 `AUDIT_20261104_RANKING_FIXES.md`。

指标新增已有 LambdaRank 直接取 Top-20 的 `val/test_rough_weighted_recall@20`，以及精排相对它的 `val/test_deep_minus_rough_weighted_recall@20`。复用粗排分数，不增加训练组，便于检查新增精排是否真有收益。

## 实验记录与限制

`EXPERIMENTS.md` 保存此前用户提供的 E1–E5 结果，**明确标记为历史结果，不代表本次修订版已经复现**。当前版本改变了时间切分和类型转移召回实现，正式报告前必须重新跑实验。

- 本项目本身不包含 OTTO 数据；官方 `test.jsonl` 没有可直接用于监督训练的隐藏标签。本地 Validation/Test 指标来自 `train.jsonl` 内的时间留出。
- 如果曾根据旧 Test 指标选择模型，旧 Test 已参与开发；最终简历报告应使用冻结方案后新留出的时间测试窗口。
- 当前 `full.yaml` 是 400K 样本，不可宣称完成了官方全量训练。
- 40 万样本的实际 query 数、边界过滤数、候选规模和训练耗时必须以运行日志为准。
- `task_weights=[1,1,1]` 是训练 loss 权重，不改变官方加权 Recall 的 `0.1/0.3/0.6`。
