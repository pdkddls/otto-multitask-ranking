# OTTO 多目标全链路推荐系统 v2（召回 → 粗排 → 精排）

基于 **OTTO Multi-Objective Recommender System** 的现代工业级三阶段级联推荐系统，预测会话（Session）后续的 `clicks`（0.1）、`carts`（0.3）、`orders`（0.6）Top-20 商品列表。

v2 对 v1（已归档至 [legacy/](legacy/)）进行了彻底重构，修复了原粗排"级联倒挂"与 OOF 特征漂移问题，借鉴《深度推荐算法实践（小麦书 / fun-rec）》与近年工业界实践（COLD、gSASRec/logQ、HSTU、PRM/GenRank、RankFlow），并以 **Polars** 重写数据处理与特征工程，支持单卡 RTX 4090/3090（24G VRAM / 60–120G RAM）运行全量 OTTO 召回统计。

---

## 一、v2 全链路架构

```text
全量 OTTO 事件 (Polars, Int32/Int8 紧凑 Parquet)
  │
  ▼  Kaggle 式双时间窗切分 (W-train: 前2周→第3周; W-eval: 前3周→第4周 val/test)
  │
  ├─▶ [阶段 1: 6 路正交召回 (~150-300 候选/会话)]
  │     ├─ ① History (类型加权 × 对数时间衰减)
  │     ├─ ② Covis-Clicks (24h 时间加权共现)
  │     ├─ ③ Covis-CartsOrders (24h 目标行为加权共现)
  │     ├─ ④ Covis-Buy2Buy (14d 加购/下单跨购共现)
  │     ├─ ⑤ Transition (click→cart / click→order / cart→order 平滑收缩有向转移)
  │     └─ ⑥ SASRec 双塔向量召回 (因果 Transformer + 混合负采样 + logQ 纠偏)
  │     → 通道加权 RRF Union (上限 300), 保留各路 score/rrank/hit; 仅对冷启动稀疏会话(<20)热门兜底
  │
  ├─▶ [阶段 2: COLD-style 轻量粗排 (精确固定预算 B=90 候选/会话)]
  │     ├─ 仅用 43 维轻量基础特征 (召回通道信号 + 轻量会话/加购时序交互 + 固定 7 天商品统计)
  │     ├─ 模型: SE-Block 特征门控 + 轻量共享 MLP + 三任务头 (~1/100 HSTU 非嵌入参数量)
  │     ├─ 目标: 全空间 Listwise Softmax CE (temperature=1.5), 固定预算并集 min(90, N_recall) + 真实 GT 覆盖率早停
  │     ├─ 2 折 Session-Hash 交叉拟合筛选精排训练集 (折内 10% 真实 GT 早停, 消除 in-sample 选择偏差)
  │     ├─ 粗排分数默认不喂给精排 (避免"抄分数"与分布偏移)
  │     └─ 可选 RankFlow 盲测后蒸馏 (支持同 90/10 公平消融 none/sup_only/kd + 受控粗排教师池 + 冻结精排端到端闭环评估)
  │
  └─▶ [阶段 3: 双路精排 + 分任务融合 (Top-20)]
        ├─ 富特征 (76 维, Polars): 全候选 4 矩阵交叉相似度 + 最近加购锚点共现 + 全候选 SASRec 余弦
        │                         + 商品 1d/7d 趋势 + 会话内相对排名
        ├─ 精排 A: LightGBM LambdaRank (按任务剔除全 0 会话 + val NDCG@20 早停)
        ├─ 精排 B: HSTU-style 请求级深度排序器 (共享 HSTU 历史编码 + 候选 Cross-Attn
        │          + PRM/GenRank 列表级 Candidate Self-Attn + PLE/CGC 多专家门控
        │          + carts→orders 单向截断残差 + 全空间 Listwise 损失)
        └─ 按任务在 val 上网格搜索 z-score/rank 融合权重 → 输出 untouched test 指标
```

---

## 二、为什么重构？（v1 → v2 核心改进）

| 维度 | v1 问题 | v2 解决方案 |
|---|---|---|
| **粗排定位** | 粗排用了 3 个 350 树、全特征的 LightGBM LambdaRank，本身就是最强的精排；精排又把 `rough_score_*` 当输入特征，导致"级联倒挂" | 粗排改用 **COLD-style 轻量多任务 MLP**（仅用便宜特征、全空间 listwise 损失、val `Recall@K_pre` 早停）；粗排分数默认不输入精排 |
| **OOF 与特征漂移** | 两层 expanding OOF 浪费约一半训练会话；`item_*_count` 等绝对计数随窗口变长发生尺度漂移 | 改为 **Kaggle 式对称双时间窗**（W-train / W-eval）；商品统计统一采用 **固定 1d / 7d 窗口与比率**，训练/评估分布一致 |
| **数据与性能** | 仅随机抽 40 万会话拟合召回（OOV 达 32%）；纯 Python 循环无法扩到全量 2.16 亿事件 | **Polars 向量化 + 分区计算**：召回资产在切分点前的**全量事件**上拟合，仅对排序 query 抽样 |
| **召回模型** | Word2Vec 慢且弱；ItemCF 与 covis 高度重叠；按 session max 归一求和截断丢 rank 信息 | 6 路正交召回（History + 3×Covis + 有向 Transition + **SASRec+logQ** 双塔，热门仅作冷启动兜底）；加权 RRF Union 保留 `score/rrank/hit` |
| **精排模型与损失** | 深度精排用 pointwise BCE + 负采样，与 Recall@20 目标错位；缺少全候选交叉相似度特征 | **LightGBM LambdaRank + HSTU 请求级排序器**（相对位置/时间 bias + 列表级 Candidate Self-Attention + 全空间 listwise 损失）双路融合 |
| **评估口径** | 旧版固定截断后 20% 导致订单大量在历史内复购（0.757 不可与公开 Kaggle CV 对比） | 主口径对齐 Kaggle 随机截断，同时在 `eval_protocols: [random, fraction]` 中并列输出旧口径 |

---

## 三、快速开始

### 1. 本地 CPU 合成数据冒烟测试（无需下载 OTTO，约 20–40 秒）

```bash
pip install -r requirements.txt
pytest -v
python scripts/run_pipeline.py --config configs/v2_smoke.yaml --output artifacts/v2_smoke
```

运行后会输出完整的级联漏斗日志（`recall_cov@20 → prerank_cov@20 → prerank@20 → lgbm@20 / hstu@20 → blend@20`），并在 `artifacts/v2_smoke/` 保存 `metrics.json`、`model_info.json` 与 `test_predictions.parquet`。

### 2. AutoDL 单卡 RTX 4090/3090 全量 OTTO 运行

```bash
# 1) 准备依赖并将 11GB train.jsonl 一次性转换为紧凑 Parquet (~2.8GB)
bash scripts/prepare_autodl.sh

# 2) 运行全量配置（召回用全量事件，排序 query 默认抽样 10%；支持按阶段缓存断点续跑）
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/v2_full
```

#### 常用消融实验命令（通过 `--set` 动态覆盖）

```bash
# 消融 1: 验证有无粗排 & 同预算 RRF 粗排基线
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_rrf_prerank \
  --set pre_rank.mode=rrf
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_no_prerank \
  --set pre_rank.mode=none

# 消融 2: 公平 90/10 盲测蒸馏三组对照 (none vs sup_only vs kd, 含端到端精排重评)
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_distill_90_base \
  --set pre_rank.distill.holdout_fraction=0.10 --set pre_rank.distill.mode=none
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_distill_90_sup \
  --set pre_rank.distill.holdout_fraction=0.10 --set pre_rank.distill.mode=sup_only
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_distill_90_kd \
  --set pre_rank.distill.holdout_fraction=0.10 --set pre_rank.distill.mode=kd

# 消融 3: HSTU vs 标准 Causal Transformer / 关闭 ListAttn / 关闭 CGC / 关闭残差
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_transformer \
  --set ranking.hstu.history_encoder=transformer
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_no_list \
  --set ranking.hstu.list_layers=0 --set ranking.hstu.use_cgc=false

# 消融 4: 双路精排互补性 (仅 LightGBM / 仅 HSTU) & 14d 等长滑窗
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_hstu_only \
  --set ranking.lgbm.enabled=false
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/ablation_14d_lookback \
  --set split.asset_lookback_days=14
```

---

## 四、目录结构

```text
configs/
  v2_smoke.yaml          # 本地合成数据快速验证配置
  v2_full.yaml           # AutoDL RTX 4090/3090 全量 OTTO 配置
scripts/
  prepare_otto.py        # 流式将 OTTO train.jsonl 转为紧凑 Parquet
  prepare_autodl.sh      # AutoDL 一键环境与数据准备
  run_pipeline.py        # v2 全链路 CLI 入口（支持 --set 覆盖参数）
src/
  data/                  # otto.py (加载/转换), split.py (双时间窗切分), synthetic.py
  retrieval/             # covisit.py (3x covis + transition + history + pop fallback), sasrec.py, merge.py
  features/              # build.py (固定窗商品统计 + 便宜粗排特征 + 富精排交叉特征)
  prerank/               # cold.py (COLD SE-MLP + 全空间 listwise + 2折 OOF + RankFlow 蒸馏)
  ranking/               # gbdt.py (LightGBM LambdaRank), hstu_ranker.py (HSTU 请求级精排), blend.py
  evaluation/            # metrics.py (Kaggle Recall@K + 候选覆盖率上限)
  pipeline.py            # 阶段编排、内存生命周期控制与断点缓存
tests/                   # 时间严谨性、分区等价性、HSTU 因果性、端到端级联漏斗测试
legacy/                  # v1 旧代码、实验配置与历史审计文档（保留归档）
```
