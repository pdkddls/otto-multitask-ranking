# OTTO 多目标全链路推荐系统 v2（召回 → 粗排 → 精排）

基于 **OTTO Multi-Objective Recommender System** 的三阶段级联推荐系统实现，预测会话（Session）后续的 `clicks`（0.1）、`carts`（0.3）、`orders`（0.6）Top-20 商品列表。

v2 对 v1（已归档至 [legacy/](legacy/)）进行了架构重构，以 **Polars** 与 **PyTorch / LightGBM** 实现全链路数据处理、召回、粗排与精排模块。

> **当前验证状态**
> - **已验证**：本地合成数据端到端冒烟（`configs/v2_smoke.yaml`）及 23 项单元测试（`pytest -v` 全部通过）。
> - **待运行**：全量 OTTO 数据集（`configs/v2_full.yaml`）的训练与对比实验尚未运行，本文档不列出任何未实测的全量指标或收益结论。

---

## 一、代码架构

```text
OTTO 事件日志 (Polars, Int32/Int8 紧凑 Parquet)
  │
  ▼  双时间窗切分 (W-train: 前2周资产→第3周查询; W-eval: 前3周资产→第4周 val/test)
  │
  ├─▶ [阶段 1: 6 路召回 (上限 300 候选/会话)]
  │     ├─ ① History (类型加权 × 对数时间衰减)
  │     ├─ ② Covis-Clicks (24h 时间加权共现)
  │     ├─ ③ Covis-CartsOrders (24h 目标行为加权共现)
  │     ├─ ④ Covis-Buy2Buy (14d 加购/下单跨购共现)
  │     ├─ ⑤ Transition (click→cart / click→order / cart→order 平滑收缩有向转移)
  │     └─ ⑥ SASRec 双塔向量召回 (因果 Transformer + 混合负采样 + logQ 纠偏)
  │     → 通道加权 RRF Union (上限 300)，保留各路 score/rrank/hit；仅对稀疏会话(<20)热门兜底
  │
  ├─▶ [阶段 2: COLD-style 轻量粗排 (固定预算 B=90 候选/会话)]
  │     ├─ 43 维轻量基础特征 (召回通道信号 + 会话/历史及加购时序交互 + 固定 7 天商品统计)
  │     ├─ 模型: SE-Block 特征门控 + 轻量共享 MLP + 三任务头 (~1.6 万参数)
  │     ├─ 目标: 全空间 Listwise Softmax CE (temperature=1.5)，固定预算并集 min(90, N_recall) + 真实 GT 覆盖率早停
  │     ├─ 2 折 Session-Hash OOF 筛选精排训练集 (折内 10% 真实 GT 早停)
  │     ├─ 粗排分数默认不输入精排；支持通过配置切换 rrf / none 基线及可选后蒸馏模式 (默认关闭)
  │
  └─▶ [阶段 3: 双路精排 + 分任务融合 (Top-20)]
        ├─ 76 维特征 (新增 4 矩阵交叉相似度 + 最近加购锚点共现 + 全候选 SASRec 余弦 + 1d/7d 趋势 + 会话内相对排名)
        ├─ 精排 A: LightGBM LambdaRank (按任务剔除全 0 会话 + val NDCG@20 早停)
        ├─ 精排 B: HSTU-style 请求级深度排序器 (共享 HSTU 历史编码 + 候选 Cross-Attn
        │          + 列表级 Candidate Self-Attn + PLE/CGC 多专家门控
        │          + carts→orders 单向截断残差 + 全空间 Listwise 损失)
        └─ 按任务在 val 上网格搜索 z-score 融合权重 → 在 untouched test 上输出评估结果
```

---

## 二、v1 → v2 结构调整说明

| 维度 | v1 存在的问题 | v2 代码改动 |
|---|---|---|
| **粗排定位** | 粗排使用 3 个 350 树全特征 LightGBM，且把粗排分数作为精排输入 | 粗排改为 **COLD-style 轻量多任务 SE-MLP**（仅用 43 维基础特征、全空间 Listwise 损失、固定预算并集覆盖率早停）；默认不向精排输入粗排分 |
| **切分与特征尺度** | 两层 expanding OOF 利用率低；全窗口绝对计数随窗口变长发生尺度变化 | 改为 **对称双时间窗**（W-train / W-eval）；商品统计采用 **固定 1d / 7d 滑动窗与比率** |
| **数据处理** | Python 循环难以扩展到全量事件 | 改为 **Polars 向量化 + 分区流式计算**；召回在切分点前全量事件拟合，排序对查询会话抽样 |
| **召回与合并** | 含慢速 Word2Vec 与重叠通道；截断方式丢失单路名次信息 | 精简为 6 路正交召回（含 SASRec+logQ 双塔，热门仅作冷启动兜底）；采用加权 RRF Union 保留 `score/rrank/hit` |
| **精排目标与结构** | 深度精排采用 Pointwise BCE + 负采样，与 Top-20 排序目标不一致 | 统一为会话内 Listwise 排序（LightGBM LambdaRank + HSTU-style 请求级深度排序器），支持配置开关做单路及模块对照 |
| **评估口径** | 旧版固定截断后 20% 与 Kaggle 口径不可直接对照 | 主口径对齐 Kaggle 随机截断，同时支持在 `eval_protocols: [random, fraction]` 中并列输出旧口径 |

---

## 三、快速开始

### 1. 本地 CPU 合成数据冒烟与单元测试（已验证，约 20–40 秒）

```bash
pip install -r requirements.txt
pytest -v
python scripts/run_pipeline.py --config configs/v2_smoke.yaml --output artifacts/v2_smoke
```

运行后会在 `artifacts/v2_smoke/` 输出 `metrics.json`、`model_info.json` 与 `test_predictions.parquet`。

### 2. 全量 OTTO 数据运行入口（待实测）

```bash
# 1) 准备依赖并将 train.jsonl 流式转换为紧凑 Parquet
bash scripts/prepare_autodl.sh

# 2) 运行默认全量基线配置（支持按阶段缓存断点续跑）
python scripts/run_pipeline.py --config configs/v2_full.yaml --output artifacts/v2_full
```

---

## 四、目录结构

```text
configs/
  v2_smoke.yaml          # 本地合成数据快速冒烟配置
  v2_full.yaml           # 全量 OTTO 运行配置（面向单卡 24G VRAM / 60-120G RAM 设计）
scripts/
  prepare_otto.py        # 流式将 OTTO train.jsonl 转为紧凑 Parquet
  prepare_autodl.sh      # AutoDL 环境与数据准备脚本
  run_pipeline.py        # v2 全链路 CLI 入口（支持 --set 覆盖配置项）
src/
  data/                  # otto.py (加载/转换), split.py (双时间窗切分), synthetic.py
  retrieval/             # covisit.py (3x covis + transition + history + pop fallback), sasrec.py, merge.py
  features/              # build.py (固定窗商品统计 + 43维粗排特征 + 76维精排交叉特征)
  prerank/               # cold.py (COLD SE-MLP + 固定预算并集 + 2折 OOF + 可选后蒸馏)
  ranking/               # gbdt.py (LightGBM LambdaRank), hstu_ranker.py (HSTU 请求级精排), blend.py
  evaluation/            # metrics.py (Kaggle Recall@K + 候选覆盖率 + 分片精确累计)
  pipeline.py            # 阶段编排、资产持久化、内存生命周期控制与精确缓存
tests/                   # 时间与顺序严谨性、检索与特征契约、缓存失效、模型与端到端冒烟测试
legacy/                  # v1 旧代码、实验配置与历史文档（保留归档）
```
