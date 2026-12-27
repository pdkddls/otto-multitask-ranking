# otto-multitask-ranking

基于 OTTO Multi-Objective Recommender System 的多目标三级级联推荐系统，预测会话后续的 `clicks`（0.1）、`carts`（0.3）、`orders`（0.6）Top-20 列表。数据处理与特征工程基于 Polars，模型部分使用 PyTorch 和 LightGBM。

## 整体流程

按双时间窗切分：训练窗在前 2 周全量事件上构建召回资产，在第 3 周抽样会话上训练粗排与精排；评估窗在前 3 周全量事件上构建资产，在第 4 周抽样会话上按 session hash 拆分为 `val` 和 `test`。

- **召回**（`src/retrieval/`）：6 路召回，包括会话历史复访、3 路共现（24h 时间加权点击、24h 目标行为加权、14d 加购/下单跨购）、平滑收缩有向转移（`click->cart/order`、`cart->order`）以及 SASRec 双塔向量召回（混合负采样 + logQ 纠偏）。合并采用通道加权 RRF，每会话上限 300 候选，仅对不足 20 候选的稀疏会话用近期热门补齐。
- **粗排**（`src/prerank/`）：使用 43 维基础特征（召回通道信号、会话与历史/加购交互、固定 7 天商品统计）训练轻量 SE-MLP，采用全空间 Listwise Softmax CE 损失、固定预算并集截断/补齐（`B=90`）以及验证集并集覆盖率早停。精排训练集通过 2 折 Session-Hash OOF 粗排筛选构造，默认不将粗排分数输入精排；支持切换到同预算 RRF 基线及可选的后蒸馏微调。
- **精排与融合**（`src/ranking/`）：在粗排候选上扩展到 76 维特征（4 矩阵最近历史交叉、最近加购锚点共现、全候选 SASRec 余弦、1d/7d 商品趋势及会话内相对排名），并行训练两路精排模型：
  - LightGBM LambdaRank（分任务剔除全 0 会话，按 `val` NDCG@20 早停）
  - 请求级深度排序器（3 层 HSTU 共享历史编码 + 2 层候选-历史交叉注意力 + 1 层候选间自注意力 + CGC 多专家门控 + `carts->orders` 单向截断残差，全空间 Listwise 损失）
  - 最后在 `val` 上按任务做会话内 Z-score 融合权重搜索，在 `test` 上评估输出。

## 快速运行

本地合成数据冒烟与单元测试：

```bash
pip install -r requirements.txt
pytest -v
python scripts/run_pipeline.py --config configs/smoke.yaml --output artifacts/smoke
```

全量 OTTO 数据运行：

```bash
# 安装依赖并将 train.jsonl 转为 Parquet
bash scripts/prepare_autodl.sh

# 运行全量配置（支持 --set 覆盖参数，如 --set pre_rank.mode=rrf）
python scripts/run_pipeline.py --config configs/full.yaml --output artifacts/full
```

## 目录结构

```text
configs/
  smoke.yaml             # 合成数据快速冒烟配置
  full.yaml              # 全量 OTTO 配置
scripts/
  prepare_otto.py        # OTTO train.jsonl 转 Parquet
  prepare_autodl.sh      # AutoDL 环境与数据准备
  run_pipeline.py        # 命令行入口
src/
  data/                  # 数据加载、双时间窗切分、合成数据
  retrieval/             # 共现/转移矩阵、SASRec 双塔、RRF 合并与诊断
  features/              # 固定窗商品统计、粗排与精排特征构建
  prerank/               # SE-MLP 粗排、OOF 筛样、可选后蒸馏
  ranking/               # LightGBM LambdaRank、HSTU 请求级精排、融合
  evaluation/            # Recall@K、覆盖率与分片累计评估
  pipeline.py            # 流程编排、资产持久化与缓存
tests/                   # 单元测试与端到端冒烟测试
```
