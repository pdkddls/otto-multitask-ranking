# 6.3–6.5 改进落地说明

本版本在原有“多路召回 → 时间 OOF 粗排 → DIN + PLE 精排”链路上增加了请求级精排器。`din_ple_baseline.yaml` 是特征一致的 DIN-PLE 基线，`request_unified.yaml` 是最终方案；`full.yaml`、旧 `llm_style_unified*.yaml` 和 `mtgr_rankmixer.yaml` 保留为历史配置或结构原型。

## 已落地的部分

### 候选感知特征

- 新增 session × candidate 的历史行为交叉特征：按点击、加购、下单分别统计历史次数、会话内占比、相对物品历史行为比例、加权行为强度、最近行为类型和时间衰减。
- 候选特征进入 request-level ranker 的 candidate tokenizer，不再依赖单一 session 向量。
- 对六路召回来源构造策略特征，并将这些来源、分数和命中信息作为 candidate token 的输入。

### Wukong/DLRM：参考但不作为最终主干

- FM 交互只作为历史实验分支，最终方案不依赖 FM 或 DIN 兴趣向量。

### RankMixer：低复杂度 token mixing（实验分支）

- 用沿 token 轴的线性 mixing 替代二次复杂度 self-attention。
- 使用分组 Per-Token FFN：历史 token 共享序列 FFN，候选与上下文 token 使用独立 FFN。
- 该实现适合当前 OTTO 的逐候选 batch 组织，参数和显存开销可控；没有在小规模数据上强行启用大规模 Sparse MoE。

### OneTrans：统一 token 化思想

- 将历史事件和候选商品表示为 token，并按 session 聚合候选；历史与候选通过结构化注意力连接。
- 保留现有时间 OOF 和按时间截断的 session history，避免将未来行为送入候选表示。
- 新版把候选商品 embedding 和 dense 特征拼接，经 MLP 自动切成 4 个潜在 Token，在同一候选内部做一层 attention mixing，再均值池化、RMSNorm 成一个历史查询。这借鉴 Auto-Split，不假设每个潜在 Token 对应固定语义，也不是完整 OneTrans。

### 因果的时间间隔输入

- 对已观测历史按时间稳定排序，先计算相邻行为秒级间隔，再截取最近 50 条。
- 分桶公式为 `1 + floor(log2(gap_seconds + 1))`，上限 31，0 保留给 padding。固定分桶无需拟合验证/测试统计。
- 每个输入只依赖该事件及前一事件，追加后续行为不会改变早期表示。这是时间 embedding，不是 HSTU 的 relative time attention bias。
- 没有采用将“相对整段历史末尾的年龄”注入每个历史 Token，因为历史增长会改变旧 Token 的输入。当前没有实现跨请求 KV cache。

### Request-level unified ranking backbone

- 同一 session 的历史只经过一次 shared causal Transformer。
- 候选 token 作为 Query，历史表示作为 Key/Value，使用 Candidate-to-History Cross-Attention 并行生成候选表示。
- 使用 Pre-Norm、RMSNorm、SwiGLU FFN 和 residual connection，借鉴现代 LLM 的 block 结构和 scaling 方式。
- 最终模型使用三个轻量 task heads，不再叠加 DIN 和 PLE。
- 宽度、层数和历史长度在结构上可扩展；当前只保留一个最终尺寸，不报告未运行的 scaling 曲线。

## 为什么不把实验分支当作最终模型

最终方案按 session 聚合候选，让 history encoder 与 candidate scorer 分离。不同候选不能互相注意，每个候选自己的四个特征 Token 可以内部交互。candidate padding mask 只负责排除补齐项的输出和损失，不是防泄漏机制。该结构不是 OneTrans 的单栈联合建模复现。

## 没有直接照搬的部分

- 完整 Dynamic Masking、Pyramid Stack 和跨请求 KV Cache 不直接照搬；当前实现先完成 session-level candidate grouping 和 shared history encoding，再视运行结果决定是否增加显式 KV cache。
- 完整生成式目标也没有替换 OTTO 的多目标判别式排序目标。MTGR 的核心启发在这里用于架构和候选交叉特征，而不是把 OTTO 改成生成式任务。

## 运行与消融

原始模型：

```bash
python scripts/run_full.py --config configs/din_ple_baseline.yaml
```

最终精排模型：

```bash
python scripts/run_full.py --config configs/request_unified.yaml
```

固定数据切分、随机种子、召回参数和粗排参数，只比较以下两组：

1. `configs/din_ple_baseline.yaml`：特征一致的 DIN-PLE 基线；
2. `configs/request_unified.yaml`：共享历史 Transformer + 候选 Cross-Attention 最终模型；

最终结构固定为 `request_unified.yaml` 一个配置：128 维、4 层历史编码、2 层候选交叉注意力；不再安排多规模实验。具体配置与运行方式见 `FINAL_EXPERIMENT.md`。

旧的 `din_cross_ple.yaml`、`strategy_aware_din_ple.yaml`、`llm_style_unified.yaml` 和 `mtgr_rankmixer.yaml` 保留为历史对照或原型，不作为最终结构。

最终报告仍以官方加权 Recall@20 为主：`0.10 × clicks + 0.30 × carts + 0.60 × orders`。

可行性、成本与验证边界见 `AUDIT_20261104_TIME_AUTOSPLIT.md`。本次没有继续增加任务 Query、MoE、额外排序损失或生成式目标；现有数据和运行结果还不能证明它们值得新增的复杂度。
