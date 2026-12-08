# 固定最终模型与 DIN-PLE 基线对比

## 配置

- `configs/din_ple_baseline.yaml`：特征一致的 DIN-PLE 全链路基线；`full.yaml` 仅保留为历史配置。
- `configs/request_unified.yaml`：时间间隔编码 + 共享历史 Transformer + 候选 Auto-Split + Cross-Attention 最终结构。
- 只保留一个最终模型配置，不划分 Small/Base/Large，不要求进行规模实验。

## 选定配置

| 参数 | 数值 |
| --- | --- |
| hidden dimension | 128 |
| attention heads | 8（每头 16 维） |
| 历史编码层数 | 4 |
| 候选 Cross-Attention 层数 | 2 |
| SwiGLU FFN 倍数 | 4 |
| 商品 embedding | 32 |
| 最大历史长度 | 50 |
| 时间间隔 embedding 桶数 | 32（0 保留给 padding） |
| 候选潜在特征 Token | 4，内部交互后池化为 1 个 Query |
| Dropout | 0.1 |
| Batch size | 32 个 session |
| Learning rate | 0.0006 |

选择理由：针对当前 400K-session、最多 50 个历史行为的项目，保留适中的表征维度和历史建模深度，候选侧只用两层交互控制计算成本。该配置已通过先前 CPU 前向、反向和评估检查；不是通过真实数据调优得到的“最优模型”，GPU 吞吐、显存和真实 Recall 仍需训练确认。

## 运行

```bash
python scripts/run_full.py --config configs/din_ple_baseline.yaml --output artifacts/din_ple_baseline
python scripts/run_full.py --config configs/request_unified.yaml --output artifacts/request_unified_final
```

## 必须记录

- 参数量（必须同时报告含/不含 item embedding）；
- 训练吞吐和单批耗时；
- p50/p95 推理延迟、每请求候选数和候选级 QPS；
- shared history 编码耗时与 candidate cross-attention 耗时；
- GPU 峰值显存；
- clicks、carts、orders 的 Recall@20；
- 官方加权 Recall@20：`0.10 × clicks + 0.30 × carts + 0.60 × orders`。

验证选 epoch、最终评估和推荐输出均使用三个 `logit_*` 原始任务分数；真正同分时以商品 ID 升序打破平局。粗排筛选和评估采用同一平局规则。不能把 float32 sigmoid 后的 1.0 当作足以保留精确排序的分数；详见 `AUDIT_20261104_RANKING_FIXES.md`。

基本对比只运行 DIN-PLE baseline 与该固定最终模型。先使用同一最终配置加 --max-sessions 2000 做真实数据 smoke，再运行 400K profile；smoke 不是另一种模型尺寸。

两组的召回、粗排、候选 dense 特征和时间切分相同；最终模型额外将已观测历史的相邻时间间隔输入序列编码器。因此这组对比衡量最终方案整体效果，不能将差异归因于某一个模块或纯 backbone。真实效果尚未验证。

同时记录 `val/test_rough_weighted_recall@20` 和 `val/test_deep_minus_rough_weighted_recall@20`，复用已有 LambdaRank 分数直接生成各任务 Top-20，无需训练第三组。如果精排落后于该参考，也应如实报告。

batch_size 的 32 是 session 数，不是候选数；每个 session 的候选共享一份历史编码。该起始值未做 GPU 调优。

每 session 最多可能有 180 个粗排候选（3 × Top-60 的并集）；测吞吐时不能只用 60 个候选。候选数量扩展属于效率测试，不能代替模型质量 scaling。

该架构的宽度和深度仍可扩展，但本次只有一个尺寸，因此只报告基线与最终模型的结果，不声称验证了 scaling 趋势或 scaling law。测试集不参与模型选择。

复杂度应分别报告：历史自注意力约 O(L_h H² d + L_h H d²)，候选交叉注意力约 O(L_c C H d + L_c (C+H) d²)。共享历史避免逐候选重复编码历史；DIN 原本没有 H² 自注意力，不能以这项复杂度对比宣称相对 DIN 加速 30 倍。

候选局部交互增加约 O(C T² d + C T d²)，T=4；只在同一候选内部执行，池化后仍是每候选一个历史 Query。CPU 成本检查中 B=32、C=180、H=50 时，相对 v6，前向约增加 45%、前向加反向约增加 61%。这不能推断 GPU 性能或真实训练总耗时，详见本次审查报告。
