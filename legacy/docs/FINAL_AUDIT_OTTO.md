# OTTO 严格修订版审计说明

## 本次实际修订

1. 保留 OTTO 为唯一主数据集。
2. 增加 `src/retrieval/transition.py`，按 `(source_type, target_type, source_aid)` 分开学习 `click→cart`、`click→order`、`cart→order`，召回阶段保留源行为类型。
3. `ts` 在 loader 中统一转成秒；Covisitation 和 Transition 都使用秒为单位的时间衰减。
4. 全局切分按 session end 时间分配完整 Session，避免将所有跨越固定起始时间切点的 Session 一概丢弃；验证/测试 query 只在可观察前缀到达对应时间边界后参与评估。
5. 时间 OOF 只用 query 开始前已经结束的参考 Session；粗排 OOF 也过滤掉在当前 fold 起点仍未结束的先前 Session，避免其未来标签进入粗排训练。
6. LambdaRank 按 Session 分组，按 Click/Cart/Order 分别粗排并合并候选。
7. DIN/多任务模型的 early stopping 默认依据 Validation Weighted Recall@20；Test 不参与选 epoch。
8. 添加真实 OTTO popularity baseline、AutoDL 准备脚本、TransitionRecall 单元测试，以及 `full_no_transition.yaml` / `run_transition_ablation.sh` 控制变量消融入口。
9. 保留同秒事件原始顺序索引，避免秒级时间戳相同时转移方向因不稳定排序而改变。
10. `full.yaml` 设为用户指定的 400K profile：History TopK 80、Merged TopK 500、Transition TopK 100、epochs 15、negative ratio 20、patience 5、loss weights `[1,1,1]`。
11. 为 400K profile 降低候选表内存：安全时将 ID 压到 int32、特征压到 float32、Dataset 只保留元数据/标签，并默认不保留重复的全量候选 DataFrame。
12. AutoDL 准备脚本避免覆盖镜像的 CUDA PyTorch；支持手动上传训练数据或通过 Kaggle API 下载。
13. 粗排器默认限制为 4 个 CPU 线程，smoke profile 减少树数和 OOF folds；`run_full.py` 在缺少 Parquet 引擎时退回 CSV 保存预测。

## 不声称已验证的事项

- 当前环境未提供真实 OTTO `train.jsonl`，所以本次没有重新计算真实数据指标。已用合成 JSONL 验证 `run_full.py` CLI 和保存流程，但这不是真实 OTTO 结果。
- `EXPERIMENTS.md` 的数字是用户之前提供的历史结果，不是本次代码复现结果。
- 400K profile 的完整运行时间和峰值内存依赖 AutoDL 实例配置，必须先跑 smoke 再估算。
- 旧实验的 Test 指标曾用于比较 E1–E5，因此在冻结新配置后需要新的最终时间留出集，才能报告独立最终结果。
- OTTO 本身没有曝光日志，不应将候选集 PR-AUC 描述为真实 CTR/CVR。

## 推荐验收顺序

```bash
python -m compileall -q src scripts
pytest -q
python scripts/run_demo.py
python scripts/verify_real_data.py --data data/train_sample_400000.jsonl --max-sessions 10000
python scripts/run_full.py --config configs/real_smoke.yaml
```
