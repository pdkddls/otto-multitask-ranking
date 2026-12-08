# 2026-10-07 修改记录

本次针对多目标推荐项目完成以下修订：

- 修正 OTTO next-click ground truth；
- 修正 Recall@K 官方分母；
- 验证粗排禁用正样本强制补回；
- 训练多路召回改为 session OOF；
- LightGBM 粗排升级 LambdaRank；
- PLE 升级为多层 CGC；
- 新增嵌套 Parquet OTTO loader；
- 新增官方 OTTO Kaggle 下载脚本；
- 新增真实数据校验脚本；
- 新增真实数据 reservoir session 抽样脚本；
- 新增 `configs/real_smoke.yaml`；
- 更新 README 和项目检查报告；
- 单元测试从 3 个扩展到 6 个。

验证：

```text
pytest -q
6 passed
```

端到端 synthetic smoke test 已通过。Synthetic 指标仅用于工程检查，不作为真实 OTTO 实验结果。
