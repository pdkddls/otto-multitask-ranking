# 实习项目可写的创新点

## 推荐项目名称

**面向多路召回的可扩展多目标精排系统**

## 简历表述（待实验结果填入）

- 面向 OTTO 点击、加购、下单三目标，构建 History、Covisitation、ItemCF、Word2Vec、Popularity、Transition 六路召回与 LambdaRank 粗排的多阶段推荐系统。
- 将同一 session 的历史和候选组织成 request-level batch，使用 shared causal Transformer 编码历史，再通过 Candidate-to-History Cross-Attention 并行生成候选表示。
- 使用 Pre-Norm、RMSNorm、SwiGLU FFN 和 residual connection 构建 LLM-style 精排 backbone，并使用三个轻量任务头预测 clicks、carts、orders。
- 为历史事件引入因果的相邻行为时间间隔编码；将候选非序列特征投影为四个潜在 Token，在候选内部交互后汇聚为专属查询表示。
- 通过共享历史编码避免多候选重复编码历史，采用固定的 128 维、4 层历史编码、2 层候选交叉注意力配置，报告相同候选条件下的排序质量和计算开销。
- 通过时间 OOF 候选生成、会话前缀特征和 session-aware 负采样降低未来信息泄漏，并以官方加权 Recall@20 进行冻结测试评估。

## 不能直接写的表述

- 不要写“复现了 MTGR/RankMixer/OneTrans/HSTU”。当前只借鉴部分思路，没有实现这些模型完整的网络、训练系统或 HSTU 时间注意力偏置。
- 不要写“使用了 ChatGPT/LLM 预训练权重”。当前 unified backbone 是 LLM-style Transformer，训练目标仍是 OTTO 多目标排序。
- 不要写“性能提升 X%”，除非在相同切分、特征和召回候选下完成基线与最终模型对比并保存结果。
- Cross-Attention 和共享历史编码属于已有通用机制；项目贡献可表述为面向 OTTO 的结构改造与验证，不应仅凭组合通用模块宣称原创架构。

## 仅做基线与最终模型对比

1. 特征一致的 DIN-PLE 基线（`din_ple_baseline.yaml`）；
2. Request-level Unified Ranker 最终模型；

最终模型只使用 `request_unified.yaml` 一个配置。架构可扩展，但没有多规模实验，因此不把结果表述为已验证 scaling law。

主要报告 `weighted Recall@20`，并同时报告 clicks、carts、orders 三个任务的 Recall@20，避免只挑选单个任务结果。

同时复用已有 LambdaRank 分数记录粗排直接取 Top-20 的结果，不另训第三组。本次仅通过软件和合成数据验证，不能写成新增模块带来了真实收益；合成演示中精排低于粗排，具体事实保留在审查报告中。
