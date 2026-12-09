# 代码和证据的来源

| 本目录 | 来源和用途 |
|---|---|
| `code/classic` | `unified_v1_noextra_rooted_site_pilot/source` 的历史实现，用于六个 ChEMBL 任务及 BSLT16。 |
| `code/adaptive` | v013 源码快照中的实现，自适应面板使用这个版本重新生成 `CHEMBL1131001` 的提示。 |
| `code/candidate` | v016 源码快照中的复核、化学特征、基线训练与打分实现。运行时由本目录入口传入数据路径和 API 配置。 |
| `evidence/panel` | 按任务归档的原始 API 回复、请求哈希和调用元数据。JSONL 压缩文件每行代表一次 Chat Completions 调用。 |
| `evidence/ml` | 比较所需的历史逐折模型输出和超参数、原始记录的固定特征配置。 |
| `results/v016` 与 `results/support_triage` | 冻结的 v016 输出和复核原始请求、回复及审计。 |

原始实验的 JSON 和源码保留了一些旧位置，便于在项目中追溯版本。本包的复现入口通过包内路径读取这些文件。归档副本中的 `run_reference_llm.py` 从运行配置获取本机网关密钥。历史 v016 源码清单记录原项目快照，包内入口脚本记录了如何组合这些源文件。[包内文件校验和](../SHA256SUMS.txt)
