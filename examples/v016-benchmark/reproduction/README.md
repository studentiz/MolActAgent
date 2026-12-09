# MolActAgent v016 复现包

化学家通常只有少量化合物的实测活性，需要判断下一批优先验证哪些候选。MolActAgent 先从同一实验中找出与候选最相近的已测活性和非活性分子，再把结构差异、理化性质和可用的实测活性整理给大语言模型（LLM）。模型结合两类参照做判断，程序保留参照分子、原始回复和最终投票记录。

v016 加了一步针对外推的复核。如果训练集中活性分子通常有同骨架、同关键位点的活性参照，但某个候选缺少这种直接支持，初判 `active` 就进入三票复核。以 `CHEMBL1136170` 的 C05 为例，最相似的活性参照与它的连接链长度不同，训练记录里没有覆盖这项变化的活性分子。初判为 `active`，3 次复核均判为 `inactive`。化学家可以据此追踪这个候选为何被降低测试优先级，并核对证据来自哪些参照。[方法与消融](docs/method.md) · [数据与标签](docs/data.md)

## 先复现归档结果

只需复制本目录。用 Python 3.12 安装一次依赖后，从任意位置都可运行。以下命令假定终端已进入本目录。依赖安装使用 PyPI，后续离线复现无需 Magpie、ChEMBL 下载、API 密钥或原项目。

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
shasum -a 256 -c SHA256SUMS.txt
.venv/bin/python -B reproduce.py --output replay-v016
~~~

Linux 可用 `sha256sum -c SHA256SUMS.txt` 校验。`--output` 指向一个新目录。重复操作时换个输出名。首轮会重算结构比较，通常需要几分钟，进度写入输出目录的 `panel_classic.log` 和 `panel_adaptive.log`。

离线入口从冻结的分子 CSV 出发，重算每折训练池、结构特征和参考面板，重新生成首轮提示。805 个请求逐一通过历史哈希后，程序把保存的原始回复交给原来的解析和投票代码，再计算全部 154 折的复核条件并回放 12 条复核回复。程序还从折外预测重算 ML 排名，用保存的折内超参数重训报告中的 ML 对照，并对 6 张归档表逐行校验。

成功时，输出目录中的 `verification.json` 显示 `archived_result_reproduced: true`。其中有请求数量、触发的折、重训核对数和指标。逐分子类别要求完全一致，表格浮点值的绝对误差上限为 `1e-12`。失配时程序报告差异并以非零状态退出，具体日志保存在本次输出目录。

这套命令已在改名后的独立副本中验证，环境为 Apple Silicon macOS 和全新安装的 Python 3.12.12 环境。验收拦截了对原项目文件的读取，离线代码禁用网络调用。805 条首轮请求哈希、12 条复核回复、154 个最终预测、6 张结果表均通过校验。报告中的最强 ML 和嵌套选择器合计有 308 条预测重新训练核对通过。[验收记录](provenance/reproduction_verification.json)

## 归档成绩

| 数据集 | 分子数 | v016 BAcc | v016 MCC | 最强已存 ML（BAcc / MCC） | 按 BAcc 判定 |
|---|---:|---:|---:|---|---|
| CHEMBL5727467 | 7 | 0.7500 | 0.5477 | kNN（0.5417 / 0.0913） | 胜 |
| CHEMBL1137856 | 49 | 0.6411 | 0.2512 | PCA/NCA 1NN（0.6483 / 0.2967） | 负 |
| CHEMBL1136294 | 20 | 0.9583 | 0.9027 | kNN（0.9167 / 0.8165） | 胜 |
| CHEMBL1136170 | 17 | 0.9375 | 0.8874 | SVM（0.8819 / 0.7639） | 胜 |
| CHEMBL1134689 | 24 | 0.7269 | 0.4763 | 随机森林（0.6849 / 0.4510） | 胜 |
| CHEMBL3393026 | 15 | 1.0000 | 1.0000 | 训练折内选择器（0.9286 / 0.8729） | 胜 |
| CHEMBL1131001 | 6 | 1.0000 | 1.0000 | 逻辑回归（1.0000 / 1.0000） | 平 |
| BSLT16 | 16 | 1.0000 | 1.0000 | kNN（0.9500 / 0.8783） | 胜 |

七个 ChEMBL 数据集宏平均 BAcc/MCC 为 **0.8591 / 0.7236**，BSLT16 为 **1.0000 / 1.0000**。全部 154 个分子都有判定。对逐任务最强已存 ML 为 **6 胜、1 平、1 负**，唯一负项 BAcc 差 −0.0072。对预设的训练折内 ML 选择器为 8 胜。

复核门槛和提示是在检查原八项错例后确定的，分数属于开发集。门控触发的四个分子全在 `CHEMBL1136170`，12 票均为 `inactive`。保留第一轮 LLM、触发门控后直接判 `inactive` 的对照与 v016 在 154 个分子上完全一致。这批结果无法量出复核 LLM 的额外分类收益。冻结的外部验证任务仍待评估。

## 查看输出

| 想检查什么 | 归档文件 | 复现输出 |
|---|---|---|
| 每个分子的真实类别、预测、置信度和复核标记 | [逐分子预测](results/v016/molecule_predictions.csv) | `molecule_predictions.csv` |
| Accuracy、BAcc、MCC、精确率、召回率、特异性、各类 F1、ROC AUC、AP、混淆计数及弃权 | [完整指标和消融](results/v016/full_metrics_audit.csv) | `full_metrics_audit.csv` |
| 最强 ML 的方法、逐任务差值、胜平负 | [ML 对比](results/v016/candidate_vs_broader_ml_audit.csv) | `candidate_vs_broader_ml_audit.csv` |
| 每折门控是否触发及直接参照是否存在 | [支持度审计](results/v016/support_density_audit.csv) | `support_density_audit.csv` |
| 模型看到的提示、原始回复和 API 元数据 | [复核记录](results/support_triage/requests) · [首轮来源](provenance/input_and_checkpoint_sources.json) | `panel_*/request_audit.jsonl.gz` 和 `review_requests/` |

## 重新调用模型

已有可用的本机 Magpie 网关时，可以按同一协议对全部 154 折重新采样。将 `MOLACTAGENT_API_KEY` 设为你的网关访问密钥，输入下面的命令。首轮对每折安排五次面板判断，部分折还有结构专项判断或格式重试。复核只在当次首轮预测满足门控时启动，调用量随当次输出变化。

~~~sh
export MOLACTAGENT_API_KEY='你的本机网关密钥'
.venv/bin/python -B reproduce.py --live --output live-v016
~~~

使用 `http://127.0.0.1:3425/v1` 的 OpenAI 兼容 Chat Completions，路由为 `group/deepseek-free`，温度为 0，`max_tokens=16384`。历史记录只披露路由组，具体后端未知。实时入口保存新回复和审计信息，动态路由和生成差异都可能使新预测与表中数值不同。归档成绩用前面的离线入口验证。
