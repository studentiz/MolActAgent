# 数据和测试划分

每个 CSV 是一个二分类任务。`canonical_smiles` 用字符串表示分子的结构，包含数据中已记录的立体信息。`class_label` 是当时冻结的实验类别，`active` 为正类。行顺序参与定义测试折，第一条记录为 `fold=0, sample_id=C01`。复现程序会校验每个文件的 SHA‑256、分子数和类别计数。[输入清单](../data/input_manifest.json)

| CSV 文件 | 实验端点 | 对应 ChEMBL assay | 活性 / 非活性 |
|---|---|---|---:|
| `CHEMBL5727467.csv` | 多巴胺 D2 受体活性 | CHEMBL5734737 | 3 / 4 |
| `CHEMBL1137856.csv` | IKr 钾通道抑制 | CHEMBL827807 | 11 / 38 |
| `CHEMBL1136294.csv` | 人 PPARγ 体外结合 | CHEMBL759453 | 8 / 12 |
| `CHEMBL1136170.csv` | 人 PPARγ 体外结合 | CHEMBL759452 | 8 / 9 |
| `CHEMBL1134689.csv` | 克隆的人 μ 阿片受体结合 | CHEMBL757823 | 17 / 7 |
| `CHEMBL3393026.csv` | 人 μ 阿片受体配体置换 | CHEMBL3395052 | 8 / 7 |
| `CHEMBL1131001.csv` | 人红细胞乙酰胆碱酯酶抑制 | CHEMBL644099 | 4 / 2 |
| `BSLT16.csv` | 卤虫致死活性 | 原研究实验 | 6 / 10 |

ChEMBL 文件名沿用原基准中使用的文献记录编号。表中的 assay 编号定位实验记录，七项的 `IC50` 以 nM 保存。`data/measurements.json` 保存连续 pChEMBL、对应 assay、活性记录 ID、分子 ID、端点类型、关系符和单位。文件中的 `row` 从 0 开始，对应 CSV 的数据行。七项任务中，实测 `pChEMBL ≥ 7` 与原始类别标签相符。评估读入原 CSV 标签，连续值只给当折允许使用的训练参照。BSLT16 直接使用原研究的活性类别，包内的连续 pChEMBL 表只覆盖 ChEMBL 七项。[实测记录](../data/measurements.json) · [来源与 assay 配对](../provenance/chembl-source-assays.md)

留一交叉验证（LOOCV）把每个分子轮流留出一次。以 17 个分子的 `CHEMBL1136170` 为例，预测 C05 时其余 16 个分子构成训练池。程序按规范 SMILES 排除整个待测分子组，排除该分子的实测活性，然后在同一个 assay 的训练池内检索参照。同属 PPARγ 的两个任务是两个独立实验。对 `CHEMBL3393026` 应按确认的 μ 受体 assay 解释，后者与历史文献描述中的 ORL‑1 标注有出入。离线回放沿用历史提示的措辞，实验端点以上表的匹配记录为准。模型比较在相同分子及划分上进行，参考条数来自该折的训练池。

BSLT16 的 16 折是同一批有实测标签的分子做留一评估。论文中 12 个参考分子预测 4 个新化合物的实验是另一项评估，应分别引用。
