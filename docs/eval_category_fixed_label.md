# 固定标签类别评测规范

本文档整理 `evaluate_category_fixed_label.py` 中与模型实现无关的评测口径，用作检查其他 baseline 的统一基准。

## 1. 评测任务

给定一条反应，模型需要从完整候选类别集合中返回得分最高的 Top-K 个类别。每条反应的真值类别由反应类型固定指定：

| 反应类型 | 固定真值类别 | 真值数 |
| --- | --- | ---: |
| Suzuki | Catalyst、Ligand、Base、Solvent | 4 |
| Buchwald | Ligand、Additive、Base、Solvent | 4 |

真值不从单条样本的条件字段中动态提取。预测类别与真值类别采用忽略大小写的精确字符串匹配，不做别名或语义映射。

## 2. 评测输入

### Suzuki

只读取 `positive.Reactant` 和 `positive.Product` 中非空的 SMILES，并分别按原始列表顺序使用 `.` 拼接：

```text
reactant_1.reactant_2...>>product_1.product_2...
```

不向模型提供 Catalyst、Ligand、Base、Solvent 等条件信息。Reactant 或 Product 中没有有效 SMILES 时，该样本视为无效。

### Buchwald

原始反应格式为：

```text
reactants>agents>products
```

评测时丢弃 agents，输入转换为：

```text
reactants>>products
```

反应物或产物为空、或者原始字符串不能被解析为三段时，该样本视为无效。

### 样本截取

若设置 `max_samples_per_type=M`，Suzuki 和 Buchwald 各自按文件顺序最多读取前 M 条有效的非空 JSONL 记录，而不是两类合计读取 M 条。

## 3. Top-K 预测约定

对每条样本，在同一份完整候选类别集合上排序并选取得分最高的 K 个类别：

- 每条样本应返回恰好 K 个互异类别；
- 不使用类别得分阈值过滤预测；
- 不按反应类型预先缩小候选集合；
- 指标只使用类别排名和名称，类别分数的绝对值不参与计算；
- 若类别分数并列，baseline 应采用确定性的并列处理规则并予以说明。

设样本数为 N，样本 i 的真值集合为 Y_i，Top-K 预测集合为 P_i^K，则本评测中：

```text
|Y_i| = 4
h_i = |Y_i ∩ P_i^K|
```

其中 h_i 是样本 i 在 Top-K 中命中的真值类别数，范围为 0 到 `min(4, K)`。

## 4. 单样本指标

每条样本的真值覆盖率为：

```text
truth_coverage_i@K = h_i / |Y_i| = h_i / 4
```

它等价于该样本的多标签 Recall@K。

## 5. 汇总指标

### 基础计数

```text
num_samples = N
truth_hits = H = Σ_i h_i
truth_labels = T = Σ_i |Y_i| = 4N
```

### truth_coverage@K

所有真值标签的微平均覆盖率，即 micro Recall@K：

```text
truth_coverage@K = H / T = H / (4N)
```

### macro_truth_coverage@K

先计算每条样本的真值覆盖率，再对样本取平均：

```text
macro_truth_coverage@K = (1/N) × Σ_i (h_i / |Y_i|)
```

由于当前所有样本均有 4 个真值类别，因此它应与 `truth_coverage@K` 相等。

### precision@K

```text
precision@K = H / Σ_i |P_i^K|
```

当每条样本均返回恰好 K 个类别时：

```text
precision@K = H / (NK)
            = (4/K) × truth_coverage@K
```

默认 K=5 时：

```text
precision@5 = 0.8 × truth_coverage@5
```

### at_least_one_truth_hit_rate@K

Top-K 中至少命中一个真值类别的样本比例：

```text
at_least_one_truth_hit_rate@K = (1/N) × Σ_i 1[h_i > 0]
```

### all_truth_hit_rate@K

四个真值类别全部进入 Top-K 的样本比例：

```text
all_truth_hit_rate@K = (1/N) × Σ_i 1[h_i = 4]
```

当 K<4 时，该指标必然为 0。

## 6. 分组与总体统计

分别报告以下三组结果：

- Suzuki：仅使用 Suzuki 样本；
- Buchwald：仅使用 Buchwald 样本；
- overall：合并两类的全部样本后重新累计计数并计算指标。

`overall` 不是两个反应类型指标的无权算术平均。若两类样本数分别为 N_S 和 N_B，则比例指标的总体结果为：

```text
M_overall = (N_S × M_S + N_B × M_B) / (N_S + N_B)
```

## 7. Baseline 一致性检查

在数据、候选类别和 K 完全一致时，应满足：

```text
macro_truth_coverage@K = truth_coverage@K
precision@K = (4/K) × truth_coverage@K
all_truth_hit_rate@K ≤ truth_coverage@K ≤ at_least_one_truth_hit_rate@K
```

若任一关系不成立，应优先检查：

1. 是否对每条样本使用了相同的四个固定真值类别；
2. 是否始终返回 K 个互异类别；
3. precision、coverage 的分母是否正确；
4. overall 是否按全部样本重新聚合；
5. 输入中是否错误包含了 Buchwald agents 或反应条件信息；
6. 类别名称匹配及候选类别集合是否一致。
