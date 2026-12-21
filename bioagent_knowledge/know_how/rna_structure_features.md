# RNA 二级结构统计

## Metadata
**Authors**: BioAgent adaptation of BIOMNI contributors
**Description**: RNA dot-bracket 二级结构、碱基对、茎和发夹统计；analyze_rna_secondary_structure_features。
**Commercial Use**: See LICENSE.biomni (Apache-2.0) and THIRD_PARTY_NOTICES.md

## Overview
RNA dot-bracket 二级结构统计；analyze_rna_secondary_structure_features；base pairs、stems、hairpins。

## 前置条件与限制
必须已有 RNA 二级结构，采用嵌套 dot-bracket 表示，只允许 `.()[]{}`，长度 1–2000。
该工具不预测折叠，不支持交叉配对或伪结，不计算热力学自由能。
可选序列仅使用 A/C/G/U/N，去空白后与结构等长；配对符号是输入结构，不代表工具验证了真实碱基配对。
若上传文件包含 FASTA 标题或多个记录，先解析记录，再分别取出序列与结构，不把文件原文直接传入。

## 执行流程
1. 从本次任务授权文件中读取已有结构和可选序列，确认序列来源与结构预测方法。
2. 调用 `analyze_rna_secondary_structure_features(dot_bracket_structure=..., sequence=...)`。
3. 保存 JSON，报告碱基对总数、成对/未配对碱基、茎数量和最长茎；发夹统计只包含内部全为点的闭合区域。
4. 不平衡括号或长度不符时修正输入，不能丢弃括号或拼接无关序列。

```python
result = analyze_rna_secondary_structure_features("(((...)))", "GGGAAACCC")
assert result["total_base_pairs"] == 3
assert result["hairpins"][0]["unpaired_bases"] == 3
```

## 结果检查
`paired_bases + unpaired_bases == length`，`paired_bases == 2 * total_base_pairs`。
输出位置使用 0-based，`energy_estimated` 必须为 false。
`(((...)))` 应得到 1 个长度为 3 的茎、1 个含 3 个未配对碱基的发夹。
不能根据这些描述性统计直接推断结构稳定性或生物学功能。

## 来源
改编自用户提供 BIOMNI 的 `biomni/tool/biochemistry.py::analyze_rna_secondary_structure_features` 及工具说明。
保留已有结构的统计思路；修正发夹计数，返回结构化字段，删除原函数仅供示意的简化能量估算。
