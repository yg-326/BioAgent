# 已对齐序列差异比较

## Metadata
**Authors**: BioAgent adaptation of BIOMNI contributors
**Description**: 已对齐 DNA、RNA、蛋白质序列的替换比较；find_sequence_mutations；aligned substitution comparison。
**Commercial Use**: See LICENSE.biomni (Apache-2.0) and THIRD_PARTY_NOTICES.md

## Overview
已对齐 DNA、RNA、蛋白质序列的替换比较；find_sequence_mutations；aligned substitution comparison。

## 前置条件与限制
用户上传或提供两条已经对齐的序列。该工具不做序列比对、基因组变异检测、致病性判断或插入缺失检测。
去掉空白、统一大写后，两条序列必须非空、等长，最多 10000 列；允许英文字母、缺口 `-` 和蛋白质终止符 `*`。
如输入是 FASTA，先读取目标记录，去掉 `>` 标题行，不要把整份 FASTA 作为序列参数；多记录文件需先明确要比较的记录。
`query_start` 是第一列的 1-based 标签，默认 1；带缺口时列编号不能冒充基因组或无缺口残基坐标。

## 执行流程
1. 读取本次任务授权的上传文件，确认参考序列、查询序列、既有比对方式及坐标起点。
2. 调用 `find_sequence_mutations(query_sequence=..., reference_sequence=..., query_start=1)`。
3. 保存完整 JSON 结果，向用户说明比较的是替换；缺口列会跳过并单独计数。
4. 输入不等长时，停止并请求已有比对结果，不截断较长序列、不自动下载数据。

```python
result = find_sequence_mutations(query_sequence="ACGT", reference_sequence="AGGT")
assert result["mutations"] == ["G2C"]
```

## 结果检查
核对 `success`、`alignment_columns`、`skipped_gap_columns` 和 `coordinate_system`。
`G2C` 表示第 2 个比对列从参考 G 变为查询 C；没有替换不能等同于没有插入缺失。
需要 indel 或真实基因组变异分析时，应选择其他适用工具，不将本工具结果扩展解释。

## 来源
改编自用户提供 BIOMNI 的 `biomni/tool/molecular_biology.py::find_sequence_mutations` 及对应工具 Schema。
原始示例坐标与返回值不一致，原函数还会截断不等长输入；此适配纠正示例并拒绝静默截断。
