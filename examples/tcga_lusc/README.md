# TCGA-LUSC 差异表达与功能富集分析（完整生信案例）

由 BioAgent 自主规划并完成的真实生信分析案例：基于 TCGA-LUSC bulk RNA-seq 计数数据，
完成 Tumor vs Normal 差异表达分析（DESeq2）、GO 功能富集（BP/CC/MF）、可视化与 HTML 报告。
本案例为 GitHub 展示与实习简历准备，重点展示完整 Agent 工作流与科学分析成果。

## 科学结果一览（真实历史运行产物，已核验）

- **样本**：16 例（Tumor 8 / Normal 8），来自 64 例候选样本经样本匹配与质量控制后选定。
- **差异表达**：DESeq2（Wald + apeglm LFC 收缩），阈值 `padj < 0.05` 且 `|log2FC| ≥ 1`，
  共 **6,990** 个显著差异基因（上调 3,729 / 下调 3,261，Ensembl 基因水平；
  映射 ENTREZ 后 3,096 / 2,783 用于富集）。
- **GO 富集**：BP/CC/MF × up/down 共 **1,372** 个显著 term（enrichGO，BH 校正）。
  - 上调 top：DNA 复制（BP）、免疫球蛋白复合物（CC）、染色质结构组分（MF）。
  - 下调 top：血管生成（BP）、胞外包被结构（CC）、肌动蛋白结合（MF）。
- **KEGG 富集**：历史运行中**不可用**（见下方说明），如实记录、未虚构。

![火山图](figures/volcano.png) ![PCA](figures/pca.png)

## 目录结构

| 目录 | 内容 |
|---|---|
| `data/` | 输入数据（counts / metadata / 样本清单） |
| `code/` | 真实分析 R 脚本（DESeq2 / GO-KEGG / 可视化 / QC）+ 复现入口 `reproduce.py` |
| `results/` | DESeq2 结果表、GO/KEGG 结果表、enrichment_summary |
| `figures/` | 火山图、热图、PCA、GO 富集图（历史产物 + 复现生成） |
| `reports/` | 完整 HTML 分析报告（历史产物 + 复现生成） |
| `workflow/` | 任务规划（plan）与执行摘要（execution_summary） |
| `provenance/` | 产物来源清单与量化指标 |

## 分析流程

1. **数据读取、样本匹配与质量控制** — 关联 counts / metadata / 样本清单，确定 16 例分析样本，
   gene_id 去版本号去重，VST PCA 与 QC 图。
2. **DESeq2 差异表达** — `~group` 设计，Tumor vs Normal，预过滤 `count≥10`，
   Wald 检验 + apeglm 收缩，`padj<0.05 & |log2FC|≥1`。
3. **GO BP/CC/MF 富集** — `enrichGO`（org.Hs.eg.db，ORA，BH 校正）。
4. **KEGG 富集** — 尝试在线 REST + 内部 KEGG.db，均不可用，空表如实记录。
5. **可视化** — 火山图、Top DE 基因热图、PCA、富集点图/柱图。
6. **HTML 报告** — 完整分析报告。

## 复现入口（一次性执行）

```bash
cd examples/tcga_lusc
pip install pandas numpy matplotlib   # 依赖
python code/reproduce.py               # 读取产物 → 核验 → 绘图 → 生成报告
```

`reproduce.py` **不重新运行 DESeq2/GO**（真实结果已在 `results/`），不调用任何 LLM；
它读取历史产物、核验科学指标（12 项断言）、重新生成火山图/热图/PCA/富集图，并输出
`reports/reproduced_report.html` 与 `provenance/reproduction_metrics.json`。
热图与 PCA 使用 `log2(counts+1)` 归一化（仅可视化；历史报告用 DESeq2 VST），已在图中标注。

## 真实分析代码

`code/` 下为历史运行实际执行的 R 脚本（从执行回执中提取，未改写）：

- `input_qc_alignment.R` — 数据读取与 QC
- `differential_expression.R` — DESeq2 差异表达（含参数与输出清单）
- `go_kegg_enrichment.R` — GO/KEGG 富集与 summary
- `viz_report.R` — 热图与火山图

软件依赖（历史运行环境）：R 4.2.2、DESeq2 1.38.3、clusterProfiler 4.6.2、apeglm、org.Hs.eg.db、
ggplot2、pheatmap、jsonlite（见 `reports/LUSC_analysis_report.html` 元信息）。

## 量化指标

见 `provenance/metrics.json`（历史口径）与 `provenance/reproduction_metrics.json`（复现口径）。
摘要：

- 全任务 12 个 run 累计 13,259.9 秒；最终成功运行 1,978.2 秒。
- 模型调用 200 次（全任务）/ 53 次（最终运行），总 token 7,793,171。
- 代码执行 50 次（成功 30 / 失败 20）；人工确认 `await_decision` 69 次。

## 如实说明（不虚构）

- **KEGG 不可用**：历史运行环境网络隔离（rest.kegg.jp 不可达）且未安装 KEGG.db，
  KEGG ORA 未评估，输出空表并明确标注为「非流程失败」。
- **多次运行**：该任务经 12 次运行/重试才完成（主要耗时在 R/Bioconductor 依赖准备），
  未虚构「单次一次通过」证据。首次运行未使用 Memory 历史检索，仅记忆保存。
- **数据来源**：TCGA-LUSC（GDC STAR - Counts，GENCODE v36），开放访问、去标识（TCGA barcode）。
- 复现脚本的 PCA/热图用 `log2(counts+1)` 重算以便在纯 Python 环境可视化，与历史报告
  （DESeq2 VST）的归一化方式不同，已明确标注；差异表达与富集结果本身未经任何改动。
