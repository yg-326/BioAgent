# 任务规划（Planner）

> 来源：历史运行 Planner 生成的计划（`bioagent_runs.state.plan`，最终运行 revision 2）。
> 此处为忠实摘录，未改写统计方法与结论。

## 目标

基于用户上传的 TCGA-LUSC bulk RNA-seq 计数数据，完成 Tumor vs Normal 差异表达分析
（DESeq2 + apeglm LFC 收缩）、GO（BP/CC/MF）与 KEGG 过度富集分析，产出表格、图形与
HTML 可视化报告；并基于后端真实运行记录生成执行过程审计与评估报告（区分生信问题与
系统实现问题），不虚构任何记录或结果。

## 计划步骤

### 1. data_qc_plan — 数据读取、样本匹配与质量控制
- 输入：`LUSC_counts.csv`、`LUSC_metadata.csv`、`LUSC_analysis_samples.csv`
- 关联 sample_id，选择 `plan_id=='primary'` 且 `included==TRUE` 的样本；
  若 `included` 列不可解析，回退到 metadata 的 16 例并显式记录告警。
- 断言：counts 矩阵列名与所选 sample_id 完全一致、无重复列、无 NA、非负整数、gene_id 唯一。
- gene_id 去除 Ensembl 版本后缀并检查去重，保存映射表。
- CPM/logCPM 与 DESeq2 `vst(blind=TRUE)` 做样本 QC：PCA（按 group 着色）、相关性热图、logCPM 密度图。
- 输出 QC 汇总 JSON（样本数、分组数、基因数、去重后基因数、每样本库大小、离群样本提示）。
- 不自动剔除样本，离群仅记录并交由后续判断。

### 2. differential_expression — DESeq2 差异表达
- 设计 `~group`，参考水平 Normal，对比 `group: Tumor vs Normal`。
- 预过滤：count ≥ 10 在 ≥ min_group_size 个样本中。
- DESeq2 Wald 检验 + `lfcShrink(type="apeglm")`。
- 判显著阈值：`padj < 0.05` 且 `|log2FoldChange| >= 1`。
- 输出：全基因结果表、shrunken 结果表、显著基因表、VST 表达矩阵、
  Ensembl→ENTREZ/SYMBOL 映射、up/down/universe ENTREZ 列表、汇总 JSON、PCA/MA/dispersion/p-value 图。

### 3. go_kegg_enrichment — GO / KEGG 富集
- GO：`enrichGO`（org.Hs.eg.db，keytype=ENTREZID），BP/CC/MF，BH 校正，
  `pvalue<0.05`、`qvalue<0.2`，ORA，universe 为预过滤基因映射的 ENTREZ 并集。
- KEGG：`kegg_organism=hsa`，优先在线 REST，回退内部 KEGG.db 数据。
- 输出：GO_*_up/down.csv（6 份）、KEGG_up/down.csv、富集点图/柱图 PDF、enrichment_summary.json。

### 4. viz_report — 可视化与报告
- 读取 VST 矩阵 + shrunken 结果 + 显著基因表。
- Top DE 基因热图（VST z-score，截断 ±2.5）、火山图（shrunken LFC vs -log10 padj）。
- 生成 HTML 分析报告。

### 5. process_audit — 执行过程审计（暂缓）
- 基于真实运行记录生成审计与评估报告；本次案例未包含该步，相关异常与架构修改另存。
