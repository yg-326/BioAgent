# 产物来源与统计口径

## 产物来源

| 路径 | 来源 |
|---|---|
| `data/LUSC_counts.csv` | 输入数据 `test_data/prepared/LUSC/`（TCGA-LUSC，GDC STAR - Counts，GENCODE v36），开放访问、去标识 |
| `data/LUSC_metadata.csv` | 同上（样本表型/分组元数据） |
| `data/LUSC_analysis_samples.csv` | 同上（64 例候选样本清单，含 `included` / `group`） |
| `results/deseq2_*.csv` | 历史运行 DESeq2 步骤产物（从运行数据库文件存储提取，sha256 见 provenance.json） |
| `results/GO_*.csv` / `results/KEGG_*.csv` | 历史运行 GO/KEGG 富集步骤产物 |
| `results/enrichment_summary.json` | 历史运行 GO/KEGG 富集汇总 |
| `figures/volcano_plot.png`、`topDE_heatmap.png`、`go_bp_up_dotplot.png`、`pca_vst.pdf` | 历史运行 R 脚本实际生成的图（原 Agent 输出） |
| `figures/repro_*.png` | 由 `code/reproduce.py` 本次复现生成（log2(counts+1) 归一化） |
| `reports/LUSC_analysis_report.html` | 历史运行生成的完整 HTML 报告（pandoc，R 4.2.2 / DESeq2 1.38.3 / clusterProfiler 4.6.2） |
| `reports/reproduced_report.html` | 由 `code/reproduce.py` 生成 |
| `code/*.R` | 历史运行实际执行的 R 脚本（从 `bioagent_execution_receipts.request.code` 提取，未改写） |
| `code/reproduce.py` | 本次新建的复现入口 |

每个文件的 sha256 见 `provenance.json`。

## 统计口径

### 科学指标

- **样本数**：`data/LUSC_counts.csv` 的列（16 例）与 `data/LUSC_metadata.csv` 一致；
  8 例 Primary Tumor、8 例 Solid Tissue Normal。
- **基因数**：DESeq2 预过滤后 22,146 个 Ensembl 基因（去版本号、按基因合并）。
- **显著差异基因**：`padj < 0.05` 且 `|log2FoldChange| ≥ 1`（DESeq2 Wald，apeglm 收缩），共 6,990 个；
  其中上调 3,729 / 下调 3,261（Ensembl 基因水平）。
- **ENTREZ 映射**：6,990 个显著基因中 5,879 个映射到 ENTREZ（上 3,096 / 下 2,783），用于 GO/KEGG。
- **GO 富集**：enrichGO（org.Hs.eg.db，ORA，BH），`pvalue<0.05`、`qvalue<0.2`，
  universe 为预过滤基因的 ENTREZ 并集；term 数 = BP/CC/MF × up/down 之和（1,372）。
- **KEGG 富集**：不可用（网络隔离 + 缺 KEGG.db），term 数 0，如实记录。

### Agent 执行指标（历史口径）

从运行数据库表提取：`bioagent_runs`（运行/耗时）、`bioagent_model_calls`（模型调用/Token）、
`bioagent_execution_receipts`（代码执行回执）、`bioagent_http_events`（工作流事件/人工确认）。

- 全任务 = 12 个 run 累计；最终运行 = run_key `6588a27a…`。
- `await_decision` 节点事件数作为人工确认口径；`repairs` 字段作为自动修正口径。

### 复现指标

`code/reproduce.py` 运行时生成 `provenance/reproduction_metrics.json`，
记录核验通过的各项数值（样本数、基因数、显著基因数、GO/KEGG term 数）。
复现脚本**不重新运行 DESeq2/GO**，只读取 `results/` 中的真实结果并核验、绘图、生成报告。
