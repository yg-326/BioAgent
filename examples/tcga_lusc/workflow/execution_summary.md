# 执行流程与量化指标

> 来源：历史运行数据库（`bioagent_runs` / `bioagent_model_calls` / `bioagent_execution_receipts`
> / `bioagent_http_events` / `bioagent_checkpoints`）提取。历史统计与本次案例复现指标分开记录。

## 工作流节点

实际运行经过以下节点（LangGraph 状态图）：

```
prepare → plan → plan_gate → capability_select → rag_route → context_prepare
        → dependency_prepare → generate → code_gate → execute
        → execution_diagnose → recovery_diagnose → step_check → await_decision
        → select_step → step_commit
```

- **Planner 规划与 Agent 协作**：`plan` / `plan_gate` / `capability_select` 生成任务计划、
  发现并选择能力与工具。
- **资源发现/选择/绑定**：`capability_select`（29 次事件）、`context_prepare`（26 次）、
  `rag_route`（27 次）。
- **人工确认**：`await_decision` 节点（全任务 69 次事件；最终运行 28 次）——提交待审代码或
  结果时暂停等待人工确认。
- **Environment Manager**：`dependency_prepare`（主要耗时节点，R/Bioconductor 依赖准备）。
- **Main CodeAct 代码生成与执行**：`generate`（34 次）→ `code_gate`（27 次）→ `execute`（19 次）。
- **Recovery 诊断与修正**：`execution_diagnose`（20 次）、`recovery_diagnose`（1 次）。
- **Memory / Know-how / MCP**：首次运行未做 Memory 历史检索，仅记忆保存；Know-how 注入了
  `computational-rna-counts-genes`（limma-voom 教程保守提取，用作方法参考）；RAG 用于资源/知识路由。

## 模型调用与 Token

| 口径 | 模型调用次数 | 输入 token | 输出 token | 总 token |
|---|---|---|---|---|
| 全任务（12 个 run 累计） | 200 | 7,289,470 | 503,701 | 7,793,171 |
| 最终成功运行 | 53 | 2,541,488 | 159,513 | 2,701,001 |

模型：`deepseek-flash`（全部角色）。

## 代码执行与自动修正

- 全任务代码执行回执：**50 次**（成功 30 / 失败 20）。
- 最终运行各步骤 attempts / repairs：

| 步骤 | 状态 | 尝试次数 | 自动修正 |
|---|---|---|---|
| data_qc_plan | 完成 | 2 | 1 |
| differential_expression | 完成 | 5 | 4 |
| go_kegg_enrichment | 完成 | 1 | 0 |
| viz_report | 末次快照进行中 | 3 | 1 |
| process_audit | 待办 | 1 | 0 |

- 人工确认：全任务 `await_decision` 69 次（`paused` 108 次）；最终运行 28 次。

## 执行耗时

- 全任务累计有效耗时：**13,259.9 秒（约 3.7 小时）**。
- 最终成功运行：**1,978.2 秒（约 33 分钟）**。
- 耗时主要来自 `dependency_prepare`（R/Bioconductor 依赖准备与安装）。

## 科学结果（已核验）

| 指标 | 数值 |
|---|---|
| 样本数（Tumor / Normal） | 16（8 / 8） |
| 预过滤后基因数 | 22,146 |
| 显著差异基因（padj<0.05 且 \|log2FC\|≥1） | 6,990 |
| 上调 / 下调 | 3,729 / 3,261（Ensembl；ENTREZ 3,096 / 2,783 用于富集） |
| GO 富集 term 数（BP/CC/MF × up/down） | 1,372 |
| KEGG 富集 | 0（不可用：网络隔离 + 缺 KEGG.db） |

## 复现口径

本次案例的复现指标由 `code/reproduce.py` 生成（`provenance/reproduction_metrics.json`）：
读取产物 → 结果核验 → 绘图 → 报告，一次性执行成功，全部核验通过。
