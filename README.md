# BioAgent

完整开源、自托管的生物信息学 Agent。前端、后端、Planner/Main CodeAct、Memory、Know-how/RAG、MCP、EnvironmentManager、隔离执行与恢复机制使用同一套源码和 Docker 构建流程，采用 Apache-2.0。

用户通过预构建镜像和 Docker Compose 独立运行，不需要安装完整 Python、R 或生信开发环境。模型 API、MCP 和计算资源由部署者配置；账号、文件、任务、记忆与运行数据保存在自己的环境。

当前为 Development Preview（v0.1.0-alpha）：前后端与 Agent 源码完整公开，但真实 BGE/Reranker 权重加载、独立 Linux 主机部署与真实生信端到端任务尚未验收，不作为生产发行。第三方协议全文不随源码分发，其来源引用见 `bioagent_knowledge/protocol_citations.json`。

- [架构](docs/product/architecture.md)
- [Docker 部署](docs/product/deployment.md)
- [账号、模型与服务配置](docs/product/configuration.md)
- [持久化与升级](docs/product/upgrade.md)
- [第三方许可核查](docs/product/licenses.md)
- [贡献代码](CONTRIBUTING.md)
- [源码与镜像发布流程](release/RELEASING.md)

## 完整生信案例：TCGA-LUSC 差异表达与富集分析

[`examples/tcga_lusc/`](examples/tcga_lusc/) 展示了一个由 BioAgent 自主规划并完成的真实生信分析任务：
基于 TCGA-LUSC bulk RNA-seq 计数数据，完成 Tumor vs Normal 差异表达分析（DESeq2）、
GO（BP/CC/MF）功能富集、可视化与 HTML 报告。

**科学结果**（真实运行产物，可核验）：

- 16 例样本（Tumor 8 / Normal 8），22,146 个基因，**6,990 个显著差异基因**（`padj<0.05` 且 `|log2FC|≥1`）。
- **1,372 个 GO 富集 term**（BP/CC/MF × up/down，enrichGO / BH 校正）。
- 完整 HTML 分析报告与火山图、热图、PCA、富集图。

![火山图](examples/tcga_lusc/figures/volcano_plot.png)
![PCA](examples/tcga_lusc/figures/repro_pca.png)

**可复现入口**（读取历史产物 → 结果核验 → 绘图 → 报告，不调用 LLM）：

```bash
cd examples/tcga_lusc
pip install pandas numpy matplotlib
python code/reproduce.py
```

**Agent 执行指标**（历史运行，如实记录）：全任务 12 次运行累计 13,259.9 秒；模型调用 200 次、
总 token 7,793,171；代码执行 50 次（成功 30 / 失败 20）；人工确认 69 次。详见
[`examples/tcga_lusc/workflow/execution_summary.md`](examples/tcga_lusc/workflow/execution_summary.md)。

## 开发与本地构建

开发者可用 Python 3.11+ 安装 `pip install -e ".[api,website,models,background,execution,documents,test]"`，前端在 `frontend` 中运行 `npm ci` 和 `npm run build`。仅运行修改所需测试，不使用真实用户数据作为夹具。

正式源码候选通过 `python release/source.py export NEW_DIRECTORY` 从同一源码树生成，排除历史数据、凭据、本地配置和构建缓存。随后 `python release/build.py NEW_DIRECTORY BUILD_LOG_DIRECTORY` 仅构建本地镜像，不推送。发布前还需要真实部署验收和第三方许可证审查。

开源不改变源码哈希、环境身份、安全授权和恢复契约。项目许可不覆盖第三方文档、权重和依赖的独立许可。历史分析任务及数据不随源码公开。
