# 许可与第三方分发核查

BioAgent 完整项目源码采用 Apache-2.0，包括前后端、Agent、执行与部署代码和测试。
保留 LICENSE、NOTICE、LICENSE.biomni 和 THIRD_PARTY_NOTICES.md；改编来源和改动说明不删除。
Apache-2.0 不会重新许可依赖、模型权重或收集的第三方资料。

| 组件/材料 | 已确认来源与当前处理 |
|---|---|
| BIOMNI 改编代码 | [上游 Apache-2.0](https://github.com/snap-stanford/Biomni/blob/main/LICENSE)；保留原许可与改动说明。 |
| 两份原始 Know-how 文档 | 文档自身 Metadata 标注 CC BY 4.0；保持作者、引用和来源，不能覆盖为 Apache。 |
| Addgene/Thermo Fisher 协议文本 | 当前包内 82 份原文保留 SOURCE；上游代码许可不能证明这些网页全文允许再分发。正式源码/镜像发布前需逐文件确认许可或取得许可；现阶段不宣称已清权。见 [Addgene 条款](https://www.addgene.org/terms-of-use/)、[Thermo Fisher 条款](https://www.thermofisher.com/us/en/home/global/terms-of-use.html)。没有删除本地材料或修改读取机制来掩盖问题。 |
| Redis 7.4（现有 Compose） | [RSALv2/SSPLv1](https://redis.io/legal/licenses/)，不是 BSD/Apache。维持原服务版本，未擅自降级或更换组件。发布 Compose 引用与重新分发镜像是不同动作；若重分发或提供托管服务须核对所选条款，不能将整套依赖描述为 Apache。 |
| BGE-M3 权重 | [模型卡 MIT](https://huggingface.co/BAAI/bge-m3/raw/main/README.md)；固定实际 revision，保留该版本许可。 |
| BGE Reranker v2-m3 权重 | [模型卡 Apache-2.0](https://huggingface.co/BAAI/bge-reranker-v2-m3/raw/main/README.md)；固定 revision 与权重摘要。 |
| MySQL / R / Squid / 系统软件 | 分别保留其 GPL 等实际许可及必要源码/提供义务；独立镜像不自动改为 Apache。根据最终镜像版本逐项核查，不仅看项目 Python 依赖。 |
| Python/Node/科学依赖 | 从实际镜像生成 SBOM、许可证清单及保留文本；npm lock、pip 元数据与系统包都要覆盖。生信基础镜像有额外包时按实际 inventory 审查。 |

核查依据为本地源码元数据及上述上游条款。尚无最终固定镜像/权重时，不能出具“全部依赖已合规”结论。
本地构建与测试不是对外分发许可的替代证明。源代码完整公开与第三方权利清理可以分别推进。
历史分析数据、商业数据库及下载模型不默认进入源代码包或镜像。
