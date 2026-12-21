# 完整开源架构

BioAgent 前后端、Planner/Main CodeAct、Memory、Know-how/RAG、MCP、EnvironmentManager、
Executor、安全授权和 Recovery 在同一源码树维护。无需私有模块或原生编译扩展。
公开范围包括真实实现、提示词、公共类型、数据库模型、维护脚本与必要测试。

API、Celery worker、独立 attempt Guard 和维护命令共享 control 镜像。nginx 托管生产前端
并代理同源 API/SSE。MySQL、Redis、Qdrant 和 CPU BGE/Reranker 是独立基础服务。
四个检索/环境/MCP 模块没有拆成微服务，已归并的 RAG 路线也没有重新建立。

现有 Python 文件原样交付：平台 bundle、driver 拷贝、文件摘要、动态导入、工具源码检查、
环境身份和历史审批契约继续使用同一源码。开源不改变执行授权、SQL 状态、租约或恢复语义。
代码生成计算容器不获得控制器 Docker socket、完整凭据或全局用户目录；普通计算仍离线，
允许的公开获取复用独立代理与隔离 bridge。控制器持有 Docker socket，属于受信任管理域。

项目源码为 Apache-2.0；第三方材料独立许可，见 [许可核查](licenses.md)。
凭据、历史任务/数据库、用户文件和本地配置不属于源码交付物。
