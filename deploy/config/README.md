# 服务器配置挂载目录

此目录默认只读挂载到 API 容器的 `/etc/bioagent`。本仓库不附带实际 MCP 服务、工具或执行镜像配置。

准备真实执行时，在服务器放入 `environments.json`，将环境文件中的 `BIOAGENT_EXECUTION_CONFIG` 设为 `/etc/bioagent/environments.json`。可以用 `BIOAGENT_CONFIG_ROOT` 更换宿主配置目录。该目录内的实际配置不会进入 Git 或 Docker 构建上下文。

执行配置中的 `user` 与 API、计算 Worker 的 UID/GID 保持一致，默认均为 `10001:10001`。共享执行目录与 Docker daemon 的宿主路径映射，以及 daemon 访问入口，沿用后续总部署装配；此配置目录不会授予 Docker 控制权限。

Know-how 使用独立的只读挂载，由 `BIOAGENT_KNOW_HOW_ROOT` 指定宿主目录，默认使用仓库内已有的 Markdown 文件。
