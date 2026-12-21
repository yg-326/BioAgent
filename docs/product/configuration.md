# 账号与模型配置

首次独立安装创建一个本地账号：邮箱仅作登录标识，无需验证码或开发者邮件服务。
首次账号写事务后关闭注册。密码哈希、登录 session、owner 隔离、密钥 AES-GCM 加密及
revision 更新均复用已有实现。不要在初始化完成前暴露到公网。

在账号与模型设置填写 API Key、HTTPS Base URL 和 model；角色共用用户选择。
旧 key-only 配置保留 DeepSeek 默认。显式地址走 OpenAI Chat Completions 适配，供应商须
支持实际任务需要的结构化输出/工具协议。保存不发模型请求；“检查模型连接”会发少量付费请求。
不承诺所有供应商都兼容，普通文本 ping 成功也不能证明完整 Planner 兼容。

操作者必须将 hostname 加入 `BIOAGENT_EGRESS_LLM_HOSTS`，用
`product_admin.py egress-config --env-file /install/deployment.env` 更新现有代理策略并重启。
账号配置不绕过网络白名单。URL 禁止嵌入用户名、密码、query 或 fragment；HTTP 仅限 loopback。
容器 localhost 不表示宿主机。MCP 目的地址、网络范围和凭据引用由操作者配置。

外部模型/MCP 会接收实际发给它们的请求；本地保存数据不意味着使用外部服务时没有出站数据。
远程部署设置精确 `BIOAGENT_WEBSITE_HOSTS`、HTTPS Origin 与 TLS，禁止 wildcard Host。
本机默认只监听 `127.0.0.1:8080`。部署不依赖开发者中心账号或许可服务器。
