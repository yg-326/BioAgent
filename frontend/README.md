# BioAgent 前端

React + TypeScript + Vite，沿用 `design/concepts` 的黑绿终端风格。已实现官网、账号页面、用户工作台、资源库和知识文档视图；科研功能接入现有 FastAPI。后端恢复逻辑未在此目录修改。

新增真实本地账号测试版：`npm run dev:accounts`，打开 <http://127.0.0.1:5180/>。注册、会话、资料与任务目录已接真实本地后端；未确定参数保持为空，依赖入口待配置。详见 [本地账号测试说明](LOCAL_ACCOUNTS.md)。原有 `dev:local` 离线预览继续保留。

## 一条命令运行离线验证环境

在项目已有 Python 虚拟环境可用、前端依赖安装后：

```powershell
Set-Location E:\bioagent1\frontend
npm ci
npm run dev:local
```

打开官网 <http://127.0.0.1:5173/>，或直接进入工作台 <http://127.0.0.1:5173/workspace>。

启动器显式创建/复用 `runtime/frontend-local` 的本地身份和数据，启动 `127.0.0.1:18080` 的 lite API，以及 `127.0.0.1:5173` 的 Vite。不会覆盖已有 API 身份，不调用付费模型、不下载模型或生信数据。页面标明离线验证环境。退出启动器会停止它自己启动的进程；它不接管其他窗口的 API。

可使用 `BIOAGENT_FRONTEND_LOCAL_ROOT`、`BIOAGENT_FRONTEND_LOCAL_PORT`、`BIOAGENT_FRONTEND_PORT` 和 `BIOAGENT_FRONTEND_PYTHON` 指定独立目录、端口或 Python 路径。默认采用项目 `.venv`，Windows 和 POSIX 路径分别处理；实际验证环境为 Windows、Node 24 和 Microsoft Edge。

## 当前账号站点的统一启动入口

`npm run dev:accounts` 和 `npm run dev:accounts:docker` 现在都通过 `scripts.local_docker` 启动 Linux Docker 后端；Windows 入口转交 WSL。默认读取账户根目录下的 `execution.json`，当前站点为 `E:\bioagent1\runtime\website-local\execution.json`，必须包含可信 EnvironmentManager 模板和来源策略。

已有的 `desktop-execution.json` 不再被账号启动器自动选用。`website_server serve` 在账户根存在新配置时也使用同一启动入口，显式执行配置由该入口传递并核验。显式 `BIOAGENT_PROFILE=lite` 的离线验证保留原行为。

可通过 `BIOAGENT_EXECUTION_CONFIG` 显式选择另一份可信新配置；Windows 路径随 WSL 转交进行转换。重启不会初始化原账户数据库，不会自动恢复分析。前端单独连接已运行的账号后端时，设置 `BIOAGENT_FRONTEND_ACCOUNTS=1`、`BIOAGENT_FRONTEND_API_ORIGIN=http://127.0.0.1:18082`，再运行 Vite。

## 连接已有 API

已有 API 按原方式运行，前端不修改其配置：

```powershell
Set-Location E:\bioagent1\frontend
$env:BIOAGENT_FRONTEND_API_ORIGIN = 'http://127.0.0.1:8000'
$env:BIOAGENT_API_ROOT = 'E:\bioagent1\runtime\api-lite'
npm run dev
```

也可用 `BIOAGENT_API_KEYS_FILE` 指向当前 API 的身份文件，或用 `BIOAGENT_FRONTEND_USER` 在身份文件中选择一个已有用户。开发桥接仅接受回环 API 地址；令牌在 Vite 服务端读取并附加，不写入浏览器、localStorage、URL、`VITE_*` 变量或构建产物。

默认读取身份文件中的第一个用户。开发桥接没有输入部署令牌或提升管理员权限的入口，只用于本机离线预览。账号版 5180 已独立接入逐用户模型 API 的加密保存与调用，见 [账号模型 API](MODEL_API.md)；开发桥接不能作为公开站点的登录服务或绑定到公共网络。

## 已实现

- 官网 `/`：产品说明、只读工作台预览、能力介绍、四步流程、响应式菜单；不自动创建任务。
- `/login`、`/register`、`/forgot-password`、`/reset-password`：表单校验、密码显示、验证码等待、注册协议确认、错误保留、成功后跳转和安全返回地址。根据账号服务能力启用提交；本地明确显示未接通，不伪造账号。
- `/settings/account`：资料编辑、密码修改、真实会话列表、退出确认、未保存修改保护；成功后才提示保存或撤销。退出后清理本地私人缓存并同步其他标签页。
- 账号设置中的模型 API：按账号加密保存、检查两个模型、替换和删除；账号任务使用本人配置，不回退到离线响应或统一密钥。问答与本机 Python/R 执行已接入，新的 RAG 流程仍待接入；详见 [本机执行环境](DESKTOP_EXECUTION.md)。
- `/guide` 实际操作指南；`/terms`、`/privacy` 从账号网关读取正式政策，未发布时显示不可用，不填造协议正文。
- 黑绿工作台、响应式侧栏、任务详情面板、空状态和可用模式。
- 真实问答提交、服务端状态、SSE 游标续读/去重、连接重试、报告下载与继续追问。
- 根据 `available_actions` 展示决定、普通恢复、执行核查、停止和新运行入口；显示服务端 `recovery_reason`，不凭 `blocked` 猜测可恢复性。
- 确认卡片呈现计划、参数、代码/观察、完整公开审核内容，支持修改意见及受限的高级决定字段。409 刷新当前状态，422 保留可纠正输入；不自动接受新方案。
- 提交前分配并保存运行编号。提交响应不确定时查询原编号，不自动重发 POST。
- 同一任务的多次运行、运行切换、任务重命名、刷新恢复；索引按服务端返回的身份作用域分开保存。
- 同一网站内的多个任务标签，共用一次 7 天登录；草稿、所选数据、设置及当前运行按任务隔离，刷新恢复。异步响应、确认与停止操作绑定原运行，切换任务不会覆盖另一草稿。
- 本地改密后撤销全部会话、清理当前 Cookie 和私人草稿，再登录一次后从服务端恢复既有任务；后台分析继续。找回链接有效期仍待确认，真实本机恢复入口继续关闭。
- 私人/平台资源区分、分类、已加载数据搜索、格式筛选、分页加载、详情、预览及授权下载。
- 多文件原始上传、服务端大小限制、逐文件进度与失败反馈；知识参考格式限定 TXT/MD/CSV/TSV。
- 选用资源进入草稿。非问答提交前，明确展示后端实际绑定的完整资源范围与修订，需确认后才提交。
- 固定离线示例入口复用 `/v1/demo/setup`，资源范围、计划和结果都由用户逐次确认；不冒充真实科研分析。
- Markdown 输出禁用 HTML 执行及自动加载远端图片；图表只预览实际登记的授权产物，不生成示例结果填充空状态。

## 当前接口边界

已确定正式网站的注册规则：邮箱验证并注册成功后自动登录，普通用户立即可以主动发起分析，无需管理员审核；具体可用模式由实际服务能力决定，分析的资源范围与方案确认保留。本地账号网关已实现该流程，相关未定参数配置完成后开放。

1. `dev:accounts` 已提供本机账号网关与服务端任务目录；未定规则以 null 保留，对应操作在配置后启用。本地邮件仅写入测试收件箱，正式邮件与公开部署待完成。`dev:local` 仍采用开发身份与浏览器任务索引。真实账号模式的已提交任务目录以服务端为准；浏览器暂存未确认提交编号和本站标签页内的独立草稿。详细契约见 [ACCOUNT_API.md](ACCOUNT_API.md)。
2. `prepare` 当前按账号可用资源进行绑定，没有逐个排除数据的公开契约。因此“关注数据”用于提示本次重点，提交前仍列出实际可访问的完整范围，不能当作资源隔离列表。
3. lite 的执行器仅运行固定示例。上传文件可保存、预览、下载；任意文件分析需要真实模型和适合的执行器。Skill 网站入口和管理页面仍待实现；官网明确标示 Skill 为规划接入。
4. 文本预览遵守后端前 2,000 字符限制。不支持预览的格式提供原文件下载；没有真实图表/文件时显示空状态。
5. 服务端拒绝任务时可调整后重新提交新运行；网络断开等不确定结果不会被写成已取消或已失败。未知回执恢复始终使用原运行操作，不提交重复代码。

## 构建与验证

```powershell
npm run build
npm test
```

构建输出在 `dist`。浏览器测试使用已安装的 Edge，自动启动隔离的 lite API（18081）和测试前端（5174），数据保存在被忽略的 `runtime/frontend-e2e-*`，不会访问付费模型或修改原有运行。端口被占用时不复用未知服务。

15 项浏览器检查覆盖官网、认证表单与失败状态，以及真实 lite API 下的桌面/手机导航、上传预览、问答报告、审核执行、刷新恢复、提交响应丢失、三个站内任务的草稿/附件隔离、延迟响应与确认/停止归属。另有 `npm run test:accounts` 的 5 项真实本地账号流程检查，包含注册、会话、密码恢复、改密后全部退出和模型 API 配置；模型使用测试替身，测试邮件仅捕获到本机。它们不代替用户数据的完整生信首测。截图位于 `test-results` 和 `test-results-accounts`，追踪仅在失败时保留。

## 正式部署的对接方式

前端静态产物部署后，由同源认证网关提供：

- `GET /api/session`：已登录返回 `{ authenticated: true, scope, user: { id, isAdmin } }`，`scope` 必须稳定且属于当前认证身份；匿名返回 `{ authenticated: false }`。
- `/api/auth/*` 和 `/api/account/*`：能力发现、账号操作、资料、会话与正式政策，见 [完整契约](ACCOUNT_API.md)。
- `/api/v1/*`：认证、权限和必要的跨站请求防护后，转发到现有 `/v1/*`。部署方令牌不得返回客户端。
- 对 SPA 页面提供入口回退；不把后端 `/docs` 当作用户指南。

网关会话、真实用户目录、管理员接口和资源选择细化由后续接口对接完成。生产构建中没有本地开发桥接，不能仅上传 `dist` 就宣称公开多用户网站已上线。本站根路由现在为官网；页面刷新与直接打开所有 SPA 路由均应回退到 index.html，`/api/*` 必须交给网关，不能回退到 HTML。

技术依据：[React createRoot](https://react.dev/reference/react-dom/client/createRoot)、[Vite 使用指南](https://vite.dev/guide/)。

## Memory

左侧“记忆管理”可查看本账号的事实、来源、范围和历史任务，支持撤回与遗忘；运行回执显示保存和索引结果。
模型、存储、真实浏览器验收及本机启用记录见 [Memory 接入说明](../MEMORY_FRONTEND_GUIDE.md)。
默认任务记忆仅在原任务生效，查看管理列表不会将它自动提升为账号级偏好。
