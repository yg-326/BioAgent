import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { createServer } from 'node:net';

const frontend = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const project = resolve(frontend, '..');
const accounts = process.argv.includes('--accounts');
const docker = accounts;
if (process.argv.includes('--docker') && !accounts) throw new Error('--docker requires the account launcher.');
const root = process.env.BIOAGENT_FRONTEND_LOCAL_ROOT || resolve(project, accounts ? 'runtime/website-local' : 'runtime/frontend-local');
const port = Number(process.env.BIOAGENT_FRONTEND_LOCAL_PORT || (accounts ? 18082 : 18080));
const uiPort = Number(process.env.BIOAGENT_FRONTEND_PORT || (accounts ? 5180 : 5173));
const python = process.env.BIOAGENT_FRONTEND_PYTHON || resolve(project, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const environment = Object.fromEntries(Object.entries(process.env).filter(([key]) => !key.startsWith('BIOAGENT_')));
Object.assign(environment, { BIOAGENT_PROFILE: 'lite', BIOAGENT_API_ROOT: root, PYTHONIOENCODING: 'utf-8' });
if (accounts) Object.assign(environment, { BIOAGENT_FRONTEND_ACCOUNTS: '1', BIOAGENT_WEBSITE_ORIGIN: `http://127.0.0.1:${uiPort}`, BIOAGENT_PER_USER_ACTIVE_RUNS: '2' });
// Retrieval and network settings are passed only to the backend process.
const backendEnvironment = { ...environment };
if (accounts) for (const name of ['MEMORY_CONFIG', 'LOAD_RETRIEVAL', 'EMBEDDING_PATH', 'RERANKER_PATH', 'EMBEDDING_MODEL_ID',
  'EXECUTION_CONFIG', 'BGE_MODEL_DIR', 'RERANKER_MODEL_DIR', 'MODEL_SERVICE_URL', 'MODEL_SERVICE_TOKEN',
  'MODEL_SERVICE_TIMEOUT', 'MODEL_SERVICE_STARTUP_SECONDS', 'MODEL_SERVICE_RETRY_SECONDS',
  'EGRESS_CONFIG', 'EGRESS_PROXY_NETWORKS', 'MCP_HOSTS', 'MCP_NETWORKS', 'MCP_INTERNAL_HOSTS',
  'ENABLE_EXTERNAL_DISCOVERY', 'ENABLE_DYNAMIC_PUBLIC_FETCH', 'PUBLIC_FETCH_DYNAMIC_NETWORK',
  'PUBLIC_FETCH_DYNAMIC_SUBNET', 'PUBLIC_FETCH_DYNAMIC_PROXY_IP', 'BRAVE_SEARCH_TOKEN_FILE']) {
  const key = `BIOAGENT_${name}`;
  if (process.env[key]) backendEnvironment[key] = process.env[key];
}
const children = [];
let dockerBackendPid;
let backendReady = false;
let closing = false;
function close(code = 0) {
  if (closing) return;
  closing = true;
  for (const child of [...children].reverse()) {
    if (child.exitCode !== null || !child.pid) continue;
    if (docker && child.pid === dockerBackendPid) {
      const result = spawnSync(python, ['-m', 'scripts.local_docker', 'stop', '--root', root], { cwd: project, windowsHide: true, stdio: 'inherit' });
      if (result.status !== 0) console.error('Docker API was left running: inspect active work before stopping.');
      continue;
    }
    if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' });
    else child.kill('SIGTERM');
  }
  process.exitCode = code;
}
process.once('SIGINT', () => close());
process.once('SIGTERM', () => close());
process.once('exit', () => close());

try {
  if (!docker) await new Promise((done, reject) => {
    const probe = createServer();
    probe.once('error', () => reject(new Error(`本地验证端口 ${port} 已被占用，请更换 BIOAGENT_FRONTEND_LOCAL_PORT。`)));
    probe.listen(port, '127.0.0.1', () => probe.close(done));
  });
  const module = accounts ? 'website_server' : 'api_server';
  // Docker mode uses the existing initialized account root; never init/migrate it.
  if (!docker) {
    const init = spawnSync(python, ['-m', module, 'init-local', '--root', root], { cwd: project, env: backendEnvironment, windowsHide: true, encoding: 'utf8' });
    if (init.status !== 0) throw new Error(init.stderr || '无法初始化本地验证环境，请检查项目 Python 虚拟环境。');
  }
  const backend = spawn(python,
    docker ? ['-m', 'scripts.local_docker', 'serve', '--root', root, '--port', String(port), '--origin', `http://127.0.0.1:${uiPort}`]
      : ['-m', module, 'serve', '--root', root, '--port', String(port), ...(accounts ? ['--origin', `http://127.0.0.1:${uiPort}`] : [])],
    { cwd: project, env: backendEnvironment, stdio: 'inherit', windowsHide: true });
  if (docker) dockerBackendPid = backend.pid;
  children.push(backend);
  backend.on('error', error => { console.error(error.message); close(1); });
  backend.on('exit', code => {
    if (closing) return;
    if (docker && backendReady) console.log('Docker FastAPI 已停止；前端保留。可用 python -m scripts.local_docker serve 重启后刷新。');
    else close(code || 1);
  });
  const deadline = Date.now() + (docker ? 420000 : 60000);
  while (!closing) {
    try { const response = await fetch(`http://127.0.0.1:${port}/health/live`, { signal: AbortSignal.timeout(1000) }); if (response.ok) break; } catch {}
    if (Date.now() > deadline) throw new Error('本地验证服务启动超时。');
    await new Promise(done => setTimeout(done, 250));
  }
  backendReady = !closing;
  if (!closing && !process.argv.includes('--api-only')) {
    const vite = spawn(process.execPath, [resolve(frontend, 'node_modules/vite/bin/vite.js'), '--host', '127.0.0.1', '--port', String(uiPort)], {
      cwd: frontend, env: { ...environment, BIOAGENT_FRONTEND_API_ORIGIN: `http://127.0.0.1:${port}`, BIOAGENT_API_ROOT: root }, stdio: 'inherit', windowsHide: true,
    });
    children.push(vite);
    vite.on('error', error => { console.error(error.message); close(1); });
    vite.on('exit', code => { if (!closing) close(code || 0); });
    console.log(`BioAgent ${accounts ? '本地账号测试' : '离线验证'}环境：http://127.0.0.1:${uiPort}/${accounts ? '' : 'workspace'}`);
  }
} catch (error) { console.error(error.message); close(1); }
