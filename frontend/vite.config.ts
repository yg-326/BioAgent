import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const target = process.env.BIOAGENT_FRONTEND_API_ORIGIN || 'http://127.0.0.1:8000';
const upstream = new URL(target);
const websiteMode = process.env.BIOAGENT_FRONTEND_ACCOUNTS === '1';
// Keep simultaneous local/account/test servers from rewriting one optimizer cache.
const bridgeProfile = createHash('sha256').update(`${websiteMode}\0${target}`).digest('hex').slice(0, 12);
if (!['127.0.0.1', 'localhost', '[::1]'].includes(upstream.hostname) || !['http:', 'https:'].includes(upstream.protocol)
    || upstream.username || upstream.password || upstream.pathname !== '/' || upstream.search || upstream.hash) {
  throw new Error('The local development bridge only supports a loopback API origin.');
}

function identity() {
  const root = process.env.BIOAGENT_API_ROOT || resolve(projectRoot, 'runtime/api-lite');
  const path = process.env.BIOAGENT_API_KEYS_FILE || resolve(root, 'api-keys.json');
  const source = process.env.BIOAGENT_API_KEYS || readFileSync(path, 'utf8');
  const entries = Object.entries(JSON.parse(source)) as [string, { user_id: string; is_system_admin?: boolean }][];
  const entry = process.env.BIOAGENT_FRONTEND_USER
    ? entries.find(([, context]) => context.user_id === process.env.BIOAGENT_FRONTEND_USER)
    : entries[0];
  if (!entry || !entry[0] || !entry[1].user_id) throw new Error('Local identity not configured');
  return { token: entry[0], context: entry[1] };
}

// Loopback development only. Production supplies an authenticated same-origin session gateway.
// Credentials remain in the server process; they never enter VITE_* values or browser assets.
function localBridge(): Plugin {
  const install = (server: { middlewares: { use: (...args: any[]) => void } }) => {
    server.middlewares.use('/api', (req: any, res: any, next: () => void) => {
      res.setHeader('Cache-Control', 'no-store');
      const origin = req.headers.origin;
      if (req.headers['x-bioagent-client'] !== 'frontend-v1' || (origin && origin !== `http://${req.headers.host}`)) {
        res.statusCode = 403;
        return res.end(JSON.stringify({ detail: '请求来源无效' }));
      }
      if (websiteMode) {
        delete req.headers.authorization;
        return next();
      }
      // Local preview has no email accounts. Do not send passwords to the
      // scientific API or treat the developer's identity as an email login.
      if (req.url === '/auth/capabilities' && req.method === 'GET') {
        res.setHeader('Content-Type', 'application/json; charset=utf-8');
        return res.end(JSON.stringify({ available: false,
          features: { login: false, registration: false, password_reset: false, profile: false, password_change: false, sessions: false, logout: false },
          password: { min_length: null, max_length: null }, legal: { terms_version: null, privacy_version: null } }));
      }
      if (/^\/(auth|account)(\/|\?|$)/.test(req.url || '')) {
        res.statusCode = 503;
        res.setHeader('Content-Type', 'application/json; charset=utf-8');
        return res.end(JSON.stringify({ code: 'account_service_unavailable' }));
      }
      try {
        const { token, context } = identity();
        if (req.url === '/session') {
          res.setHeader('Content-Type', 'application/json; charset=utf-8');
          return res.end(JSON.stringify({ authenticated: true, localDevelopment: true,
            user: { id: context.user_id, isAdmin: !!context.is_system_admin },
            scope: createHash('sha256').update(`${target}\0${context.user_id}`).digest('hex').slice(0, 24) }));
        }
        if (!/^\/(v1|health)(\/|\?|$)/.test(req.url || '')) { res.statusCode = 404; return res.end(); }
        req.headers.authorization = `Bearer ${token}`;
        delete req.headers.cookie;
        next();
      } catch {
        res.statusCode = 503;
        res.setHeader('Content-Type', 'application/json; charset=utf-8');
        res.end(JSON.stringify({ detail: '本地服务连接尚未配置，请按 frontend/README.md 启动服务。' }));
      }
    });
  };
  return { name: 'bioagent-local-bridge', configureServer: install, configurePreviewServer: install };
}

const proxy = { '/api': { target, changeOrigin: true, rewrite: (path: string) => websiteMode ? path : path.replace(/^\/api/, ''),
  timeout: 0, proxyTimeout: 0 } };

export default defineConfig({
  cacheDir: resolve(projectRoot, 'frontend/node_modules', `.vite-bioagent-${bridgeProfile}`),
  plugins: [react(), localBridge()],
  server: { host: '127.0.0.1', port: 5173, strictPort: true, cors: false, proxy,
    watch: { ignored: ['**/test-results/**', '**/test-results-accounts/**', '**/playwright-report/**'] } },
  preview: { host: '127.0.0.1', port: 4173, strictPort: true, cors: false, proxy },
});
