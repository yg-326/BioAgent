import type { Session } from './types';
import { modelMessages, type ModelConfiguration } from './model-api';

export interface AuthCapabilities {
  available: boolean;
  features: { login: boolean; registration: boolean; password_reset: boolean; profile: boolean; password_change: boolean; sessions: boolean; logout: boolean; model_api?: boolean };
  password: { min_length: number | null; max_length: number | null };
  legal: { terms_version: string | null; privacy_version: string | null };
  localTesting?: boolean;
  registration_mode?: "first_account" | "email_code";
  pending_configuration?: string[];
}
export const unavailableAuth: AuthCapabilities = {
  available: false,
  features: { login: false, registration: false, password_reset: false, profile: false, password_change: false, sessions: false, logout: false },
  password: { min_length: null, max_length: null }, legal: { terms_version: null, privacy_version: null },
};
export interface Profile { id: string; nickname: string; email: string; email_verified: boolean; research_direction: string; revision: number }
export interface LoginSession { id: string; current: boolean; device: string | null; created_at: string; last_seen_at: string | null }
export interface Policy { published: boolean; version: string | null; title: string; markdown: string; updated_at: string | null }
export type WebsiteSession = Session | { authenticated: false };
export class AuthError extends Error {
  constructor(public status: number, public code: string, public retryAfter = 0) {
    super(({ account_configuration_pending: '相关账号规则尚待配置，请稍后再试。', invalid_credentials: '邮箱或密码不正确，请重新输入。', invalid_code: '验证码不正确，请检查后重试。', expired_code: '验证码已过期，请重新获取。', invalid_reset_token: '重置链接无效、已过期或已使用，请重新找回密码。', revision_conflict: '资料已在其他页面更新，请重新读取后再保存。', weak_password: '密码不符合当前安全要求，请按提示调整。', current_password_invalid: '当前密码不正确。', legal_changed: '协议版本已更新，请刷新并重新阅读。', registration_unavailable: '暂时无法注册，请稍后重试或前往登录。' } as Record<string, string>)[code]
      || modelMessages[code] || (status === 429 ? `操作过于频繁，请${retryAfter ? ` ${retryAfter} 秒后` : '稍后'}重试。` : status === 401 ? '登录会话已过期，请重新登录。' : status === 404 ? '账号服务尚未接通，请稍后再试。' : status >= 500 ? '账号服务暂时不可用，请稍后重试。' : '请求未完成，请检查输入后重试。'));
  }
}
// Auth errors never echo server text which might contain form fields or tokens.
async function call<T>(path: string, body?: unknown, method = body === undefined ? 'GET' : 'POST', signal?: AbortSignal): Promise<T> {
  try {
    const response = await fetch(`/api${path}`, { method, credentials: 'same-origin', cache: 'no-store', signal: signal || AbortSignal.timeout(30000),
      headers: { 'X-BioAgent-Client': 'frontend-v1', ...(body === undefined ? {} : { 'Content-Type': 'application/json' }) },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      const retry = Number(response.headers.get('Retry-After'));
      throw new AuthError(response.status, typeof data.code === 'string' ? data.code : '', Number.isFinite(retry) ? Math.max(0, retry) : 0);
    }
    return await response.json() as T;
  } catch (error) {
    if (error instanceof TypeError) throw new Error('暂时无法连接账号服务，请检查网络后重试。');
    throw error;
  }
}
export const auth = {
  capabilities: async (signal?: AbortSignal): Promise<AuthCapabilities> => {
    try {
      const data = await call<AuthCapabilities>('/auth/capabilities', undefined, 'GET', signal);
      if (!data.features || !data.password || !data.legal) throw new Error('账号服务配置尚未就绪。');
      const { min_length: min, max_length: max } = data.password;
      if ((min !== null && (!Number.isInteger(min) || min < 1)) || (max !== null && (!Number.isInteger(max) || max < 1)) || (min !== null && max !== null && max < min)) throw new Error('账号服务配置尚未就绪。');
      return data;
    } catch (error) { if (error instanceof AuthError && [404, 503].includes(error.status)) return unavailableAuth; throw error; }
  },
  session: (signal?: AbortSignal) => call<WebsiteSession>('/session', undefined, 'GET', signal),
  login: (email: string, password: string, signal?: AbortSignal) => call<Session>('/auth/login', { email, password }, 'POST', signal),
  sendCode: (email: string, signal?: AbortSignal) => call<{ accepted: boolean; retry_after_seconds: number }>('/auth/email-code', { email, purpose: 'registration' }, 'POST', signal),
  register: (body: { nickname: string; email: string; code: string; password: string; terms_version: string; privacy_version: string }, signal?: AbortSignal) => call<{ created: boolean; session: WebsiteSession }>('/auth/register', body, 'POST', signal),
  forgot: (email: string, signal?: AbortSignal) => call<{ accepted: boolean }>('/auth/password/forgot', { email }, 'POST', signal),
  reset: (token: string, password: string, signal?: AbortSignal) => call<{ changed: boolean; session_revoked?: boolean; cleared_scope?: string | null }>('/auth/password/reset', { token, password }, 'POST', signal),
  profile: (signal?: AbortSignal) => call<Profile>('/account/profile', undefined, 'GET', signal),
  modelConfiguration: (signal?: AbortSignal) => call<ModelConfiguration>('/account/model-api', undefined, 'GET', signal),
  saveModelKey: (api_key: string, expected_revision: number, signal?: AbortSignal, base_url?: string, model?: string) => call<ModelConfiguration>('/account/model-api', { api_key, expected_revision, base_url, model }, 'PUT', signal),
  deleteModelKey: (expected_revision: number, signal?: AbortSignal) => call<ModelConfiguration>('/account/model-api', { expected_revision }, 'DELETE', signal),
  checkModelKey: (expected_revision: number, signal?: AbortSignal) => call<ModelConfiguration>('/account/model-api/check', { expected_revision }, 'POST', signal ? AbortSignal.any([signal, AbortSignal.timeout(45000)]) : AbortSignal.timeout(45000)),
  saveProfile: (body: { nickname: string; research_direction: string; expected_revision: number }, signal?: AbortSignal) => call<Profile>('/account/profile', body, 'PATCH', signal),
  password: (current_password: string, new_password: string, signal?: AbortSignal) => call<{ changed: boolean; reauthenticate: boolean; all_sessions_revoked?: boolean; other_sessions_revoked?: boolean }>('/account/password', { current_password, new_password }, 'POST', signal),
  sessions: (signal?: AbortSignal) => call<{ sessions: LoginSession[] }>('/account/sessions', undefined, 'GET', signal),
  revokeOthers: (signal?: AbortSignal) => call<{ revoked: boolean }>('/account/sessions/revoke-others', {}, 'POST', signal),
  logout: (signal?: AbortSignal) => call<{ authenticated: false }>('/auth/logout', {}, 'POST', signal),
  policy: (kind: 'terms' | 'privacy', signal?: AbortSignal) => call<Policy>(`/auth/policies/${kind}`, undefined, 'GET', signal),
};

export function announceAuthChange(kind: 'signed-out' | 'changed', local = true) {
  if (local) window.dispatchEvent(new CustomEvent('bioagent:auth-change', { detail: kind }));
  const channel = new BroadcastChannel('bioagent-session');
  channel.postMessage(kind); channel.close();
}
