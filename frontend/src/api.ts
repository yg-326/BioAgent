import type { APIErrorBody, Capabilities, InteractionMode, MemoryFact, MemoryFactPage, MemoryEpisodePage, MemoryForgetResponse, Resource, ResumeBody, RunEvent, RunRequest, RunView, Selection, Session, TaskIndex, TaskPage, UserDecision } from './types';
import { modelMessages } from './model-api';
import { httpEventTypes, userDecisionActions } from './generated/api';

const headers = { 'X-BioAgent-Client': 'frontend-v1' };
export class ApiError extends Error {
  constructor(public status: number, message: string, public code = '', public body?: APIErrorBody) { super(message); }
}
export class TransportError extends Error {
  constructor(message: string, options?: ErrorOptions) { super(message, options); }
}
export function monitorFailure(error: unknown): 'reconnecting' | 'service_error' {
  return error instanceof TransportError ? 'reconnecting' : 'service_error';
}
export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : '操作未完成，请稍后重试。';
}
async function checked(response: Response): Promise<Response> {
  if (response.ok) return response;
  if (response.status === 401) window.dispatchEvent(new Event('bioagent:unauthorized'));
  let message = `请求未完成（${response.status}）`;
  let code = '';
  let body: APIErrorBody | undefined;
  try {
    const data = await response.json();
    body = data;
    code = typeof data.code === 'string' ? data.code : typeof data.error === 'string' ? data.error : '';
    if (Array.isArray(data.details) && data.details.length) message = data.details.slice(0, 3).map((item: APIErrorBody['details'][number]) =>
      `${(typeof item.loc[0] === 'string' && ['body','query','path','header'].includes(item.loc[0]) ? item.loc.slice(1) : item.loc).join('.') || '输入'}：${item.msg}`).join('；');
    else if (modelMessages[code]) message = modelMessages[code];
    else if (typeof data.detail === 'string') {
      const modelCode = data.detail.match(/Model API request failed \(([a-z_]+)\)/)?.[1];
      message = modelCode ? modelMessages[modelCode] || '模型请求未完成，请检查账号设置。' : data.detail;
    }
    else if (Array.isArray(data.detail)) message = data.detail.slice(0, 3).map((item: { loc?: string[]; msg?: string }) =>
      `${item.loc?.slice(1).join('.') || '输入'}：${item.msg || '请检查'}`).join('；');
    else if (data.error === 'invalid_credentials') message = '当前连接身份已失效，请重新连接服务。';
    else if (typeof data.message === 'string') message = data.message;
    else if (typeof data.error === 'string') message = `服务请求未完成：${data.error}`;
  } catch { /* Non-JSON gateway errors use the status message. */ }
  throw new ApiError(response.status, message, code, body);
}
export async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
      response = await fetch(`/api${path}`, { ...init, credentials: 'same-origin', cache: 'no-store',
        signal: init.signal || AbortSignal.timeout(60000),
        headers: { ...headers, ...(init.body && typeof init.body === 'string' ? { 'Content-Type': 'application/json' } : {}), ...init.headers } });
  } catch (cause) {
    if (init.signal?.aborted) throw cause;
    throw new TransportError('暂时无法连接服务，或请求连接已超时。', { cause });
  }
  return await (await checked(response)).json() as T;
}
const part = encodeURIComponent;
export const runPath = (task: string, run: string) => `/v1/tasks/${part(task)}/runs/${part(run)}`;
export const api = {
  session: (signal?: AbortSignal) => request<Session>('/session', { signal }),
  tasks: async () => {
    const tasks: TaskIndex[] = []; let offset: number | null = 0;
    while (offset !== null) {
      const page: TaskPage = await request(`/tasks?limit=100&offset=${offset}`);
      tasks.push(...page.tasks);
      if (page.next_offset !== null && page.next_offset <= offset) throw new Error('任务目录分页响应无效。');
      offset = page.next_offset;
    }
    return tasks;
  },
  renameTask: (id: string, title: string) => request(`/tasks/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify({ title }) }),
  deleteTask: (id: string, runs: string[], deleteFiles: boolean, preserve: string[] = []) => request<{ deleted: boolean; cleanup_pending: boolean; shared_resources_kept: number }>(`/tasks/${part(id)}`, {
    method: 'DELETE', body: JSON.stringify({ expected_run_ids: runs, delete_files: deleteFiles, preserve_resource_ids: preserve }),
  }),
  capabilities: () => request<Capabilities>('/v1/capabilities'),
  resources: (offset = 0, signal?: AbortSignal) => request<Resource[]>(`/v1/resources?limit=500&offset=${offset}`, { signal }),
  removeResource: (resource: Pick<Resource, 'id' | 'revision'>) => request<unknown>(`/v1/resources/${part(resource.id)}?expected_revision=${resource.revision}`, { method: 'DELETE' }),
  view: (task: string, run: string, signal?: AbortSignal) => request<RunView>(runPath(task, run), { signal }),
  retryMemory: (task: string, run: string) => request<RunView>(`${runPath(task, run)}/memory/retry`, { method: 'POST', body: '{}' }),
  memoryFacts: (offset = 0, status = 'active', signal?: AbortSignal) => request<MemoryFactPage>(`/v1/memory/facts?offset=${offset}&status=${part(status)}`, { signal }),
  memoryEpisodes: (offset = 0, signal?: AbortSignal, includeForgotten = false) => request<MemoryEpisodePage>(`/v1/memory/episodes?offset=${offset}&include_forgotten=${includeForgotten}`, { signal }),
  retractMemoryFact: (fact: MemoryFact, reason = 'User requested retraction') => request<MemoryFact>(`/v1/memory/facts/${part(fact.id)}/retract`, { method: 'POST', body: JSON.stringify({ expected_revision: fact.revision, reason }) }),
  correctMemoryFact: (fact: MemoryFact, value: string, reason: string) => request<MemoryFact>(`/v1/memory/facts/${part(fact.id)}/correct`, { method: 'POST', body: JSON.stringify({ expected_revision: fact.revision, value, reason }) }),
  memoryFactAudit: (id: string, offset = 0) => request<import('./types').MemoryAuditPage>(`/v1/memory/facts/${part(id)}/audit?offset=${offset}`),
  retryMemoryEpisode: (id: string) => request<import('./types').MemoryEpisode>(`/v1/memory/episodes/${part(id)}/retry-index`, { method: 'POST', body: '{}' }),
  forgetMemoryEpisode: (id: string) => request<MemoryForgetResponse>(`/v1/memory/episodes/${part(id)}`, { method: 'DELETE' }),
  submit: (body: RunRequest) => request<RunView>('/v1/runs', { method: 'POST', body: JSON.stringify(body) }),
  prepare: (task: string, mode: InteractionMode = 'ordinary', choices: Record<string, string> = {}) => request<Selection>(`/v1/tasks/${part(task)}/prepare`, { method: 'POST', body: JSON.stringify({ policy: { mode, choices } }) }),
  taskResources: (task: string, signal?: AbortSignal) => request<{ resources: Resource[]; binding_revision: number }>(`/v1/tasks/${part(task)}/resources`, { signal }),
  cancel: (task: string, run: string) => request<RunView>(`${runPath(task, run)}/cancel`, { method: 'POST', body: '{}' }),
  resume: (task: string, run: string, body: ResumeBody = {}) => request<RunView>(`${runPath(task, run)}/resume`, { method: 'POST', body: JSON.stringify(body) }),
  pause: (task: string, run: string) => request<RunView>(`${runPath(task, run)}/pause`, { method: 'POST' }),
  decide: (task: string, run: string, decision: UserDecision) => request<RunView>(`${runPath(task, run)}/decisions`, { method: 'POST', body: JSON.stringify({ decision }) }),
  preview: (resource: Resource) => request<{ preview: string | null; truncated?: boolean; parsed?: boolean;
    format?: string; ocr_used?: boolean; total_parts?: number }>(`/v1/resources/${part(resource.id)}/content?revision=${resource.revision}&preview=true`),
  demo: (task: string) => request<{ request: RunRequest; binding_revision: number }>('/v1/demo/setup', { method: 'POST', body: JSON.stringify({ task_id: task }) }),
};

export function isDecisionAction(action: string): action is UserDecision['action'] {
  return (userDecisionActions as readonly string[]).includes(action);
}

function isRunEvent(value: unknown): value is RunEvent {
  if (!value || typeof value !== 'object') return false;
  const event = value as Record<string, unknown>;
  return typeof event.id === 'string' && Number.isInteger(event.sequence) && Number(event.sequence) > 0
    && (event.runtime_sequence === null || Number.isInteger(event.runtime_sequence))
    && typeof event.task_id === 'string' && typeof event.run_id === 'string'
    && typeof event.type === 'string' && (httpEventTypes as readonly string[]).includes(event.type)
    && typeof event.node === 'string' && typeof event.summary === 'string'
    && (event.created_at === null || (typeof event.created_at === 'string' && !Number.isNaN(Date.parse(event.created_at))))
    && !!event.data && typeof event.data === 'object' && !Array.isArray(event.data);
}

export async function readEvents(task: string, run: string, after: number, signal: AbortSignal, onEvent: (event: RunEvent) => void) {
  let response: Response;
  try {
    response = await fetch(`/api${runPath(task, run)}/events?after=${after}`, {
      headers, credentials: 'same-origin', cache: 'no-store', signal,
    });
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new TransportError('事件连接暂不可用。', { cause });
  }
  await checked(response);
  if (!response.body) throw new Error('当前服务未提供事件流。');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  const consume = (block: string) => {
    const data = block.split('\n').filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n');
    if (!data) return;
    try {
      const event: unknown = JSON.parse(data);
      if (isRunEvent(event) && event.sequence > after && event.task_id === task && event.run_id === run) {
        after = event.sequence;
        onEvent(event);
      }
    } catch { /* Ignore non-event heartbeats and malformed frames without advancing the cursor. */ }
  };
  try {
    while (true) {
      const { value, done } = await reader.read().catch(cause => {
        if (signal.aborted) throw cause;
        throw new TransportError('事件流连接中断。', { cause });
      });
      buffer = (buffer + decoder.decode(value, { stream: !done })).replace(/\r\n/g, '\n');
      let end: number;
      while ((end = buffer.indexOf('\n\n')) >= 0) { consume(buffer.slice(0, end)); buffer = buffer.slice(end + 2); }
      if (done) { if (buffer.trim()) consume(buffer); return; }
    }
  } finally { await reader.cancel().catch(() => {}); reader.releaseLock(); }
}

export function upload(file: File, purpose: string, onProgress: (value: number) => void, signal: AbortSignal): Promise<Resource> {
  const params = new URLSearchParams({ name: file.name.slice(0, 128), filename: file.name,
    description: `用户上传的${purpose === 'knowledge' ? '参考文档' : '分析数据'}：${file.name}`, purpose });
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const endpoint = purpose === 'knowledge' ? 'know-how' : 'data';
    params.delete('purpose');
    xhr.open('POST', `/api/v1/${endpoint}/upload?${params}`);
    xhr.setRequestHeader('X-BioAgent-Client', 'frontend-v1');
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.timeout = 120000;
    const abort = () => xhr.abort();
    signal.addEventListener('abort', abort, { once: true });
    xhr.upload.onprogress = event => { if (event.lengthComputable) onProgress(Math.round(event.loaded / event.total * 95)); };
    xhr.onload = () => {
      try {
        const data = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) { onProgress(100); resolve(data); }
        else reject(new ApiError(xhr.status, typeof data.message === 'string' ? data.message
          : typeof data.detail === 'string' ? data.detail : `上传未完成（${xhr.status}）`,
          typeof data.code === 'string' ? data.code : ''));
      } catch { reject(new Error('上传响应无法读取，请刷新资源列表确认是否已保存。')); }
    };
    xhr.onerror = () => reject(new Error('上传连接中断，请刷新资源列表确认是否已保存。'));
    xhr.ontimeout = () => reject(new Error('上传等待超时，请先刷新资源列表确认保存状态。'));
    xhr.onabort = () => reject(new Error('上传已中止，请刷新资源列表确认保存状态。'));
    xhr.onloadend = () => signal.removeEventListener('abort', abort);
    if (signal.aborted) { reject(new DOMException('Aborted', 'AbortError')); return; }
    xhr.send(file);
  });
}

export async function download(path: string, fallbackName: string) {
  const response = await checked(await fetch(`/api${path}`, { headers, credentials: 'same-origin', cache: 'no-store', signal: AbortSignal.timeout(60000) }));
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = fallbackName.replace(/[\\/:*?"<>|]/g, '_');
  document.body.appendChild(anchor); anchor.click(); anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 15000);
}

export async function artifactBlob(path: string, signal?: AbortSignal) {
  const response = await checked(await fetch(`/api${path}`, { headers, credentials: 'same-origin', cache: 'no-store', signal: signal || AbortSignal.timeout(60000) }));
  return response.blob();
}

export async function referenceText(id: string, revision: number, kind = 'know_how') {
  if (kind !== 'know_how') {
    const data = await request<{ preview: string | null }>(`/v1/resources/${part(id)}/content?revision=${revision}&preview=true`);
    if (data.preview === null) throw new Error('该来源没有文本预览，请下载原文件查看。');
    return data.preview;
  }
  const response = await checked(await fetch(`/api/v1/know-how/${part(id)}/content?revision=${revision}`, {
    headers, credentials: 'same-origin', cache: 'no-store', signal: AbortSignal.timeout(30000),
  }));
  return response.text();
}

export async function resourceText(id: string, revision: number) {
  const response = await checked(await fetch(`/api/v1/resources/${part(id)}/content?revision=${revision}`, {
    headers, credentials: 'same-origin', cache: 'no-store', signal: AbortSignal.timeout(30000),
  }));
  return response.text();
}
