import type { Draft, RunResult, RunView, TaskIndex, TaskPlan } from './types';

export function executionLabel(result: RunResult['executions'][number]['result']) {
  if (result.status === 'unknown' || result.submission_state === 'unknown') return '原执行状态待核实，暂不重试';
  if (result.execution_phase === 'collection') return '计算终态已确认，正在处理原结果';
  if (result.submission_state === 'not_submitted') return '执行前拒绝，尚未提交计算';
  if (result.status === 'success') return '计算已完成';
  if (result.submission_state === 'submitted') return '执行已提交并失败，重试前需核验副作用与停止状态';
  return '历史失败回执，提交与重试安全性需核验';
}

export const terminal = (status?: string) => ['complete', 'partial', 'failed', 'cancelled'].includes(status || '');
export const statusLabels: Record<string, string> = {
  queued: '排队中', running: '分析中', pausing: '正在暂停', paused: '已主动暂停', cancelling: '正在停止', blocked: '已暂停',
  complete: '已完成', partial: '部分完成', failed: '运行失败', cancelled: '已取消', submitting: '正在提交',
  submission_unknown: '提交状态待核对', rejected: '未提交成功',
};
export function statusLabel(view?: RunView, fallback = '') {
  if (!view) return statusLabels[fallback] || '正在读取';
  if (view.status === 'blocked') {
    if (view.cancel_requested) return '停止尚未确认';
    if (view.pending_decision) return '等待确认';
    if (view.recovery_reason?.code === 'dependency_preparation_required') return '依赖准备暂停';
    if (view.recovery_reason?.code === 'execution_result_processing') return '原结果收集待完成';
    const result = view.result?.executions.at(-1)?.result;
    if (result?.submission_state === 'not_submitted') return '执行前校验未通过';
    if (result?.submission_state === 'submitted' && result.status === 'error') return '执行已失败，恢复待核验';
    if (view.recovery_reason) return '执行状态待核实';
  }
  return statusLabels[view.status] || '进行中';
}
export function statusTone(view?: RunView, fallback = '') {
  const state = view?.status || fallback;
  return ['failed', 'rejected'].includes(state) ? 'danger' : ['blocked', 'paused', 'pausing', 'partial', 'cancelling', 'submission_unknown'].includes(state) ? 'amber' : state === 'cancelled' ? 'muted' : 'green';
}
export function asPlan(value: unknown): TaskPlan | undefined {
  if (!value || typeof value !== 'object') return;
  const plan = value as TaskPlan;
  if (plan.draft && Array.isArray(plan.draft.steps)) return plan;
}
export const freshDraft = (): Draft => ({ query: '', mode: 'answer', interactionMode: 'ordinary', comparePlans: false, useMemory: false, persistMemory: false, focus: [] });
export const identifier = () => crypto.randomUUID().replaceAll('-', '');
export function sizeLabel(size?: number) {
  if (size === undefined) return '—';
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / 1024 / 1024).toFixed(1)} MB`;
}
export function timeLabel(value?: string | null, full = false) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '—';
  return date.toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', ...(full ? { year: 'numeric', month: '2-digit', day: '2-digit' } : {}), hour: '2-digit', minute: '2-digit', hour12: false });
}
const key = (scope: string) => `bioagent.tasks.v1.${scope}`;
export function clearTasks(scope?: string) {
  try {
    for (const entry of Object.keys(localStorage)) {
      if (scope ? entry === key(scope) : entry.startsWith('bioagent.tasks.v1.')) localStorage.removeItem(entry);
    }
    for (const entry of Object.keys(sessionStorage)) {
      if (scope ? entry === `bioagent.workspace.v1.${scope}` : entry.startsWith('bioagent.workspace.v1.')) sessionStorage.removeItem(entry);
    }
  } catch { /* Private browsing can deny storage. */ }
}
export function loadTasks(scope: string): TaskIndex[] {
  try {
    const data = JSON.parse(localStorage.getItem(key(scope)) || '[]');
    return Array.isArray(data) ? data.filter(item => item && typeof item.id === 'string' && typeof item.title === 'string' && Array.isArray(item.runs)
      && item.runs.every((run: { id?: unknown; query?: unknown }) => typeof run.id === 'string' && typeof run.query === 'string')) : [];
  } catch { return []; }
}
export function saveTasks(scope: string, tasks: TaskIndex[]): boolean {
  try { localStorage.setItem(key(scope), JSON.stringify(tasks)); return true; }
  catch { return false; }
}
