import { lazy, Suspense, useCallback, useEffect, useRef, useState, type MouseEvent } from 'react';
import { Activity, ArrowRight, BookOpen, Check, ChevronDown, Database, Dna, FileText, FlaskConical, LockKeyhole, Menu, MessageCircle, PanelRight, Paperclip, Pencil, Plus, RefreshCw, Search, Send, Settings, Sparkles, Square, Trash2, X } from 'lucide-react';
import { api, ApiError, errorMessage, isDecisionAction, monitorFailure, readEvents } from './api';
import { confirmedEnvironment, type ConfirmedEnvironment } from './environment';
import { Empty, IconButton, Modal, Spinner, UploadDialog } from './components';
const Library = lazy(() => import('./Library'));
import { RunContent, RunDetails, Status } from './RunPanel';
const AccountPage = lazy(() => import('./AccountPage'));
const MemoryPage = lazy(() => import('./MemoryPage'));
import { clearNavigationGuard, useRoute } from './routing';
import { clearWorkspace, useWorkspace } from './workspace';
import { clearTasks, freshDraft, identifier, loadTasks, saveTasks, sizeLabel, statusLabels, terminal } from './model';
import type { Capabilities, Draft, Resource, ResumeBody, RunEvent, RunIndex, RunRequest, RunView, Selection, Session, TaskIndex } from './types';

type DeleteTarget = Pick<TaskIndex, 'id' | 'title'> & { runs?: RunIndex[] };

function decoded(value: string) { try { return decodeURIComponent(value); } catch { return ''; } }
const runKey = (task: string, run: string) => JSON.stringify([task, run]);
function pause(ms: number, signal: AbortSignal) {
  return new Promise<void>(resolve => {
    if (signal.aborted) { resolve(); return; }
    const abort = () => { clearTimeout(timer); resolve(); };
    const timer = setTimeout(() => { signal.removeEventListener('abort', abort); resolve(); }, ms);
    signal.addEventListener('abort', abort, { once: true });
  });
}

export default function App() {
  const { url, navigate } = useRoute();
  const [session, setSession] = useState<Session | null>(null);
  const sessionRef = useRef<Session | null>(null);
  const connectionEpoch = useRef(0);
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [connecting, setConnecting] = useState(true);
  const [connectionError, setConnectionError] = useState('');
  const [tasks, setTasks] = useState<TaskIndex[]>([]);
  const tasksRef = useRef<TaskIndex[]>([]);
  const [views, setViews] = useState<Record<string, RunView>>({});
  const [events, setEvents] = useState<Record<string, RunEvent[]>>({});
  const [streams, setStreams] = useState<Record<string, string>>({});
  const [runErrors, setRunErrors] = useState<Record<string, string>>({});
  const [resources, setResources] = useState<Resource[]>([]);
  const [resourceLoading, setResourceLoading] = useState(false);
  const [resourceError, setResourceError] = useState('');
  const [hasMore, setHasMore] = useState(false);
  const resourceController = useRef<AbortController | null>(null);
  const resourceOffset = useRef(0);
  const [bound, setBound] = useState<Record<string, Resource[]>>({});
  const [sidebar, setSidebar] = useState(false);
  const [taskSearch, setTaskSearch] = useState('');
  const [visibleTurns, setVisibleTurns] = useState(20);
  const [operations, setOperations] = useState<Record<string, string>>({});
  const operationsRef = useRef<Record<string, string>>({});
  const [renameBusy, setRenameBusy] = useState(false);
  const [modal, setModal] = useState<'upload' | 'settings' | 'picker' | 'stop' | 'rename' | 'delete' | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<DeleteTarget | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState('');
  const [renaming, setRenaming] = useState('');
  const [renameValue, setRenameValue] = useState('');
  type Submission = { request: RunRequest; selection: Selection; demo?: boolean; choices?: Record<string, string>; environment?: ConfirmedEnvironment };
  const [submissions, setSubmissions] = useState<Record<string, Submission>>({});
  const [stopTarget, setStopTarget] = useState<RunView | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [toast, setToast] = useState('');
  const toastTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const notify = useCallback((message: string) => { setToast(message); if (toastTimer.current) clearTimeout(toastTimer.current); toastTimer.current = setTimeout(() => setToast(''), 7000); }, []);
  const storageFailure = useCallback(() => notify('浏览器无法暂存草稿；刷新前请保存问题内容。'), [notify]);
  const workspace = useWorkspace(storageFailure);
  const { restore: restoreWorkspace, open: openWorkspace, update: updateWorkspace } = workspace;
  const startOperation = (id: string, kind: string) => {
    if (operationsRef.current[id]) return false;
    operationsRef.current = { ...operationsRef.current, [id]: kind }; setOperations(operationsRef.current); return true;
  };
  const finishOperation = (id: string) => {
    const next = { ...operationsRef.current }; delete next[id]; operationsRef.current = next; setOperations(next);
  };
  const commitTasks = useCallback((next: TaskIndex[]) => {
    tasksRef.current = next; setTasks(next);
    const cache = sessionRef.current?.history === 'server' ? next.map(item => ({ ...item, runs: item.runs.filter(run => ['submitting', 'submission_unknown'].includes(run.status)) })).filter(item => item.runs.length) : next;
    if (sessionRef.current && !saveTasks(sessionRef.current.scope, cache)) notify('浏览器无法保存待确认提交的编号，请保留当前页面并记录运行编号。');
  }, [notify]);
  const applyView = useCallback((view: RunView) => {
    if (!sessionRef.current) return;
    const key = runKey(view.task_id, view.run_id);
    setViews(current => ({ ...current, [key]: view }));
    const current = tasksRef.current;
    const task = current.find(item => item.id === view.task_id);
    if (task?.runs.some(run => run.id === view.run_id && (run.status !== view.status || run.terminal !== view.terminal))) {
      commitTasks(current.map(item => item.id === view.task_id ? { ...item, runs: item.runs.map(run => run.id === view.run_id ? { ...run, status: view.status, terminal: view.terminal } : run) } : item));
    }
    setRunErrors(current => { if (!current[key]) return current; const copy = { ...current }; delete copy[key]; return copy; });
  }, [commitTasks]);
  const connect = useCallback(async () => {
    const epoch = ++connectionEpoch.current;
    const destination = window.location.pathname + window.location.search;
    const current = () => connectionEpoch.current === epoch;
    setConnecting(true); setConnectionError('');
    try {
      const identity = await api.session();
      if (!current()) return;
      if (!identity.authenticated) { clearTasks(); navigate(`/login?next=${encodeURIComponent(destination)}`, true); return; }
      if (!identity.scope || !identity.user?.id) throw new Error('当前连接身份尚未验证。');
      const capabilities = await api.capabilities();
      const saved = loadTasks(identity.scope);
      const directory = identity.history === 'server' ? await api.tasks() : saved;
      if (!current()) return;
      if (identity.history === 'server') {
        for (const pending of saved) {
          const runs = pending.runs.filter(run => ['submitting', 'submission_unknown'].includes(run.status));
          const existing = directory.find(item => item.id === pending.id);
          if (existing) existing.runs.push(...runs.filter(run => !existing.runs.some(item => item.id === run.id)));
          else if (runs.length) directory.unshift({ ...pending, runs });
        }
      }
      if (sessionRef.current?.scope !== identity.scope) {
        setViews({}); setEvents({}); setBound({}); setResources([]);
      }
      tasksRef.current = directory; setTasks(directory);
      sessionRef.current = identity; setSession(identity); setCaps(capabilities);
      const savedWorkspace = restoreWorkspace(identity.scope);
      const path = new URL(window.location.href);
      const routedId = decoded(path.pathname.match(/^\/workspace\/tasks\/([^/]+)$/)?.[1] || '');
      if (routedId && (directory.some(item => item.id === routedId) || savedWorkspace.tabs.some(tab => tab.id === routedId))) openWorkspace(routedId);
      else if (path.pathname === '/workspace') {
        const id = savedWorkspace.activeId || identifier(); openWorkspace(id);
        navigate(`/workspace/tasks/${id}`, true);
      }
    } catch (error) { if (current()) setConnectionError(errorMessage(error)); }
    finally { if (current()) setConnecting(false); }
  }, [navigate, restoreWorkspace, openWorkspace]);
  useEffect(() => { void connect(); return () => { connectionEpoch.current++; sessionRef.current = null; }; }, [connect]);
  useEffect(() => {
    const changed = (scope: string) => { if (sessionRef.current?.scope === scope) void connect(); };
    const local = (event: Event) => changed((event as CustomEvent<string>).detail);
    const channel = new BroadcastChannel('bioagent-model-api');
    channel.onmessage = event => changed(event.data?.scope);
    window.addEventListener('bioagent:model-api-change', local);
    return () => { channel.close(); window.removeEventListener('bioagent:model-api-change', local); };
  }, [connect]);
  useEffect(() => {
    const clearPrivate = () => { if (sessionRef.current) clearTasks(sessionRef.current.scope); };
    const lost = () => {
      if (!/^\/(workspace|resources|knowledge|settings\/(?:account|memory))(\/|$)/.test(window.location.pathname)) return;
      const destination = window.location.pathname + window.location.search;
      connectionEpoch.current++; clearNavigationGuard();
      if (sessionRef.current) { clearTasks(sessionRef.current.scope); clearWorkspace(sessionRef.current.scope); }
      sessionRef.current = null; setSession(null); setCaps(null); setTasks([]); tasksRef.current = []; setViews({}); setEvents({}); setBound({}); setResources([]);
      navigate(`/login?next=${encodeURIComponent(destination)}`, true);
    };
    window.addEventListener('bioagent:unauthorized', lost);
    window.addEventListener('bioagent:clear-private', clearPrivate);
    return () => { window.removeEventListener('bioagent:unauthorized', lost); window.removeEventListener('bioagent:clear-private', clearPrivate); };
  }, [navigate]);
  useEffect(() => () => { if (toastTimer.current) clearTimeout(toastTimer.current); }, []);

  const taskMatch = url.pathname.match(/^\/workspace\/tasks\/([^/]+)$/);
  const taskId = taskMatch ? decoded(taskMatch[1]) : '';
  const task = tasks.find(item => item.id === taskId);
  const tab = workspace.tabs.find(item => item.id === taskId);
  const draft = tab?.draft || freshDraft();
  const editingRun = !!tab?.editingRun;
  const details = !!tab?.details;
  const busy = operations[taskId] || '';
  const pendingSubmit = submissions[taskId] || null;
  const setPendingSubmit = (next: Submission | null, id = taskId) => setSubmissions(previous => {
    const copy = { ...previous }; if (next) copy[id] = next; else delete copy[id]; return copy;
  });
  const setDraft = (next: Draft | ((previous: Draft) => Draft), id = taskId) => updateWorkspace(id, previous => ({ draft: typeof next === 'function' ? next(previous.draft) : next }));
  const setEditingRun = (next: boolean) => updateWorkspace(taskId, { editingRun: next });
  const setDetails = (next: boolean | ((previous: boolean) => boolean)) => updateWorkspace(taskId, previous => ({ details: typeof next === 'function' ? next(previous.details) : next }));
  const runId = task?.runs.at(-1)?.id;
  const run = task?.runs.find(item => item.id === runId);
  const activeRunKey = runId ? runKey(taskId, runId) : '';
  const view = views[activeRunKey];
  const page = url.pathname === '/settings/memory' ? 'memory' : url.pathname === '/settings/account' ? 'account' : url.pathname === '/resources' ? 'resources' : url.pathname === '/knowledge' ? 'knowledge' : 'workspace';
  const validRoute = ['/workspace', '/resources', '/knowledge', '/settings/account', '/settings/memory'].includes(url.pathname) || !!taskMatch;
  useEffect(() => {
    if (!session || !taskId || (!task && !tab)) return;
    if (!tab || workspace.activeId !== taskId) openWorkspace(taskId);
    if (runId && tab?.runId !== runId) updateWorkspace(taskId, { runId });
  }, [session?.scope, taskId, !!task, !!tab, workspace.activeId, runId, tab?.runId, openWorkspace, updateWorkspace]);
  useEffect(() => { setModal(null); setStopTarget(null); }, [taskId, runId]);
  useEffect(() => { setVisibleTurns(20); }, [taskId]);
  const shownRuns = task?.runs.slice(-visibleTurns) || [];
  const shownRunIds = shownRuns.map(item => item.id).join(',');
  useEffect(() => {
    if (!session || !taskId) return;
    const controller = new AbortController();
    const scope = session.scope;
    const targets = shownRuns.filter(item => item.id !== runId && (!views[runKey(taskId, item.id)] || !terminal(views[runKey(taskId, item.id)].status)));
    void (async () => {
      for (let offset = 0; offset < targets.length && !controller.signal.aborted; offset += 4) {
        await Promise.allSettled(targets.slice(offset, offset + 4).map(async item => {
          try {
            const state = await api.view(taskId, item.id, controller.signal);
            if (!controller.signal.aborted && sessionRef.current?.scope === scope) applyView(state);
          } catch (error) {
            if (!controller.signal.aborted) setRunErrors(previous => ({ ...previous, [runKey(taskId, item.id)]: errorMessage(error) }));
          }
        }));
      }
    })();
    return () => controller.abort();
  }, [session?.scope, taskId, shownRunIds, runId, refresh, applyView]);
  useEffect(() => {
    if (runId) document.getElementById(`turn-${runId}`)?.scrollIntoView({ block: 'start' });
  }, [taskId, runId]);
  useEffect(() => { document.title = `${page === 'memory' ? '记忆管理' : page === 'account' ? '账号设置' : page === 'resources' ? '资源库' : page === 'knowledge' ? '知识库' : task?.title || '科研工作台'} · BioAgent`; }, [page, task?.title]);

  const loadResources = useCallback(async (reset = true) => {
    if (!sessionRef.current) return;
    const scope = sessionRef.current.scope;
    resourceController.current?.abort();
    const controller = new AbortController(); resourceController.current = controller;
    setResourceLoading(true); setResourceError('');
    const offset = reset ? 0 : resourceOffset.current;
    try {
      const data = await api.resources(offset, controller.signal);
      if (controller.signal.aborted || sessionRef.current?.scope !== scope) return;
      resourceOffset.current = offset + data.length;
      setResources(current => reset ? data : [...current, ...data.filter(item => !current.some(other => other.id === item.id))]);
      setHasMore(data.length === 500);
    } catch (error) { if (!controller.signal.aborted) setResourceError(errorMessage(error)); }
    finally { if (!controller.signal.aborted) setResourceLoading(false); }
  }, []);
  useEffect(() => { if (session) void loadResources(); return () => resourceController.current?.abort(); }, [session?.scope, loadResources]);
  useEffect(() => {
    if (!session) return;
    const controller = new AbortController();
    const scope = session.scope;
    const check = async () => {
      try {
        const identity = await api.session(controller.signal);
        if (!controller.signal.aborted && sessionRef.current?.scope === scope && (!identity.authenticated || identity.scope !== scope)) window.dispatchEvent(new Event('bioagent:unauthorized'));
      } catch { /* A network outage does not itself revoke a session. */ }
    };
    const timer = setInterval(() => void check(), 60000);
    window.addEventListener('focus', check);
    return () => { controller.abort(); clearInterval(timer); window.removeEventListener('focus', check); };
  }, [session?.scope]);

  useEffect(() => {
    if (!session || !taskId || !runId || run?.status === 'rejected') return;
    const controller = new AbortController();
    const scope = session.scope;
    const key = runKey(taskId, runId);
    let cursor = 0;
    let retries = 0;
    let eventRefresh: ReturnType<typeof setTimeout> | undefined;
    const current = () => !controller.signal.aborted && sessionRef.current?.scope === scope;
    const setStreamState = (state: string) => setStreams(previous => ({ ...previous, [key]: state }));
    setStreamState('connecting');
    void api.taskResources(taskId, controller.signal).then(data => { if (current()) setBound(previous => ({ ...previous, [taskId]: data.resources })); }).catch(() => {});
    const monitor = async () => {
      while (current()) {
        try {
          const state = await api.view(taskId, runId, controller.signal);
          if (!current()) return;
          applyView(state); setStreamState('connected'); setRunErrors(previous => ({ ...previous, [key]: '' })); retries = 0;
          await readEvents(taskId, runId, cursor, controller.signal, event => {
            if (!current()) return;
            cursor = Math.max(cursor, event.sequence);
            setEvents(previous => { const list = previous[key] || []; return list.some(item => item.id === event.id) ? previous : { ...previous, [key]: [...list, event].slice(-100) }; });
            clearTimeout(eventRefresh);
            eventRefresh = setTimeout(() => { void api.view(taskId, runId, controller.signal).then(next => { if (current()) { applyView(next); setStreamState('connected'); setRunErrors(previous => ({ ...previous, [key]: '' })); } }).catch(error => { if (current()) { setStreamState(monitorFailure(error)); setRunErrors(previous => ({ ...previous, [key]: errorMessage(error) })); } }); }, 150);
          });
          if (!current()) return;
          const latest = await api.view(taskId, runId, controller.signal);
          if (!current()) return;
          applyView(latest);
          if (terminal(latest.status)) { setStreamState('complete'); return; }
          await pause(latest.status === 'blocked' ? 3500 : 1000, controller.signal);
        } catch (error) {
          if (!current()) return;
          setStreamState(monitorFailure(error));
          setRunErrors(previous => ({ ...previous, [key]: error instanceof ApiError && error.status === 404 ? '暂未读取到该运行。若提交连接中断，请稍后核对原运行，不要重复提交。' : errorMessage(error) }));
          retries++; await pause(Math.min(8000, 1200 * 2 ** Math.min(retries, 3)), controller.signal);
        }
      }
    };
    void monitor();
    return () => { controller.abort(); clearTimeout(eventRefresh); };
  }, [session?.scope, taskId, runId, refresh, applyView, run?.status === 'rejected']);

  const waitingForPause = view?.status === 'pausing';
  useEffect(() => {
    if (!session || !taskId || !runId || !waitingForPause) return;
    const controller = new AbortController();
    const current = () => !controller.signal.aborted && sessionRef.current?.scope === session.scope;
    const poll = async () => {
      while (current()) {
        await pause(1000, controller.signal);
        if (!current()) return;
        try {
          const latest = await api.view(taskId, runId, controller.signal);
          if (!current()) return;
          if (latest.status !== 'pausing') { applyView(latest); return; }
        } catch { /* The next poll can recover even if the event stream is quiet. */ }
      }
    };
    void poll();
    return () => controller.abort();
  }, [session?.scope, taskId, runId, waitingForPause, applyView]);

  const memoryPending = !!view?.terminal && view.memory?.write?.status === 'pending_index';
  useEffect(() => {
    if (!session || !taskId || !runId || !memoryPending) return;
    const controller = new AbortController();
    const scope = session.scope;
    const poll = async () => {
      while (!controller.signal.aborted && sessionRef.current?.scope === scope) {
        await pause(2000, controller.signal);
        if (controller.signal.aborted) return;
        try {
          const next = await api.view(taskId, runId, controller.signal);
          if (controller.signal.aborted || sessionRef.current?.scope !== scope) return;
          applyView(next);
          if (next.memory?.write?.status !== 'pending_index') return;
        } catch { /* An index outage keeps the durable receipt; never resubmit analysis. */ }
      }
    };
    void poll();
    return () => controller.abort();
  }, [session?.scope, taskId, runId, memoryPending, applyView]);

  useEffect(() => {
    if (!session) return;
    const controller = new AbortController();
    const scope = session.scope;
    let checking = false;
    const check = async () => {
      if (checking) return;
      checking = true;
      const ids = new Set(workspace.tabs.map(tab => tab.id));
      const targets = tasksRef.current.filter(task => ids.has(task.id))
        .flatMap(task => task.runs.filter(run => !(task.id === taskId && run.id === runId) && !terminal(run.status) && run.status !== 'rejected').map(run => ({ task: task.id, run: run.id })));
      await Promise.allSettled(targets.map(async target => {
        const state = await api.view(target.task, target.run, controller.signal);
        if (!controller.signal.aborted && sessionRef.current?.scope === scope) applyView(state);
      }));
      checking = false;
    };
    void check();
    const timer = setInterval(() => void check(), 4000);
    return () => { controller.abort(); clearInterval(timer); };
  }, [session?.scope, taskId, runId, workspace.tabs.map(tab => tab.id).join(','), refresh, applyView]);

  const newTask = () => { if (!session) return; const id = identifier(); openWorkspace(id); setSidebar(false); navigate(`/workspace/tasks/${id}`); setTimeout(() => composer.current?.focus(), 50); };
  const openTask = (item: { id: string }) => { openWorkspace(item.id); setSidebar(false); navigate(`/workspace/tasks/${encodeURIComponent(item.id)}`); };
  const chooseResource = (resource: Resource) => {
    const id = workspace.activeId || identifier(); openWorkspace(id);
    updateWorkspace(id, previous => ({ editingRun: true, draft: { ...previous.draft,
      mode: resource.definition.kind === 'skill' || previous.draft.mode === 'skill' ? 'skill' : 'agent',
      focus: [...previous.draft.focus.filter(item => item.id !== resource.id), resource] } }));
    navigate(`/workspace/tasks/${id}`);
    notify('资源已加入当前对话草稿。');
  };
  const resourceRemoved = (resource: Resource) => {
    if (sessionRef.current?.user.id !== resource.owner_id) return;
    setResources(previous => previous.filter(item => item.id !== resource.id));
    for (const current of workspace.tabs) {
      if (current.draft.focus.some(item => item.id === resource.id)) updateWorkspace(current.id, previous => ({
        draft: { ...previous.draft, focus: previous.draft.focus.filter(item => item.id !== resource.id) },
      }));
    }
    setSubmissions(previous => Object.fromEntries(Object.entries(previous).filter(([, submission]) =>
      !submission.request.input_resource_ids?.includes(resource.id) && !submission.selection.resources.some(item => item.id === resource.id))));
    void loadResources();
  };
  const updateDraft = (changes: Partial<Draft>) => setDraft(previous => ({ ...previous, ...changes }));
  const agentAvailable = !!caps?.execution.available && !caps?.chat.simulated;
  const openDraft = () => { updateDraft({ mode: run?.mode || 'answer' }); setEditingRun(true); setTimeout(() => composer.current?.focus(), 50); };
  const isUnfinished = !!task?.runs.some(item => !terminal(views[runKey(taskId, item.id)]?.status || item.status) && item.status !== 'rejected');
  const canCompose = !!session && !!caps?.chat.available && !busy && (!run || (!isUnfinished && (terminal(view?.status || run.status) || run.status === 'rejected')));

  const submitRequest = async (request: RunRequest, title?: string) => {
    if (!sessionRef.current || !startOperation(request.task_id, 'submit')) return;
    const scope = sessionRef.current.scope;
    setPendingSubmit(null);
    setPendingSubmit(null, request.task_id);
    const now = new Date().toISOString();
    const item: RunIndex = { id: request.run_id, query: request.query, mode: request.mode, status: 'submitting', createdAt: now };
    const existing = tasksRef.current.find(task => task.id === request.task_id);
    const next = existing ? tasksRef.current.map(task => task.id === request.task_id ? { ...task, runs: [...task.runs, item] } : task)
      : [{ id: request.task_id, title: title || request.query.split('\n')[0].slice(0, 26), createdAt: now, runs: [item] }, ...tasksRef.current];
    commitTasks(next);
    navigate(`/workspace/tasks/${request.task_id}?run=${request.run_id}`);
    openWorkspace(request.task_id);
    // At narrow widths details is an overlay; keep approval controls reachable.
    updateWorkspace(request.task_id, { editingRun: false, details: window.matchMedia('(min-width: 1251px)').matches, runId: request.run_id });
    try {
      const state = await api.submit(request);
      if (sessionRef.current?.scope !== scope) return;
      applyView(state); setDraft(previous => ({ ...previous, query: '' }), request.task_id); setRefresh(value => value + 1);
    } catch (error) {
      if (sessionRef.current?.scope !== scope) return;
      const definite = error instanceof ApiError && error.status >= 400 && error.status < 500 && error.status !== 408;
      const status = definite ? 'rejected' : 'submission_unknown';
      commitTasks(tasksRef.current.map(task => task.id === request.task_id ? { ...task, runs: task.runs.map(run => run.id === request.run_id ? { ...run, status } : run) } : task));
      setRunErrors(previous => ({ ...previous, [runKey(request.task_id, request.run_id)]: errorMessage(error) }));
      if (!definite) setRefresh(value => value + 1);
      notify(definite ? errorMessage(error) : '提交响应未确认，正在查询原运行，暂不重复提交。');
    } finally { finishOperation(request.task_id); }
  };
  const prepareSubmission = async () => {
    if (!canCompose || !draft.query.trim()) return;
    if (draft.mode !== 'answer' && !agentAvailable) { notify(caps?.chat.account_configuration ? '本机 Python/R 分析执行尚未接入；当前可以先验证真实模型问答。' : '当前离线配置仅支持固定分析示例；可切换问答，或运行下方离线示例。'); return; }
    const inputs = draft.focus.filter(item => item.definition.kind === 'data' && item.definition.purpose !== 'knowledge');
    const skills = draft.focus.filter(item => item.definition.kind === 'skill');
    if (draft.mode === 'skill' && !skills.length) { notify('请先从资源库加入一个 Skill。'); return; }
    const choices: Record<string, string> = {};
    for (const item of draft.focus) {
      const { kind, name } = item.definition;
      if (!['tool', 'software', 'skill'].includes(kind)) continue;
      const key = `${kind}:${name}`;
      if (choices[key] && choices[key] !== item.id) { notify(`请为 ${name} 保留一个资源版本。`); return; }
      choices[key] = item.id;
    }
    const query = draft.query;
    const useMemory = !!caps?.memory.available && draft.useMemory;
    const saveMemory = !!caps?.memory.persistence_available && draft.persistMemory;
    const request: RunRequest = { task_id: taskId || identifier(), run_id: identifier(), session_id: taskId || '', query,
      input_resource_ids: inputs.map(item => item.id),
      skill_ids: draft.mode === 'answer' ? [] : skills.map(item => item.id),
      mode: draft.mode, interaction_mode: draft.interactionMode, compare_plans: draft.mode !== 'answer' && draft.comparePlans,
      review_documents: draft.mode !== 'answer' && !!caps?.retrieval.document_review,
      use_memory: useMemory, persist_memory: saveMemory, update_working_memory: saveMemory, include_memory_episodes: useMemory,
      format_output: true };
    request.session_id = request.task_id;
    if (draft.mode !== 'answer' && draft.interactionMode === 'deep') {
      request.approval = { plan: 'confirm', code: 'every_execution', result_review: { mode: 'all', step_ids: [] } };
    }
    if (draft.mode === 'answer') { await submitRequest(request); return; }
    if (!startOperation(request.task_id, 'prepare')) return;
    const scope = sessionRef.current?.scope;
    try {
      const selection = await api.prepare(request.task_id, request.interaction_mode, choices);
      if (sessionRef.current?.scope !== scope) return;
      request.binding_revision = selection.binding_revision;
      setBound(previous => ({ ...previous, [request.task_id]: selection.resources }));
      setPendingSubmit({ request, selection, choices }, request.task_id);
    } catch (error) { notify(errorMessage(error)); }
    finally { finishOperation(request.task_id); }
  };
  const confirmSubmission = async () => {
    if (!pendingSubmit || busy) return;
    const { request, selection, choices = {} } = pendingSubmit;
    if (!selection.conflicts.length) {
      if (selection.binding_revision == null) { notify('资源范围尚未绑定，请返回后重试。'); return; }
      try {
        const spec = await confirmedEnvironment(pendingSubmit.environment, caps?.execution.environment);
        if (spec !== undefined) request.environment_spec = spec;
        else delete request.environment_spec;
      } catch (error) { notify(errorMessage(error)); return; }
      await submitRequest(request, pendingSubmit.demo ? '离线分析示例' : undefined);
      return;
    }
    if (selection.conflicts.some(item => !item.candidates.some(candidate => candidate.id === choices[item.key]))) {
      notify('请先选择每一项冲突资源。'); return;
    }
    if (!startOperation(request.task_id, 'prepare')) return;
    const scope = sessionRef.current?.scope;
    try {
      const resolved = await api.prepare(request.task_id, request.interaction_mode, choices);
      if (sessionRef.current?.scope !== scope) return;
      setPendingSubmit({ ...pendingSubmit, selection: resolved, request: { ...request, binding_revision: resolved.binding_revision } }, request.task_id);
      setBound(previous => ({ ...previous, [request.task_id]: resolved.resources }));
    } catch (error) { notify(errorMessage(error)); }
    finally { finishOperation(request.task_id); }
  };
  const runDemo = async () => {
    if (busy || !session || !caps?.mcp.local_demo) return;
    const sourceId = taskId;
    const scope = session.scope;
    if (!startOperation(sourceId, 'demo')) return;
    try {
      const demo = await api.demo(identifier());
      const selection = await api.taskResources(demo.request.task_id);
      if (sessionRef.current?.scope !== scope) return;
      demo.request.session_id = demo.request.task_id;
      setPendingSubmit({ request: demo.request, selection: { ...selection, conflicts: [] }, demo: true }, sourceId);
      setBound(previous => ({ ...previous, [demo.request.task_id]: selection.resources }));
      void loadResources();
    } catch (error) { notify(errorMessage(error)); }
    finally { finishOperation(sourceId); }
  };
  const act = async (action: 'cancel' | 'pause' | 'resume' | 'decisions', body: ResumeBody = {}, target = view) => {
    if (!target) return;
    const scope = sessionRef.current?.scope;
    const allowed = action === 'cancel' ? 'cancel' : action === 'pause' ? 'pause' : body.recover_execution ? 'execution_recovery' : body.decision ? 'decision' : 'ordinary_resume';
    if (!target.available_actions.includes(allowed)) throw new Error('当前操作已不可用，请刷新运行状态。');
    if (!startOperation(target.task_id, 'action')) throw new Error('该任务的操作正在提交，请稍候。');
    try {
      if (action === 'decisions' && !body.decision) throw new Error('缺少待提交的确认内容。');
      const response = action === 'cancel' ? await api.cancel(target.task_id, target.run_id)
        : action === 'pause' ? await api.pause(target.task_id, target.run_id)
        : action === 'decisions' ? await api.decide(target.task_id, target.run_id, body.decision!)
        : await api.resume(target.task_id, target.run_id, body);
      if (sessionRef.current?.scope !== scope) return;
      applyView(response);
      setRefresh(value => value + 1);
    }
    catch (error) { if (error instanceof ApiError && error.status === 409) setRefresh(value => value + 1); throw error; }
    finally { finishOperation(target.task_id); }
  };
  const decide = async (action: string, comment: string, extra: Record<string, unknown>, target = view) => {
    const pending = target?.pending_decision;
    if (!pending || !pending.options.includes(action)) throw new Error('该确认选项已失效，请刷新状态。');
    if (!isDecisionAction(action)) throw new Error('该确认操作不受当前接口支持，请刷新页面。');
    await act('decisions', { decision: { ...extra, action, comment, decision_id: pending.id, fingerprint: pending.fingerprint } }, target);
  };
  const uploadDone = (resource: Resource) => { setResources(previous => [resource, ...previous.filter(item => item.id !== resource.id)]); notify(`已保存 ${resource.definition.artifact?.filename || resource.definition.name}`); };
  const stop = async () => {
    const target = stopTarget;
    setModal(null);
    setStopTarget(null);
    if (!target || target.task_id !== taskId) return;
    try { await act('cancel', {}, target); notify('停止请求已提交，正在核对最终状态。'); } catch (error) { notify(errorMessage(error)); }
  };
  const saveRename = async () => {
    if (!renameValue.trim() || renameBusy) return;
    setRenameBusy(true);
    try {
      if (session?.history === 'server') await api.renameTask(renaming, renameValue.trim());
      commitTasks(tasksRef.current.map(item => item.id === renaming ? { ...item, title: renameValue.trim() } : item));
      setModal(null);
    } catch (error) { notify(errorMessage(error)); }
    finally { setRenameBusy(false); }
  };
  const showDelete = (target: DeleteTarget) => {
    setDeleteTarget(target);
    setDeleteError('');
    setModal('delete');
  };
  const removeTaskTab = (id: string) => {
    const next = workspace.remove(id);
    setPendingSubmit(null, id);
    if (window.location.pathname === `/workspace/tasks/${id}`) {
      const nextId = next || identifier();
      openWorkspace(nextId);
      navigate(`/workspace/tasks/${nextId}`, true);
    }
  };
  const confirmDelete = async () => {
    if (!deleteTarget || deleteBusy || !sessionRef.current || operationsRef.current[deleteTarget.id]) return;
    const target = deleteTarget;
    const runs = target.runs;
    if (!runs) {
      const saved = tasksRef.current.find(item => item.id === target.id);
      if (saved) { showDelete(saved); return; }
      removeTaskTab(target.id);
      setModal(null); setDeleteTarget(null);
      return;
    }
    const scope = sessionRef.current.scope;
    setDeleteBusy(true); setDeleteError('');
    try {
      const result = sessionRef.current.history === 'server'
        ? await api.deleteTask(target.id, runs.map(run => run.id), true,
          [...new Set(workspace.tabs.filter(tab => tab.id !== target.id).flatMap(tab => tab.draft.focus.map(item => item.id)))]) : null;
      if (sessionRef.current?.scope !== scope) return;
      commitTasks(tasksRef.current.filter(item => item.id !== target.id));
      removeTaskTab(target.id);
      const keys = new Set(runs.map(item => runKey(target.id, item.id)));
      setViews(previous => Object.fromEntries(Object.entries(previous).filter(([key]) => !keys.has(key))));
      setEvents(previous => Object.fromEntries(Object.entries(previous).filter(([key]) => !keys.has(key))));
      setRunErrors(previous => Object.fromEntries(Object.entries(previous).filter(([key]) => !keys.has(key))));
      setBound(previous => { const copy = { ...previous }; delete copy[target.id]; return copy; });
      setModal(null); setDeleteTarget(null);
      void loadResources();
      notify(result?.cleanup_pending ? '对话已删除，部分文件清理尚未完成。' : result?.shared_resources_kept
        ? '对话已删除，其他对话共用的文件已保留。' : '对话已删除。');
    } catch (error) { setDeleteError(errorMessage(error)); }
    finally { setDeleteBusy(false); }
  };

  const workspaceHref = workspace.activeId ? `/workspace/tasks/${workspace.activeId}${workspace.tabs.find(item => item.id === workspace.activeId)?.runId ? `?run=${workspace.tabs.find(item => item.id === workspace.activeId)!.runId}` : ''}` : '/workspace';
  const followNavigation = (event: MouseEvent<HTMLAnchorElement>, path: string) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault(); navigate(path); setSidebar(false);
  };

  return <div className="app-shell">
    <a className="skip-link" href="#workspace-content">跳到主要内容</a>
    {sidebar && <button className="sidebar-backdrop" aria-label="关闭导航" onClick={() => setSidebar(false)} />}
    <aside className={`sidebar ${sidebar ? 'open' : ''}`}>
      <a className="brand" href="/" aria-label="BioAgent 官网首页"><Dna size={43} strokeWidth={1.3} /><span>BioAgent<small>RESEARCH CONSOLE</small></span></a>
      <button className="new-task button" onClick={newTask}><Plus size={20} />新建任务</button>
      <nav className="main-nav" aria-label="主导航">
        <a href={workspaceHref} className={page === 'workspace' ? 'active' : ''} aria-current={page === 'workspace' ? 'page' : undefined} onClick={event => followNavigation(event, workspaceHref)}><FlaskConical size={19} aria-hidden="true" />研究工作台</a>
        <a href="/resources" className={page === 'resources' ? 'active' : ''} aria-current={page === 'resources' ? 'page' : undefined} onClick={event => followNavigation(event, '/resources')}><Database size={19} aria-hidden="true" />资源库</a>
        <a href="/knowledge" className={page === 'knowledge' ? 'active' : ''} aria-current={page === 'knowledge' ? 'page' : undefined} onClick={event => followNavigation(event, '/knowledge')}><BookOpen size={19} aria-hidden="true" />知识库</a>
      </nav>
      <label className="search task-search"><Search size={17} /><input aria-label="搜索历史任务" placeholder="搜索历史任务" value={taskSearch} onChange={event => setTaskSearch(event.target.value)} /></label>
      <div className="history-heading">最近任务<span className="mono">{tasks.length ? String(tasks.length).padStart(2, '0') : ''}</span></div>
      <nav className="task-list" aria-label="历史任务">{tasks.filter(item => item.title.toLowerCase().includes(taskSearch.toLowerCase())).map(item => {
        const latest = item.runs.at(-1)!;
        return <div className={`task-row ${page === 'workspace' && item.id === taskId ? 'active' : ''}`} key={item.id}>
          <button title={item.title} onClick={() => openTask(item)}><MessageCircle size={15} /><span>{item.title}</span><span className={`task-state ${['blocked', 'failed', 'partial'].includes(latest.status) ? latest.status : ''}`} title={statusLabels[latest.status] || latest.status} /></button>
          <button className="rename-task" title="重命名对话" aria-label={`重命名 ${item.title}`} onClick={() => { setRenaming(item.id); setRenameValue(item.title); setModal('rename'); }}><Pencil size={14} aria-hidden="true" /></button>
          <button className="delete-task" title="删除对话" aria-label={`删除对话 ${item.title}`} onClick={() => showDelete(item)}><Trash2 size={14} aria-hidden="true" /></button>
        </div>;
      })}
        {!tasks.length && <div className="empty-history"><FileText size={26} strokeWidth={1.2} /><span>暂无历史任务</span></div>}
        {!!tasks.length && !tasks.some(item => item.title.toLowerCase().includes(taskSearch.toLowerCase())) && <p className="muted small">没有匹配的任务</p>}
      </nav>
      <div className="sidebar-settings"><a href="/settings/account" aria-current={page === 'account' ? 'page' : undefined} onClick={event => followNavigation(event, '/settings/account')}><Settings size={18} aria-hidden="true" />账号与模型设置</a>
        <a href="/settings/memory" aria-current={page === 'memory' ? 'page' : undefined} onClick={event => followNavigation(event, '/settings/memory')}><Database size={18} aria-hidden="true" />记忆管理</a>
        <button onClick={() => setModal('settings')}><Activity size={18} aria-hidden="true" />连接与运行环境</button></div>
      <div className="account-row"><span className="avatar">{session?.user.id.slice(0, 1).toUpperCase() || 'B'}</span><a href="/settings/account" onClick={event => followNavigation(event, '/settings/account')}><strong>个人空间</strong><small>{session?.localDevelopment ? '本地开发连接' : session ? '个人资料与登录安全' : '尚未连接'}</small></a></div>
    </aside>
    <main className="main-shell" id="workspace-content" tabIndex={-1}>
      <header className="topbar"><div className="breadcrumb"><IconButton label="打开导航" onClick={() => setSidebar(true)}><Menu size={20} /></IconButton><span>工作台</span><span className="slash">/</span><strong>{page === 'memory' ? '记忆管理' : page === 'account' ? '账号设置' : page === 'resources' ? '资源库' : page === 'knowledge' ? '知识库' : task?.title || '新建任务'}</strong></div>
        <div className="topbar-actions"><button className={`connection-badge ${connectionError ? 'offline' : ''}`} onClick={() => caps?.chat.account_configuration && !connectionError ? navigate('/settings/account') : setModal('settings')}><span className="status-dot" />{connecting ? '正在连接' : connectionError ? '服务未连接' : caps?.chat.account_configuration ? caps.chat.available ? '模型已配置' : '模型待配置' : caps?.chat.simulated ? '离线验证环境' : '服务已连接'}</button>
          {page === 'workspace' && <IconButton label={details ? '隐藏任务详情' : '打开任务详情'} onClick={() => setDetails(value => !value)}><PanelRight size={18} /></IconButton>}</div></header>
      {connectionError && <div className="connection-notice" role="alert"><span>{connectionError}</span><button className="text-button" onClick={() => void connect()} disabled={connecting}>重新连接</button></div>}
      {page === 'workspace' && session && caps?.chat.account_configuration && !caps.chat.available && <div className="connection-notice"><span>先配置自己的模型 API，即可在此页面进行真实问答。</span><button type="button" className="text-button" onClick={() => navigate('/settings/account')}>配置模型 API</button></div>}
      {page === 'workspace' && !!workspace.tabs.length && <nav className="task-tabs" aria-label="站内任务窗口" role="tablist">{workspace.tabs.map((item, index) => {
        const saved = tasks.find(task => task.id === item.id);
        const title = saved?.title || `任务草稿 ${index + 1}`;
        const latest = saved?.runs.find(run => run.id === item.runId) || saved?.runs.at(-1);
        const state = latest ? views[runKey(item.id, latest.id)]?.status || latest.status : '';
        return <div className="task-tab" key={item.id} role="presentation">
          <button type="button" role="tab" aria-selected={taskId === item.id} aria-controls="active-task-panel" onClick={() => openTask(item)}>
            <MessageCircle size={14} aria-hidden="true" /><span>{title}</span><small>{operations[item.id] ? '提交中' : state ? statusLabels[state] || state : item.draft.query || item.draft.focus.length ? '草稿' : '未开始'}</small>
          </button>
          <button type="button" className="task-tab-delete" title={saved ? '删除对话' : '删除草稿'}
            aria-label={`${saved ? '从标签栏删除对话' : '删除草稿'} ${title}`}
            disabled={!!operations[item.id]} onClick={() => showDelete(saved || { id: item.id, title })}>
            <X size={15} aria-hidden="true" />
          </button>
        </div>;
      })}<button type="button" className="task-tab-add" aria-label="添加站内任务窗口" onClick={newTask}><Plus size={17} /></button></nav>}
      {page === 'memory' ? session ? <Suspense fallback={<Empty title="正在加载记忆…" />}><MemoryPage key={session.scope} session={session} /></Suspense> : <Empty title={connecting ? '正在验证登录身份…' : '暂未连接账号服务'} /> : page === 'account' ? session ? <Suspense fallback={<Empty title="正在加载账号设置…" />}><AccountPage session={session} /></Suspense> : <Empty title={connecting ? '正在验证登录身份…' : '暂未连接账号服务'} /> : page !== 'workspace' ? <Suspense fallback={<Empty title="正在加载资源库…" />}><Library key={page} knowledge={page === 'knowledge'} session={session} resources={resources} loading={resourceLoading} error={resourceError}
        hasMore={hasMore} onReload={() => void loadResources()} onMore={() => void loadResources(false)} onUpload={() => setModal('upload')} onChoose={chooseResource} onRemoved={resourceRemoved} notify={notify} /></Suspense>
        : <div className={`workspace ${details ? 'with-details' : ''}`}>
          <section className={`workspace-main ${!run ? 'workspace-start' : ''}`} id="active-task-panel" role="tabpanel" aria-label="当前任务窗口">
            {!validRoute ? <Empty title="页面不存在"><button className="text-button" onClick={newTask}>返回工作台</button></Empty>
              : taskId && !task && !tab && !connecting ? <Empty title={session?.history === 'server' ? '无法打开该任务' : '此浏览器没有该任务索引'}>{session?.history === 'server' ? '任务不存在或当前账号无法访问。请从左侧选择已有任务，或新建任务。' : '请从左侧选择已有任务，或新建任务。'}<button className="text-button" onClick={newTask}>新建任务</button></Empty>
                : run ? <>
                  <div className="run-selector"><span>本对话 · {task!.runs.length} 轮</span><span className="small muted">向上滚动查看之前的问答</span></div>
                  <div className="conversation-scroll" aria-label="对话记录">
                    {task!.runs.length > visibleTurns && <button className="button earlier-turns" onClick={() => setVisibleTurns(value => value + 20)}>加载更早的对话</button>}
                    {shownRuns.map(item => {
                      const key = runKey(taskId, item.id);
                      const historical = item.id !== runId;
                      return <section className="conversation-turn" aria-label={`第 ${task!.runs.indexOf(item) + 1} 轮对话`} id={`turn-${item.id}`} key={key}>
                        <RunContent run={item} view={views[key]} historical={historical} draftScope={session?.scope} events={events[key] || []} streamState={streams[key] || ''} actionBusy={!!busy} requestError={runErrors[key] || ''}
                          ragReview={tab?.ragReview} onRagReview={draft => updateWorkspace(taskId, { ragReview: draft })}
                          planReview={tab?.planReview} onPlanReview={draft => updateWorkspace(taskId, { planReview: draft })}
                          onDecision={(action, comment, extra) => decide(action, comment, extra, views[key])}
                          onResume={() => void act('resume', {}, views[key]).catch(error => notify(errorMessage(error)))}
                          onPause={() => void act('pause', {}, views[key]).catch(error => notify(errorMessage(error)))}
                          onRecover={() => void act('resume', { recover_execution: true }, views[key]).catch(error => notify(errorMessage(error)))}
                          onStop={() => { if (views[key]) { setStopTarget(views[key]); setModal('stop'); } }} onRefresh={() => setRefresh(value => value + 1)} onNewRun={openDraft} notify={notify} />
                      </section>;
                    })}
                  </div>
                </> : <div className="welcome"><div className="molecule" aria-hidden="true"><svg viewBox="0 0 100 90"><path d="M25 24 48 10 71 24v26L48 64 25 50V24m46 26 23 13v26L71 102M48 64v20" /><circle cx="25" cy="24" r="3" /><circle cx="48" cy="10" r="3" /><circle cx="71" cy="24" r="3" /><circle cx="48" cy="64" r="3" /></svg></div>
                  <span className="eyebrow">YOUR RESEARCH STARTS HERE</span><h1><span>从一个问题，</span><span>开始你的研究。</span></h1><p>描述你的目标，选择数据，让 BioAgent 协助分析。</p></div>}
            {validRoute && (!taskId || task || tab) && <div className={`composer-area ${!run ? 'welcome-composer' : ''}`}>
              {run && editingRun && <div className="new-run-note"><MessageCircle size={14} />继续当前对话 · 之前的问答保留在上方</div>}
              <div className={`composer ${isUnfinished ? 'disabled' : ''}`}>
                {!!draft.focus.length && <div className="focus-files">{draft.focus.map(resource => <span key={resource.id}><FileText size={13} />{resource.definition.artifact?.filename || resource.definition.name}<IconButton label={`移除关注资源 ${resource.definition.name}`} onClick={() => updateDraft({ focus: draft.focus.filter(item => item.id !== resource.id) })}><X size={12} /></IconButton></span>)}</div>}
                <textarea ref={composer} aria-label="科研问题或分析目标" placeholder={isUnfinished ? '当前运行尚未结束，请先处理确认或停止。' : '描述你的科研问题或分析目标…'} value={draft.query} disabled={!canCompose}
                  onChange={event => updateDraft({ query: event.target.value })} onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void prepareSubmission(); } }} />
                <div className="composer-controls"><div className="composer-tools"><button className="button small-button" disabled={!canCompose} onClick={() => setModal('picker')}><Paperclip size={16} />添加数据</button>
                  <label className="mode-select"><Dna size={16} /><select aria-label="运行模式" disabled={!canCompose} value={draft.mode} onChange={event => updateDraft({ mode: event.target.value as Draft['mode'] })}><option value="answer">问答</option><option value="agent">Agent 分析</option><option value="skill">User Skill</option></select><ChevronDown size={13} /></label>
                  {draft.mode !== 'answer' && <label className="mode-select"><select aria-label="交互模式" disabled={!canCompose} value={draft.interactionMode} onChange={event => updateDraft({ interactionMode: event.target.value as Draft['interactionMode'] })}><option value="ordinary">普通模式</option><option value="deep">深度模式</option></select><ChevronDown size={13} /></label>}</div>
                  <div className="composer-right"><button className="button composer-settings" aria-label="任务设置" disabled={connecting || !session || !taskId} onClick={() => setModal('settings')}><Settings size={17} aria-hidden="true" /><span>任务设置</span></button><button className="send-button" aria-label={draft.mode === 'answer' ? '发送问题' : '开始分析'} title="发送（Enter），换行（Shift+Enter）" disabled={!canCompose || !draft.query.trim()} onClick={() => void prepareSubmission()}>{busy ? <Spinner /> : <Send size={18} aria-hidden="true" />}<span>{busy ? '提交中…' : draft.mode === 'answer' ? '发送问题' : '开始分析'}</span></button></div></div>
              </div>
              <div className="composer-caption"><span>{draft.mode !== 'answer' && !agentAvailable ? caps?.chat.account_configuration ? '本机分析执行尚未接入，当前先验证真实模型问答。' : '当前环境仅支持固定分析示例，普通文件分析需真实执行配置。' : draft.focus.length && draft.mode === 'answer' ? '问答模式不执行文件分析；分析数据请使用 Agent 模式。' : caps?.chat.simulated ? '离线协议模型用于验证流程，不评估科研推理质量。' : '请核对分析方案与结果；任务记录在服务端保存。'}</span><span className="mono">{draft.query.length}</span></div>
              {!run && <div className="starter-grid">{[
                { icon: FlaskConical, title: '了解分析方法', description: '讨论研究思路与分析流程', act: () => { updateDraft({ query: '请解释单细胞 RNA 测序数据分析的基本流程，以及各阶段需要注意的问题。', mode: 'answer' }); composer.current?.focus(); } },
                { icon: Activity, title: '分析实验数据', description: '先上传或选用你的数据', act: () => { updateDraft({ mode: 'agent' }); setModal('picker'); } },
                { icon: FileText, title: '整理研究报告', description: '围绕已有结果组织表达', act: () => { updateDraft({ query: '我想整理一份研究报告，请先帮助我明确需要提供哪些实验信息与分析结果。', mode: 'answer' }); composer.current?.focus(); } },
              ].map(item => <button key={item.title} className="starter-card" onClick={item.act} disabled={!session}><item.icon size={24} strokeWidth={1.3} /><span><strong>{item.title}</strong><small>{item.description}</small></span><ArrowRight size={16} /></button>)}</div>}
              {caps?.chat.simulated && caps.mcp.local_demo && !isUnfinished && <button className="demo-link text-button" onClick={() => void runDemo()} disabled={!!busy}>{busy === 'demo' ? <Spinner /> : <Sparkles size={14} />}运行固定离线示例：验证分析、确认与报告流程</button>}
            </div>}
            {!run && <div className="workspace-footer"><LockKeyhole size={14} />个人资源按当前连接身份隔离</div>}
          </section>
          {details && <RunDetails key={activeRunKey || taskId} view={view} resources={bound[taskId] || []} onClose={() => setDetails(false)} notify={notify} />}
        </div>}
    </main>
    {modal === 'upload' && <UploadDialog limit={caps?.limits.enabled === false ? null : caps?.limits.file_bytes ?? 2 * 1024 * 1024} knowledge={page === 'knowledge'} onClose={() => { setModal(null); void loadResources(); }} onUploaded={uploadDone} />}
    {modal === 'settings' && <Modal title="服务与任务设置" onClose={() => setModal(null)}><div className="modal-body">
      <section className="settings-section"><h3>服务连接</h3><dl className="metadata"><div><dt>当前身份</dt><dd>{session?.user.id || '未连接'}</dd></div><div><dt>运行环境</dt><dd>{caps?.chat.simulated ? '离线验证' : caps ? '真实服务' : '尚未读取'}</dd></div><div><dt>聊天能力</dt><dd>{caps?.chat.available ? '可用' : '不可用'}</dd></div><div><dt>分析执行</dt><dd>{caps?.execution.available ? caps.chat.simulated ? '固定示例' : '可用' : '未配置'}</dd></div></dl>
        <button className="button" onClick={() => void connect()} disabled={connecting}><RefreshCw size={15} />重新检查连接</button></section>
      {caps?.execution.backend === 'private-desktop-python-r' && caps.execution.environment && <section className="settings-section"><h3>本机 Python / R</h3><dl className="metadata">
        <div><dt>Python</dt><dd>{caps.execution.environment.installed.python?.version}</dd></div><div><dt>R</dt><dd>{caps.execution.environment.installed.r?.version}</dd></div>
        <div><dt>计算并发</dt><dd>{caps.limits.enabled === false ? '本机测试未设置并发上限' : `当前一次 ${caps.execution.compute_slots ?? 1} 个，其余等待`}</dd></div><div><dt>单次进程内存上限</dt><dd>{caps.execution.environment.memory_bytes == null ? '未设置' : `${(caps.execution.environment.memory_bytes / 1024 ** 3).toFixed(1)} GiB`}</dd></div>
      </dl><p className="small muted">Agent 会在方案中提出语言与软件包，确认后执行。各次调用通过文件衔接，输入和结果按任务保存。本机执行仅用于当前电脑测试。{caps.retrieval.managed_dependencies?.installation_enabled ? '方案批准后检查依赖，优先使用已有包；缺少的允许包可安装到受管目录。' : '当前未开启自动补包。'}</p></section>}
      <section className="settings-section" aria-label="记忆设置"><h3>记忆</h3><dl className="metadata">
        <div><dt>记忆检索</dt><dd>{caps?.memory.available ? '可用' : caps?.memory.status === 'unavailable' ? '不可用' : '未配置'}</dd></div>
        {caps?.memory.available && <div><dt>检索方式</dt><dd>{caps.memory.retrieval_backend === 'local-bge' ? '本机语义模型' : caps.memory.retrieval_backend === 'remote-bge' ? '远程语义服务' : '开发词面检索'}</dd></div>}
      </dl>{!caps?.memory.available && <p className="small muted" role="status">{caps?.memory.reason || '正在读取记忆服务状态。'}</p>}
        <label className="toggle-row"><input type="checkbox" checked={!!caps?.memory.available && draft.useMemory} disabled={!caps?.memory.available || isUnfinished} onChange={event => updateDraft({ useMemory: event.target.checked })} /><span>使用可用记忆<small>{isUnfinished ? '当前任务尚未结束，完成后可调整下一次运行设置。' : '读取当前账号共享及本任务的有效事实和历史记录；此开关不会自动保存新记忆。'}</small></span></label>
        <label className="toggle-row"><input type="checkbox" checked={!!caps?.memory.persistence_available && draft.persistMemory} disabled={!caps?.memory.persistence_available || isUnfinished} onChange={event => updateDraft({ persistMemory: event.target.checked })} /><span>保存本次记忆<small>{!caps?.memory.persistence_available && caps?.memory.available ? '请先配置当前账号的模型 API，才能提取并保存记忆。' : !caps?.memory.available && caps?.memory.persistence_available ? '历史检索暂不可用，仍可独立保存到数据库；检索服务恢复后建立索引。' : '独立于读取开关，首次使用也可单独保存；运行结束后提取有依据的事实和任务状态，保存到本任务供后续检索。'}</small></span></label>
      </section>
      <section className="settings-section"><h3>下一次运行</h3>
        <label className="field">分析交互模式<select aria-label="分析交互模式" value={draft.interactionMode} disabled={isUnfinished || draft.mode === 'answer'} onChange={event => updateDraft({ interactionMode: event.target.value as Draft['interactionMode'] })}><option value="ordinary">普通模式</option><option value="deep">深度模式</option></select></label>
        <p className="small muted">普通模式按已有资源优先规则选择；深度模式保留资源冲突供确认。两种模式都支持步骤自检与指定步骤人工审核，审核方式在方案确认时选择。</p>
        <label className="toggle-row"><input type="checkbox" checked={draft.comparePlans} disabled={isUnfinished || draft.mode === 'answer'} onChange={event => updateDraft({ comparePlans: event.target.checked })} /><span>比较候选方案<small>让 Planner 提出最多三个候选方案，在确认页选择一个后执行；可能增加模型用量。</small></span></label>
        {caps?.retrieval.automatic_documents && <p className="small muted">分析任务会自动从可用 Know-how 目录筛选资料，筛选后由你确认，无需提前挑选。</p>}
      </section>
      <p className="small muted">时间显示为北京时间（UTC+8）。站内任务共用一次登录，登录有效期为 7 天。各任务草稿暂存在当前浏览器标签页，刷新后可恢复；退出登录后清除。{session?.history === 'server' ? '已提交的任务目录、运行状态和报告从服务端读取。' : '当前连接使用本地开发身份。'}</p>
    </div></Modal>}
    {modal === 'picker' && <Modal title="添加本次关注的数据" onClose={() => setModal(null)} wide><div className="modal-body"><p className="muted small">选用的数据会加入草稿；提交分析前展示完整可访问资源范围。</p>
      <button className="button" onClick={() => setModal('upload')}><Plus size={16} />上传新文件</button>
      <div className="resource-picker">{resources.filter(resource => resource.definition.kind === 'data' && resource.definition.purpose !== 'knowledge').map(resource => <label key={resource.id}><input type="checkbox" checked={draft.focus.some(item => item.id === resource.id)} onChange={event => updateDraft({ focus: event.target.checked ? [...draft.focus, resource] : draft.focus.filter(item => item.id !== resource.id) })} /><FileText size={18} /><span>{resource.definition.artifact?.filename || resource.definition.name}<small>{resource.owner_id === '@system' ? '平台公共' : '个人资源'} · r{resource.revision}</small></span></label>)}</div>
      {!resources.some(resource => resource.definition.kind === 'data') && <Empty title="暂无可选文件">先上传文件，或稍后从资源库中选择。</Empty>}
      {hasMore && <button className="button" onClick={() => void loadResources(false)} disabled={resourceLoading}>加载更多资源</button>}
      <div className="modal-actions"><button className="button primary" onClick={() => setModal(null)}><Check size={16} />完成选择</button></div>
    </div></Modal>}
    {pendingSubmit && <Modal title="确认本次资源范围" onClose={() => { if (!busy) setPendingSubmit(null); }} wide><div className="modal-body">
      {pendingSubmit.demo ? <div className="notice amber">固定离线示例仅统计 ACGTACGT 的字母，不分析上传数据，也不验证生物学结论。</div> : <p>本次分析可访问以下已启用资源。关注文件不会排除列表中的其他资源。</p>}
      <p className="muted small">确认范围后提交运行，知识资料由后端自动筛选，随后确认实际选中的资料、分析方案和结果。</p><details><summary>查看可访问资源目录（{pendingSubmit.selection.resources.length} 项）</summary><div className="scope-list">{pendingSubmit.selection.resources.map(resource => <div key={resource.id}><FileText size={16} /><span>{resource.definition.name}</span><small>{resource.owner_id === '@system' ? '平台' : '个人'} · {resource.definition.kind} · r{resource.revision}</small></div>)}</div></details>
      {!pendingSubmit.selection.resources.length && <p className="muted">本次没有可绑定的资源。</p>}
      {caps?.execution.environment?.environment_mode === 'environment-spec/v1' && !pendingSubmit.demo && <details><summary>确认环境要求（可选）</summary>
        <p className="muted small">留空由系统按可信环境选择。问题文本中的版本不会自动成为硬约束；在此明确填写并提交后，才按您的固定要求处理。不需要选择镜像或安装位置。</p>
        <label className="field">执行语言<select value={pendingSubmit.environment?.language ?? ''} onChange={e => setPendingSubmit({ ...pendingSubmit, environment: { version: '', packages: '', ...pendingSubmit.environment, language: e.target.value as ConfirmedEnvironment['language'] } }, pendingSubmit.request.task_id)}><option value="">自动选择</option><option value="python">Python</option><option value="r">R</option></select></label>
        <label className="field">运行时版本（可留空）<input value={pendingSubmit.environment?.version ?? ''} onChange={e => setPendingSubmit({ ...pendingSubmit, environment: { language: '', packages: '', ...pendingSubmit.environment, version: e.target.value } }, pendingSubmit.request.task_id)} /></label>
        <label className="field">软件包（每行包名或 包名==版本）<textarea value={pendingSubmit.environment?.packages ?? ''} onChange={e => setPendingSubmit({ ...pendingSubmit, environment: { language: '', version: '', ...pendingSubmit.environment, packages: e.target.value } }, pendingSubmit.request.task_id)} /></label>
      </details>}
      {pendingSubmit.selection.conflicts.map(conflict => <label className="field" key={conflict.key}>选择冲突资源 · {conflict.key}<select value={pendingSubmit.choices?.[conflict.key] || ''} disabled={!!busy} onChange={event => setPendingSubmit({ ...pendingSubmit, choices: { ...pendingSubmit.choices, [conflict.key]: event.target.value } }, pendingSubmit.request.task_id)}><option value="" disabled>请选择</option>{conflict.candidates.map(item => <option key={item.id} value={item.id}>{item.definition.name} · {item.definition.version || item.id} · {item.owner_id === '@system' ? '平台' : '个人'}</option>)}</select></label>)}
      <div className="modal-actions"><button className="button" disabled={!!busy} onClick={() => setPendingSubmit(null)}>返回修改</button><button className="button primary" disabled={!!busy} onClick={() => void confirmSubmission()}><Send size={16} />{pendingSubmit.selection.conflicts.length ? '确认选择并更新范围' : '确认范围并提交'}</button></div>
    </div></Modal>}
    {modal === 'stop' && stopTarget?.task_id === taskId && <Modal title="请求停止本次运行" onClose={() => setModal(null)}><div className="modal-body"><p>后续步骤将停止推进，已有记录与文件保留。执行侧确认前会显示正在停止。</p><div className="modal-actions"><button className="button" onClick={() => setModal(null)}>返回</button><button className="button danger-button" disabled={!!busy} onClick={() => void stop()}><Square size={14} />确认请求停止</button></div></div></Modal>}
    {modal === 'rename' && <Modal title="重命名任务" onClose={() => { if (!renameBusy) setModal(null); }}><form className="modal-body" onSubmit={event => { event.preventDefault(); void saveRename(); }}><label className="field">任务名称<input value={renameValue} maxLength={80} disabled={renameBusy} onChange={event => setRenameValue(event.target.value)} /></label><div className="modal-actions"><button className="button primary" disabled={!renameValue.trim() || renameBusy}>{renameBusy && <Spinner />}保存名称</button></div></form></Modal>}
    {modal === 'delete' && deleteTarget && <Modal title={deleteTarget.runs ? '删除对话' : '删除草稿'} onClose={() => { if (!deleteBusy) setModal(null); }}><div className="modal-body">
      {deleteTarget.runs ? <>
        <p>删除“{deleteTarget.title}”及全部 {deleteTarget.runs.length} 轮问答。删除后无法从历史列表恢复，需要的报告请先下载。</p>
        <div className="notice danger">本对话专属的分析数据、生成结果和报告会一起删除。平台知识资料和其他对话共用的文件保留。</div>
        <p className="small muted">尚未结束的运行需先停止，再执行删除。</p>
      </> : <p>删除“{deleteTarget.title}”？草稿内容将丢失，资源库中的文件会保留。</p>}
      {deleteError && <p className="inline-error" role="alert">{deleteError}</p>}
      <div className="modal-actions"><button className="button" disabled={deleteBusy} onClick={() => setModal(null)}>取消</button>
        <button className="button danger-button" disabled={deleteBusy || !!operations[deleteTarget.id] || deleteTarget.runs?.some(item => !terminal(views[runKey(deleteTarget.id, item.id)]?.status || item.status))} onClick={() => void confirmDelete()}>
          {deleteBusy ? <Spinner /> : <Trash2 size={16} />}{deleteTarget.runs ? '确认删除对话' : '确认删除草稿'}</button></div>
    </div></Modal>}
    {toast && <div className="toast" role="status"><span>{toast}</span><IconButton label="关闭提示" onClick={() => setToast('')}><X size={16} /></IconButton></div>}
  </div>;
}
