import { useCallback, useRef, useState } from 'react';
import { freshDraft } from './model';
import { clearReviewDrafts } from './review-drafts';
import type { Draft, PlanReviewDraft, RagReviewDraft } from './types';

export interface TaskTab {
  id: string;
  draft: Draft;
  editingRun: boolean;
  details: boolean;
  runId?: string;
  ragReview?: RagReviewDraft;
  planReview?: PlanReviewDraft;
}
interface Workspace { tabs: TaskTab[]; activeId: string }
const prefix = 'bioagent.workspace.v1.';
const empty = (): Workspace => ({ tabs: [], activeId: '' });
const newTab = (id: string): TaskTab => ({ id, draft: freshDraft(), editingRun: false, details: false });

export function clearWorkspace(scope?: string) {
  clearReviewDrafts(scope);
  try {
    for (const key of Object.keys(sessionStorage)) {
      if (scope ? key === prefix + scope : key.startsWith(prefix)) sessionStorage.removeItem(key);
    }
  } catch { /* Storage may be unavailable in private browsing. */ }
}

function read(scope: string): Workspace {
  try {
    const saved = JSON.parse(sessionStorage.getItem(prefix + scope) || 'null');
    if (!saved || !Array.isArray(saved.tabs)) return empty();
    const seen = new Set<string>();
    const tabs = saved.tabs.filter((tab: TaskTab) => {
      if (!tab || typeof tab.id !== 'string' || !/^[a-zA-Z0-9_-]{1,128}$/.test(tab.id) || seen.has(tab.id)) return false;
      const draft = tab.draft;
      if (!draft || typeof draft.query !== 'string' || !['answer', 'agent', 'skill'].includes(draft.mode)
        || typeof draft.useMemory !== 'boolean' || !Array.isArray(draft.focus)
        || !draft.focus.every(resource => resource && typeof resource.id === 'string' && resource.definition && typeof resource.definition.name === 'string')) return false;
      if (draft.persistMemory !== undefined && typeof draft.persistMemory !== 'boolean') return false;
      if (draft.interactionMode !== undefined && !['ordinary', 'deep'].includes(draft.interactionMode)) return false;
      if (draft.comparePlans !== undefined && typeof draft.comparePlans !== 'boolean') return false;
      draft.interactionMode ??= 'ordinary';
      draft.comparePlans ??= false;
      draft.persistMemory = !!draft.persistMemory;
      seen.add(tab.id); return true;
    });
    return { tabs, activeId: seen.has(saved.activeId) ? saved.activeId : tabs[0]?.id || '' };
  } catch { return empty(); }
}

// Each internal task has a stable ID before submission. Drafts stay in this
// browser tab, scoped to the authenticated account; API keys never enter here.
export function useWorkspace(onStorageFailure: () => void) {
  const [state, setState] = useState<Workspace>(empty);
  const reference = useRef({ scope: '', state: empty() });
  const warned = useRef(false);
  const commit = useCallback((next: Workspace) => {
    const scope = reference.current.scope;
    if (!scope) return;
    reference.current.state = next; setState(next);
    try { sessionStorage.setItem(prefix + scope, JSON.stringify(next)); }
    catch { if (!warned.current) { warned.current = true; onStorageFailure(); } }
  }, [onStorageFailure]);
  const restore = useCallback((scope: string) => {
    if (reference.current.scope !== scope) {
      const next = read(scope); reference.current = { scope, state: next }; setState(next); warned.current = false;
    }
    return reference.current.state;
  }, []);
  const open = useCallback((id: string) => {
    const current = reference.current.state;
    commit({ activeId: id, tabs: current.tabs.some(tab => tab.id === id) ? current.tabs : [...current.tabs, newTab(id)] });
  }, [commit]);
  const update = useCallback((id: string, change: Partial<TaskTab> | ((tab: TaskTab) => Partial<TaskTab>)) => {
    const current = reference.current.state;
    commit({ ...current, tabs: current.tabs.map(tab => tab.id === id ? { ...tab, ...(typeof change === 'function' ? change(tab) : change) } : tab) });
  }, [commit]);
  const remove = useCallback((id: string) => {
    const current = reference.current.state;
    const tabs = current.tabs.filter(tab => tab.id !== id);
    const activeId = current.activeId === id ? tabs[0]?.id || '' : current.activeId;
    commit({ tabs, activeId });
    return activeId;
  }, [commit]);
  return { ...state, restore, open, update, remove };
}
