import { createContext, useContext, useEffect, useState } from 'react';

export const ReviewDraftScope = createContext('');
const prefix = 'bioagent.review-drafts.v1.';
export function clearReviewDrafts(scope?: string) {
  try { for (const key of Object.keys(sessionStorage)) if (key.startsWith(scope ? prefix + encodeURIComponent(scope) + '.' : prefix)) sessionStorage.removeItem(key); } catch { /* Storage can be unavailable in private browsing. */ }
}
export function useReviewDraft<T>(id: string, initial: T): [T, (value: T | ((old: T) => T)) => void] {
  const scope = useContext(ReviewDraftScope);
  const key = scope ? prefix + encodeURIComponent(scope) + '.' + id : '';
  const [value, setValue] = useState<T>(() => {
    if (!key) return initial;
    try {
      const saved = sessionStorage.getItem(key); if (!saved) return initial;
      const parsed = JSON.parse(saved);
      if (initial !== undefined && (parsed === null || typeof parsed !== typeof initial || Array.isArray(parsed) !== Array.isArray(initial))) return initial;
      return parsed as T;
    } catch { return initial; }
  });
  useEffect(() => { if (key) { try { sessionStorage.setItem(key, JSON.stringify(value)); } catch { /* Keep the in-memory draft if browser storage is full. */ } } }, [key, value]);
  return [value, setValue];
}
