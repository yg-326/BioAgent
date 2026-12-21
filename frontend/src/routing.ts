import { useCallback, useEffect, useState } from 'react';

let guard: (() => boolean) | null = null;
let acceptedHref = window.location.href;
const checkedPop = new WeakSet<Event>();
export function guardNavigation(check: () => boolean) {
  guard = check;
  return () => { if (guard === check) guard = null; };
}
export function clearNavigationGuard() { guard = null; }

export function useRoute() {
  const [url, setUrl] = useState(() => new URL(window.location.href));
  useEffect(() => {
    const changed = (event: Event) => {
      if (event.isTrusted && !checkedPop.has(event)) {
        checkedPop.add(event);
        if (guard && !guard()) window.history.pushState({}, '', acceptedHref);
        acceptedHref = window.location.href;
      }
      setUrl(new URL(window.location.href));
    };
    window.addEventListener('popstate', changed);
    return () => window.removeEventListener('popstate', changed);
  }, []);
  const navigate = useCallback((path: string, replace = false) => {
    if (guard && !guard()) return;
    if (replace) window.history.replaceState({}, '', path); else window.history.pushState({}, '', path);
    acceptedHref = window.location.href;
    window.dispatchEvent(new PopStateEvent('popstate'));
  }, []);
  return { url, navigate };
}

// Only resume known private pages on this origin. Reject protocol-relative URLs,
// control characters, backslashes and encoded variants before URL normalization.
export function safeReturn(value: string | null): string {
  if (!value || !value.startsWith('/') || value.startsWith('//') || /[\\\u0000-\u0020]/.test(value)) return '/workspace';
  try {
    const path = decodeURIComponent(value);
    if (/[\\\u0000-\u0020]/.test(path) || path.startsWith('//')) return '/workspace';
    const url = new URL(value, window.location.origin);
    if (url.origin !== window.location.origin || !/^\/(workspace(?:\/tasks\/[^/]+)?|resources|knowledge|settings\/(?:account|memory))$/.test(url.pathname)) return '/workspace';
    const run = url.searchParams.get('run');
    return url.pathname + (run && /^[a-zA-Z0-9_-]{1,128}$/.test(run) ? `?run=${run}` : '');
  } catch { return '/workspace'; }
}
