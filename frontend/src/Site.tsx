import { useEffect, useState } from 'react';
import App from './App';
import PublicPages from './PublicPages';
import { clearNavigationGuard, useRoute } from './routing';
import { clearWorkspace } from './workspace';

export default function Site() {
  const { url, navigate } = useRoute();
  const [identityEpoch, setIdentityEpoch] = useState(0);
  useEffect(() => {
    const changed = (kind: string) => {
      clearNavigationGuard();
      if (kind === 'signed-out') window.dispatchEvent(new Event('bioagent:clear-private'));
      setIdentityEpoch(value => value + 1);
      if (kind === 'signed-out') { clearWorkspace(); navigate('/login', true); }
    };
    const local = (event: Event) => changed((event as CustomEvent<string>).detail);
    const channel = new BroadcastChannel('bioagent-session');
    channel.onmessage = event => { if (['signed-out', 'changed'].includes(event.data)) changed(event.data); };
    window.addEventListener('bioagent:auth-change', local);
    return () => { channel.close(); window.removeEventListener('bioagent:auth-change', local); };
  }, [navigate]);
  const privatePage = /^\/(workspace(?:\/tasks\/[^/]+)?|resources|knowledge|settings\/(?:account|memory))$/.test(url.pathname);
  return privatePage ? <App key={identityEpoch} /> : <PublicPages key={identityEpoch} path={url.pathname} />;
}
