import { useEffect, useRef, useState, type FormEvent } from 'react';
import { ArrowRight, CheckCircle2, LogOut, Monitor, RefreshCw, ShieldCheck, UserRound } from 'lucide-react';
import { auth, announceAuthChange, AuthError, unavailableAuth, type LoginSession, type Profile } from './auth';
import { errorMessage } from './api';
import { Modal, Spinner } from './components';
import { PasswordField, passwordError } from './PublicPages';
import type { Session } from './types';
import { guardNavigation, useRoute } from './routing';
import { clearTasks } from './model';
import ModelApiSection from './ModelApiSection';

function maskedEmail(email: string) { const [name, domain] = email.split('@'); return domain ? `${name.slice(0, 2)}•••@${domain}` : '尚未读取'; }
function sessionTime(value: string | null) { return value ? new Date(value).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false }) : '未提供'; }
export default function AccountPage({ session }: { session: Session | null }) {
  const { navigate } = useRoute();
  const [caps, setCaps] = useState(unavailableAuth); const [profile, setProfile] = useState<Profile | null>(null); const [sessions, setSessions] = useState<LoginSession[] | null>(null);
  const [nickname, setNickname] = useState(''); const [direction, setDirection] = useState('');
  const [current, setCurrent] = useState(''); const [password, setPassword] = useState(''); const [confirm, setConfirm] = useState('');
  const [loading, setLoading] = useState(true); const [busy, setBusy] = useState(''); const [error, setError] = useState(''); const [success, setSuccess] = useState('');
  const [revision, setRevision] = useState(0); const [dialog, setDialog] = useState<'logout' | 'sessions' | 'discard' | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [modelDirty, setModelDirty] = useState(false);
  const controller = useRef(new AbortController());
  const profileDirty = !!profile && (profile.nickname !== nickname || profile.research_direction !== direction);
  const dirty = profileDirty || modelDirty;
  useEffect(() => {
    const abort = new AbortController(); controller.current = abort; setLoading(true); setError(''); setProfile(null); setSessions(null);
    void (async () => {
      try {
        const available = await auth.capabilities(abort.signal); if (abort.signal.aborted) return; setCaps(available);
        const results = await Promise.allSettled([available.available && available.features.profile ? auth.profile(abort.signal) : Promise.resolve(null), available.available && available.features.sessions ? auth.sessions(abort.signal) : Promise.resolve(null)]);
        if (abort.signal.aborted) return;
        const [details, devices] = results;
        if (details.status === 'fulfilled' && details.value) {
          if (details.value.id !== session?.user.id) throw new Error('资料身份与当前登录身份不一致，请重新登录。');
          setProfile(details.value); setNickname(details.value.nickname); setDirection(details.value.research_direction);
        }
        if (devices.status === 'fulfilled') setSessions(devices.value?.sessions || null);
        const failure = results.find(item => item.status === 'rejected');
        if (failure?.status === 'rejected') throw failure.reason;
      } catch (error) { if (!abort.signal.aborted) { setError(errorMessage(error)); if (error instanceof AuthError && error.status === 401) announceAuthChange('signed-out'); } }
      finally { if (!abort.signal.aborted) setLoading(false); }
    })(); return () => abort.abort();
  }, [revision, session?.scope]);
  useEffect(() => {
    if (!dirty) return;
    const removeGuard = guardNavigation(() => window.confirm('修改尚未保存，确定离开吗？'));
    const beforeUnload = (event: BeforeUnloadEvent) => { event.preventDefault(); event.returnValue = ''; };
    const click = (event: MouseEvent) => {
      const anchor = (event.target as Element).closest('a[href]') as HTMLAnchorElement | null;
      if (!anchor || anchor.target === '_blank' || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || anchor.origin !== location.origin) return;
      event.preventDefault(); navigate(anchor.pathname + anchor.search + anchor.hash);
    };
    window.addEventListener('beforeunload', beforeUnload); document.addEventListener('click', click, true);
    return () => { removeGuard(); window.removeEventListener('beforeunload', beforeUnload); document.removeEventListener('click', click, true); };
  }, [dirty, navigate]);
  const run = async (kind: string, action: () => Promise<void>) => {
    if (busy) return; setBusy(kind); setError(''); setSuccess('');
    try { await action(); } catch (error) { if (!controller.current.signal.aborted) { setError(errorMessage(error)); if (error instanceof AuthError && error.status === 401) announceAuthChange('signed-out'); } }
    finally { if (!controller.current.signal.aborted) setBusy(''); }
  };
  const save = (event: FormEvent) => {
    event.preventDefault(); if (!profile || !caps.features.profile || !caps.available) return;
    if (!nickname.trim()) { setFieldErrors({ nickname: '请填写昵称。' }); return; }
    void run('profile', async () => {
      const saved = await auth.saveProfile({ nickname: nickname.trim(), research_direction: direction.trim(), expected_revision: profile.revision }, controller.current.signal);
      if (saved.id !== session?.user.id) throw new Error('资料身份与当前登录身份不一致，请重新登录。');
      setProfile(saved); setNickname(saved.nickname); setDirection(saved.research_direction); setFieldErrors({}); setSuccess('个人资料已保存。');
    });
  };
  const clearPrivate = () => { if (session) clearTasks(session.scope); announceAuthChange('signed-out'); navigate('/login', true); };
  const changePassword = (event: FormEvent) => {
    event.preventDefault(); if (!caps.available || !caps.features.password_change) return;
    const errors: Record<string, string> = {};
    if (!current) errors.current = '请输入当前密码。'; const issue = passwordError(password, caps); if (issue) errors.password = issue;
    if (confirm !== password) errors.confirm = '两次输入的密码不一致。'; setFieldErrors(errors); if (Object.keys(errors).length) return;
    void run('password', async () => {
      const result = await auth.password(current, password, controller.current.signal); if (!result.changed) throw new Error('密码修改尚未确认，请稍后重试。');
      setCurrent(''); setPassword(''); setConfirm('');
      if (result.reauthenticate) { clearPrivate(); return; }
      if (caps.features.sessions) setSessions((await auth.sessions(controller.current.signal)).sessions);
      setSuccess(result.other_sessions_revoked ? '密码已更新，其他登录会话已退出。' : '密码已更新。');
    });
  };
  return <div className="account-page"><div className="account-page-heading"><div><span className="site-kicker">YOUR RESEARCH SPACE</span><h1>账号设置</h1><p>管理个人资料与登录安全。</p></div><UserRound size={32} strokeWidth={1.2} /></div>
    {loading && <div className="notice"><Spinner />正在读取账号信息…</div>}
    {session?.localTesting && <div className="notice"><ShieldCheck size={18} />本地账号测试环境：邮件写入本机测试收件箱，未确定的规则保留待配置状态。</div>}
    {!loading && (!caps.available || session?.localDevelopment) && <div className="account-preview-note"><ShieldCheck size={20} /><div><strong>{session?.localDevelopment ? '本地验证身份' : '账号服务尚未接通'}</strong><p>正式资料、邮箱与登录设备将在账号服务接通后显示。当前没有可修改的邮箱账号。</p><button className="text-button" disabled={!!busy || loading} onClick={() => setRevision(value => value + 1)}><RefreshCw size={13} />重新检查</button></div></div>}
    {error && !dialog && <div className="notice danger" role="alert">{error}<button className="text-button" disabled={!!busy} onClick={() => dirty ? setDialog('discard') : setRevision(value => value + 1)}>重新读取</button></div>}
    {success && <div className="notice" role="status"><CheckCircle2 size={17} />{success}</div>}
    {session && caps.features.model_api && <ModelApiSection scope={session.scope} onDirty={setModelDirty} />}
    <section className="account-section"><header><h2>个人资料</h2><p>昵称用于展示，研究方向可选填。</p></header><form noValidate onSubmit={save}><div className="account-identity"><span className="account-avatar">{(profile?.nickname || 'B').slice(0, 1).toUpperCase()}</span><div><strong>{profile?.nickname || '尚未读取个人资料'}</strong><span>{profile ? maskedEmail(profile.email) : '邮箱尚未绑定'}</span></div>{profile && <span className={`badge ${profile.email_verified ? 'green' : 'amber'}`}>{profile.email_verified ? '邮箱已验证' : '邮箱未验证'}</span>}</div>
      <label className="site-field">昵称<input value={nickname} disabled={!profile || !!busy} maxLength={40} autoComplete="nickname" onChange={event => setNickname(event.target.value)} aria-invalid={!!fieldErrors.nickname} />{fieldErrors.nickname && <small className="field-error">{fieldErrors.nickname}</small>}</label>
      <label className="site-field">研究方向 <small>选填</small><input value={direction} disabled={!profile || !!busy} maxLength={160} placeholder="例如：单细胞组学、分子生物学" onChange={event => setDirection(event.target.value)} /><small>仅用于个人资料展示。</small></label>
      <div className="account-section-actions"><span>{profileDirty ? '有尚未保存的修改' : '账号归属与历史任务不会因昵称改变。'}</span><button className="button primary" disabled={!profile || !profileDirty || !!busy}>{busy === 'profile' && <Spinner />}保存修改</button></div></form></section>
    <section className="account-section"><header><h2>密码与安全</h2><p>改密成功后，包含当前会话在内的全部登录会话都会退出。重新登录一次即可访问站内任务，已提交的分析继续运行。</p></header><form noValidate onSubmit={changePassword}><fieldset disabled={!caps.available || !caps.features.password_change || !!busy} className="password-fieldset"><PasswordField name="current-password" label="当前密码" value={current} onChange={setCurrent} autoComplete="current-password" error={fieldErrors.current} /><div className="account-password-grid"><PasswordField name="new-password" label="新密码" value={password} onChange={setPassword} hint={caps.available && caps.password.min_length !== null && caps.password.max_length !== null ? `${caps.password.min_length}–${caps.password.max_length} 位` : undefined} error={fieldErrors.password} /><PasswordField name="new-password-confirm" label="确认新密码" value={confirm} onChange={setConfirm} error={fieldErrors.confirm} /></div><div className="account-section-actions"><a href="/forgot-password">忘记当前密码？</a><button className="button" disabled={!!busy}>{busy === 'password' && <Spinner />}更新密码</button></div></fieldset></form></section>
    <section className="account-section"><header><h2>登录会话</h2><p>时间显示为北京时间（UTC+8）。退出账号不会取消已提交的任务。</p></header>{sessions === null ? <div className="account-no-sessions"><Monitor size={23} /><span>{loading ? '正在读取登录会话…' : '暂未提供可核验的登录设备信息。'}</span></div> : !sessions.length ? <p className="muted">没有可显示的登录会话。</p> : <div className="account-sessions">{sessions.map(item => <article key={item.id}><Monitor size={23} /><div><strong>{item.device || '设备信息未提供'}</strong><span>最近活动：{sessionTime(item.last_seen_at)}</span><small>登录于 {sessionTime(item.created_at)}</small></div>{item.current && <span className="badge green">当前会话</span>}</article>)}</div>}
      <div className="account-section-actions"><button className="button" disabled={!caps.available || !caps.features.sessions || !!busy || !sessions?.some(item => !item.current)} onClick={() => setDialog('sessions')}>退出其他会话</button><button className="button account-logout" disabled={!caps.available || !caps.features.logout || !!busy} onClick={() => setDialog('logout')}><LogOut size={15} />退出登录</button></div></section>
    <a className="site-text-link account-return" href="/workspace">返回研究工作台<ArrowRight size={14} /></a>
    {dialog && <Modal title={dialog === 'logout' ? '退出当前账号' : dialog === 'sessions' ? '退出其他登录会话' : '重新读取个人资料'} onClose={() => { if (!busy) setDialog(null); }}><div className="modal-body"><p>{dialog === 'logout' ? `退出后需要重新登录，已提交的任务会继续按自身状态运行。${dirty ? '尚未保存的个人资料修改将丢弃。' : ''}` : dialog === 'sessions' ? '服务端确认撤销后，其他设备需要重新登录。当前会话将保留。' : '当前尚未保存的资料修改将丢弃，改为读取服务端的最新资料。'}</p>{error && <div className="notice danger" role="alert">{error}</div>}<div className="modal-actions"><button className="button" disabled={!!busy} onClick={() => setDialog(null)}>返回</button><button className="button primary" disabled={!!busy} onClick={() => {
      if (dialog === 'discard') { setDialog(null); setRevision(value => value + 1); return; }
      void run(dialog, async () => {
        if (dialog === 'logout') { const result = await auth.logout(controller.current.signal); if (result.authenticated !== false) throw new Error('服务端尚未确认退出，请重试。'); clearPrivate(); }
        else { const result = await auth.revokeOthers(controller.current.signal); if (!result.revoked) throw new Error('会话撤销尚未确认，请重试。'); setSessions((await auth.sessions(controller.current.signal)).sessions); setSuccess('其他登录会话已退出。'); }
        setDialog(null);
      });
    }}>{busy && <Spinner />}确认{dialog === 'discard' ? '重新读取' : '退出'}</button></div></div></Modal>}
  </div>;
}
