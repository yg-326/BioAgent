import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { ArrowDown, ArrowRight, BookOpen, Check, CheckCircle2, ChevronRight, Database, Dna, Eye, EyeOff, FileCheck2, FileText, FlaskConical, Layers3, LockKeyhole, Menu, MessageCircle, RefreshCw, ShieldCheck, Terminal, Workflow } from 'lucide-react';
import { auth, announceAuthChange, AuthError, unavailableAuth, type AuthCapabilities, type Policy, type WebsiteSession } from './auth';
import { errorMessage } from './api';
import { IconButton, Markdown, Modal, Spinner } from './components';
import { safeReturn, useRoute } from './routing';
import { clearTasks } from './model';
import './public.css';

export function Brand() {
  return <a className="site-brand" href="/" aria-label="BioAgent 官网首页"><Dna size={34} strokeWidth={1.4} /><span>BioAgent<small>RESEARCH, IN PROGRESS.</small></span></a>;
}
function PublicHeader({ session }: { session: WebsiteSession | null }) {
  const [menu, setMenu] = useState(false);
  const destination = session?.authenticated ? '/workspace' : '/register';
  const links = <><a href="/#capabilities">能力介绍</a><a href="/#workflow">使用流程</a><a href="/guide">使用文档</a></>;
  return <header className="site-header"><div className="site-container"><Brand /><nav className="site-desktop-nav" aria-label="官网导航">{links}</nav><div className="site-header-actions">
    <a className="site-login-link" href={session?.authenticated ? '/settings/account' : '/login'}>{session?.authenticated ? '个人账号' : '登录'}</a>
    <a className="button primary site-header-cta" href={destination}>{session?.authenticated ? '进入工作台' : '开始使用'}<ArrowRight size={15} /></a>
    <span className="site-menu-toggle"><IconButton label="打开官网导航" onClick={() => setMenu(true)}><Menu size={22} /></IconButton></span>
  </div></div>{menu && <Modal title="网站导航" onClose={() => setMenu(false)}><nav className="site-mobile-nav" aria-label="手机官网导航" onClick={() => setMenu(false)}>{links}<a href={destination}>开始研究<ArrowRight size={16} /></a></nav></Modal>}</header>;
}
export function SiteFooter() {
  return <footer className="site-footer site-container"><div><Brand /><p>让每一个分析步骤，都有迹可循。</p></div><nav aria-label="页脚导航"><a href="/guide">使用文档</a><a href="/terms">用户协议</a><a href="/privacy">隐私政策</a></nav><small>© {new Date().getFullYear()} BioAgent</small></footer>;
}
function MolecularArt() {
  return <svg className="site-molecule" viewBox="0 0 480 410" fill="none" aria-hidden="true"><defs><radialGradient id="molecular-glow"><stop stopColor="#79ff97" stopOpacity=".16" /><stop offset="1" stopColor="#79ff97" stopOpacity="0" /></radialGradient></defs><circle cx="240" cy="205" r="200" fill="url(#molecular-glow)" /><g stroke="#79ff97" strokeOpacity=".36" strokeWidth="1"><path d="m90 165 62-36 62 36v72l-62 36-62-36zm124 0 62-36 62 36v72l-62 36-62-36m-62-108V57l62-36 62 36v72m62 36 62-36 62 36v72l-62 36-62-36M152 273v72l62 36 62-36v-72M90 165 28 129m62 108-62 36m310-36 62 36v72" /></g>{[[90,165],[152,129],[214,165],[276,129],[338,165],[338,237],[276,273],[214,237],[152,273],[90,237],[152,57],[276,57],[214,21],[400,129],[400,273],[214,381],[276,345]].map(([x,y], i) => <g key={i}><circle cx={x} cy={y} r="7" fill="#79ff97" fillOpacity=".06" /><circle cx={x} cy={y} r="2.5" fill="#79ff97" fillOpacity={i % 3 ? '.8' : '.4'} /></g>)}<g fill="#647d6b" fontFamily="Consolas, monospace" fontSize="9"><text x="110" y="200">QUESTION</text><text x="248" y="200">METHOD</text><text x="180" y="310">EVIDENCE</text></g></svg>;
}
function ProductPreview() {
  return <div className="product-preview" aria-label="工作台流程示例，内容仅用于展示"><header><span><Terminal size={14} /> BIOAGENT / WORKSPACE</span><span className="preview-label">示例内容</span></header><div className="preview-body">
    <div className="preview-sidebar"><span className="preview-new"><span>＋</span> 新建研究</span><small>当前任务</small><span className="preview-selected"><FlaskConical size={14} />探索分析思路</span><span><Database size={14} />数据与资源</span><span><BookOpen size={14} />知识与方法</span><div className="preview-sidebar-bottom"><span className="status-dot" />个人研究空间</div></div>
    <div className="preview-conversation"><div className="preview-user"><span>研究问题</span><p>我有一组实验数据，如何制定合适的分析方案？</p></div><div className="preview-agent"><Dna size={24} /><div><strong>BioAgent</strong><p>先明确研究目标、数据结构与对照条件，再一起确认分析路径。</p><div className="preview-plan"><div><Workflow size={15} /><strong>分析方案</strong><span>等待你的确认</span></div>{['核对数据结构与实验分组', '确定分析方法与关键参数', '整理结果、证据和可下载文件'].map((step, i) => <p key={step}><span>0{i + 1}</span>{step}<Check size={12} /></p>)}<div className="preview-confirm"><ShieldCheck size={13} />确认方案后，才进入下一步</div></div></div></div><div className="preview-input">继续补充你的研究目标…<span>↑</span></div></div>
  </div><footer><LockKeyhole size={12} />只读流程预览 · 不会创建或执行任务</footer></div>;
}
function Home({ session }: { session: WebsiteSession | null }) {
  const destination = session?.authenticated ? '/workspace' : '/register';
  return <><section className="site-hero site-container"><div className="hero-copy"><span className="site-kicker"><span className="status-dot" />A WORKSPACE FOR YOUR NEXT DISCOVERY</span><h1>从科研问题，<br />到<span>可追溯的</span><br className="hero-mobile-break" />分析过程。</h1><p>把问题、数据与方法放在同一个工作台。<br />与 BioAgent 一起制定方案、推进分析，回看每一步的依据。</p><div className="hero-actions"><a className="button primary" href={destination}>开始研究<ArrowRight size={17} /></a><a className="button" href="#workflow">了解使用流程<ArrowDown size={16} /></a></div><div className="hero-assurance"><span><FileCheck2 size={14} />方案由你确认</span><span><Layers3 size={14} />过程可回看</span><span><FileText size={14} />结果可导出</span></div></div><div className="hero-visual"><MolecularArt /><div className="hero-coordinate">BIO / AGENT<br /><span>QUESTION → METHOD → EVIDENCE</span></div></div></section>
    <section className="preview-section site-container"><div className="section-caption"><span className="site-kicker">INSIDE THE WORKSPACE</span><span>研究在推进，过程也被记录。</span></div><ProductPreview /></section>
    <section className="site-capabilities site-container" id="capabilities"><div className="section-intro"><span className="site-kicker">BUILT AROUND YOUR RESEARCH</span><h2>不同的问题，<br />合适的研究方式。</h2><p>从澄清思路到逐步分析，<br />始终由你掌握研究方向。</p></div><div className="capability-rows">{[
      { id: '01', icon: MessageCircle, title: '问答', tag: 'THINK IT THROUGH', text: '讨论研究思路，理解分析方法，整理下一步需要的信息。', hint: '适合 · 方法讨论、概念解释、研究表达' },
      { id: '02', icon: FlaskConical, title: 'Agent 分析', tag: 'WORK STEP BY STEP', text: '围绕数据制定方案，经你确认后推进执行，保留过程与结果。', hint: '适合 · 有明确目标的数据分析' },
      { id: '03', icon: Workflow, title: 'Skill 工作流', tag: 'BUILD ON A METHOD', text: '围绕经过整理的方法组织任务，让相似研究沿用清晰的步骤。', hint: '规划接入 · 网站入口将在服务支持后开放' },
    ].map(item => <article key={item.id}><span className="capability-number">{item.id}</span><item.icon size={29} strokeWidth={1.2} /><div><div className="capability-title"><h3>{item.title}</h3><span>{item.tag}</span></div><p>{item.text}</p><small>{item.hint}</small></div></article>)}</div></section>
    <section className="site-flow" id="workflow"><div className="site-container"><span className="site-kicker">FROM QUESTION TO UNDERSTANDING</span><h2>一个问题，四步展开。</h2><div className="flow-steps">{[
      { icon: MessageCircle, title: '提出问题', text: '描述研究目标，补充实验背景。' }, { icon: Database, title: '准备数据', text: '上传数据，选用相关资料与方法。' }, { icon: ShieldCheck, title: '确认方案', text: '核对分析步骤、参数与资源范围。' }, { icon: FileCheck2, title: '查看结果', text: '阅读报告，回看证据，下载产物。' },
    ].map((step, i) => <article key={step.title}><div><span>0{i + 1}</span><step.icon size={24} strokeWidth={1.3} /></div><h3>{step.title}</h3><p>{step.text}</p></article>)}</div><a className="site-text-link" href="/guide">阅读完整使用指南<ArrowRight size={15} /></a></div></section>
    <section className="site-cta site-container"><span className="site-kicker">THE NEXT QUESTION IS YOURS.</span><h2>让你的下一个问题，<br />有一个开始的地方。</h2><a className="button primary" href={destination}>{session?.authenticated ? '进入工作台' : '创建账号，开始研究'}<ArrowRight size={17} /></a>{!session?.authenticated && <p>已有账号？<a href="/login">登录 BioAgent</a></p>}{session?.authenticated && 'localDevelopment' in session && session.localDevelopment && <p>当前连接为本地验证环境。</p>}</section>
  </>;
}

export function PasswordField({ label, value, onChange, autoComplete = 'new-password', error, hint, name, disabled = false }: { label: string; value: string; onChange: (value: string) => void; autoComplete?: string; error?: string; hint?: string; name: string; disabled?: boolean }) {
  const [visible, setVisible] = useState(false);
  return <label className="site-field" htmlFor={name}>{label}<span className="password-input"><input id={name} name={name} aria-label={label} disabled={disabled} type={visible ? 'text' : 'password'} value={value} onChange={event => onChange(event.target.value)} autoComplete={autoComplete} aria-invalid={!!error} aria-describedby={error || hint ? `${name}-hint` : undefined} maxLength={1024} /><button type="button" disabled={disabled} aria-label={`${visible ? '隐藏' : '显示'}${label}`} onClick={() => setVisible(!visible)}>{visible ? <EyeOff size={18} /> : <Eye size={18} />}</button></span>{(error || hint) && <small id={`${name}-hint`} className={error ? 'field-error' : ''}>{error || hint}</small>}</label>;
}
const emailValid = (email: string) => /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
export function passwordError(password: string, caps: AuthCapabilities) {
  if (caps.password.min_length === null || caps.password.max_length === null) return '密码规则待配置，请稍后再试。';
  return password.length < caps.password.min_length || password.length > caps.password.max_length ? `请输入 ${caps.password.min_length}–${caps.password.max_length} 位密码。` : '';
}
function AuthForm({ path, caps, loading, session, retry }: { path: string; caps: AuthCapabilities; loading: boolean; session: WebsiteSession | null; retry: () => void }) {
  const { url, navigate } = useRoute();
  const kind = path === '/register' ? 'register' : path === '/forgot-password' ? 'forgot' : path === '/reset-password' ? 'reset' : 'login';
  const next = safeReturn(url.searchParams.get('next'));
  const [email, setEmail] = useState(''); const [nickname, setNickname] = useState(''); const [code, setCode] = useState('');
  const [password, setPassword] = useState(''); const [confirm, setConfirm] = useState(''); const [agreed, setAgreed] = useState(false);
  const [errors, setErrors] = useState<Record<string, string>>({}); const [message, setMessage] = useState(''); const [success, setSuccess] = useState('');
  const [busy, setBusy] = useState(''); const [completed, setCompleted] = useState(false); const [retryAt, setRetryAt] = useState(0); const [now, setNow] = useState(Date.now());
  const retrySeconds = Math.max(0, Math.ceil((retryAt - now) / 1000));
  const controller = useRef(new AbortController());
  const [token] = useState(() => {
    if (kind !== 'reset') return '';
    const current = new URL(window.location.href);
    return new URLSearchParams(current.hash.slice(1)).get('token') || current.searchParams.get('token') || '';
  });
  useEffect(() => {
    if (kind !== 'reset') return;
    const current = new URL(window.location.href); current.searchParams.delete('token'); current.hash = '';
    window.history.replaceState({}, '', current.pathname + current.search);
  }, [kind]);
  useEffect(() => { controller.current = new AbortController(); return () => controller.current.abort(); }, []);
  useEffect(() => { if (!retryAt) return; const timer = setInterval(() => setNow(Date.now()), 500); return () => clearInterval(timer); }, [retryAt]);
  const legalReady = !!caps.legal.terms_version && !!caps.legal.privacy_version;
  const bootstrap = caps.registration_mode === "first_account";
  const passwordReady = caps.password.min_length !== null && caps.password.max_length !== null;
  const enabled = caps.available && caps.features[kind === 'login' ? 'login' : kind === 'register' ? 'registration' : 'password_reset'] && (kind !== 'register' || bootstrap || legalReady);
  const titles = { login: ['欢迎回来。', '登录你的个人研究空间。'], register: ['开始你的研究。', '创建账号，保留每一次探索的过程。'], forgot: ['找回密码。', '输入注册邮箱，获取密码重置指引。'], reset: ['设置新密码。', '使用新的密码，重新进入研究空间。'] };
  const clearPassword = () => { setPassword(''); setConfirm(''); };
  const finishSession = (identity: WebsiteSession) => {
    if (!identity.authenticated || !identity.scope || !identity.user?.id) throw new Error('账号服务未确认登录会话，请重试。');
    clearPassword(); announceAuthChange('changed'); navigate(next, true);
  };
  const sendCode = async () => {
    if (busy || retrySeconds || !enabled) return;
    if (!emailValid(email.trim())) { setErrors({ email: '请输入有效的邮箱地址。' }); return; }
    setBusy('code'); setMessage(''); setErrors({});
    try {
      const result = await auth.sendCode(email.trim(), controller.current.signal);
      if (!result.accepted || !Number.isFinite(result.retry_after_seconds) || result.retry_after_seconds < 0) throw new Error('未收到验证码发送确认，请稍后核对邮箱。');
      setNow(Date.now()); setRetryAt(Date.now() + result.retry_after_seconds * 1000); setSuccess('验证码请求已受理，请查看邮箱。');
    } catch (error) { if (!controller.current.signal.aborted) { if (error instanceof AuthError && error.retryAfter) { setNow(Date.now()); setRetryAt(Date.now() + error.retryAfter * 1000); } setMessage(errorMessage(error)); } }
    finally { if (!controller.current.signal.aborted) setBusy(''); }
  };
  const submit = async (event: FormEvent) => {
    event.preventDefault(); if (!enabled || busy) return;
    const validation: Record<string, string> = {};
    if (kind !== 'reset' && !emailValid(email.trim())) validation.email = '请输入有效的邮箱地址。';
    if (kind === 'register' && !nickname.trim()) validation.nickname = '请填写昵称。';
    if (kind === 'register' && !bootstrap && !code.trim()) validation.code = '请填写邮箱验证码。';
    if (kind === 'login' && !password) validation.password = '请输入密码。';
    if (kind === 'register' || kind === 'reset') { const issue = passwordError(password, caps); if (issue) validation.password = issue; }
    if (kind === 'reset' && confirm !== password) validation.confirm = '两次输入的密码不一致。';
    if (kind === 'register' && !bootstrap && !agreed) validation.agreed = '请阅读并同意用户协议和隐私政策。';
    if (kind === 'reset' && !token) validation.token = '缺少有效的重置链接，请重新找回密码。';
    setErrors(validation); setMessage(''); setSuccess('');
    if (Object.keys(validation).length) return;
    setBusy('submit');
    try {
      const signal = controller.current.signal;
      if (kind === 'login') finishSession(await auth.login(email.trim(), password, signal));
      if (kind === 'register') {
        const result = await auth.register({ nickname: nickname.trim(), email: email.trim(), code: code.trim(), password, terms_version: caps.legal.terms_version || "", privacy_version: caps.legal.privacy_version || "" }, signal);
        if (!result.created) throw new Error('账号服务尚未确认注册完成，请重试。');
        clearPassword(); setCode('');
        if (result.session.authenticated) finishSession(result.session);
        else { setSuccess('账号创建成功，请前往登录。'); setCompleted(true); }
      }
      if (kind === 'forgot') { const result = await auth.forgot(email.trim(), signal); if (!result.accepted) throw new Error('恢复请求尚未受理，请稍后重试。'); setSuccess('如果该邮箱可接收账号恢复信息，你将收到后续指引。请检查收件箱和垃圾邮件。'); setCompleted(true); }
      if (kind === 'reset') {
        const result = await auth.reset(token, password, signal);
        if (!result.changed) throw new Error('密码修改尚未确认，请稍后重试。');
        if (result.session_revoked) {
          if (result.cleared_scope) clearTasks(result.cleared_scope);
          announceAuthChange('signed-out', false);
        }
        clearPassword(); setSuccess('密码已重置，请使用新密码登录。'); setCompleted(true);
      }
    } catch (error) { if (!controller.current.signal.aborted) setMessage(errorMessage(error)); }
    finally { if (!controller.current.signal.aborted) setBusy(''); }
  };
  const input = (id: string, label: string, value: string, change: (value: string) => void, options: { type?: string; autoComplete?: string; maxLength?: number; inputMode?: 'numeric' } = {}) => <label className="site-field" htmlFor={id}>{label}<input id={id} name={id} aria-label={label} value={value} disabled={!!busy || completed} onChange={event => { change(event.target.value); setErrors(current => ({ ...current, [id]: '' })); }} aria-invalid={!!errors[id]} aria-describedby={errors[id] ? `${id}-error` : undefined} {...options} />{errors[id] && <small id={`${id}-error`} className="field-error">{errors[id]}</small>}</label>;
  return <div className="auth-layout site-container"><aside className="auth-story"><span className="site-kicker">A CLEARER PATH TO DISCOVERY</span><h1>让问题，<br />成为研究的起点。</h1><p>从最初的想法，到每一步的分析。<br />在这里，继续你的探索。</p><MolecularArt /><div className="auth-story-footer"><ShieldCheck size={18} /><span>你的方案，你来确认。<small>研究过程与结果，随时回看。</small></span></div></aside>
    <section className="auth-card" aria-labelledby="auth-heading">{['login', 'register'].includes(kind) && <nav className="auth-tabs" aria-label="账号入口"><a className={kind === 'login' ? 'active' : ''} href={`/login?next=${encodeURIComponent(next)}`}>登录</a><a className={kind === 'register' ? 'active' : ''} href={`/register?next=${encodeURIComponent(next)}`}>注册</a></nav>}
      <span className="site-kicker">{kind === 'login' ? 'WELCOME BACK' : kind === 'register' ? 'CREATE YOUR ACCOUNT' : 'ACCOUNT RECOVERY'}</span><h2 id="auth-heading">{titles[kind][0]}</h2><p className="auth-description">{bootstrap && kind === "register" ? "创建本地部署的首个账号。邮箱仅作登录标识，无需收取验证码。" : titles[kind][1]}</p>
      {loading ? <div className="auth-availability"><Spinner />正在检查账号服务…</div> : !enabled ? <div className="auth-availability"><LockKeyhole size={17} /><div><strong>{bootstrap && kind === 'register' ? '此部署已完成首次开户，请使用已有账号登录。' : caps.pending_configuration?.length ? '账号服务已接通，相关规则待配置。' : caps.available && !legalReady && kind === 'register' ? '注册将在正式协议发布后开放。' : '账号服务尚未接通。'}</strong><p>{bootstrap && kind === 'register' ? '首次开户入口已关闭，已有账号和任务保持保留。' : caps.pending_configuration?.length ? '未确定的规则保留为空，配置完成后开放对应操作。' : '页面已可预览，暂不接受账号提交。'}</p><button className="text-button" type="button" onClick={retry}><RefreshCw size={12} />重新检查</button></div></div> : null}
      {session?.authenticated && <div className="auth-session-note">{session.localDevelopment ? '当前为本地验证身份。' : '你已登录。'}<a href={next}>进入工作台<ArrowRight size={13} /></a></div>}
      {kind === 'reset' && !token && <div className="notice amber">链接中没有重置凭据。<a href="/forgot-password">重新找回密码</a></div>}
      <form noValidate onSubmit={event => void submit(event)} aria-busy={!!busy}>
        {kind === 'register' && input('nickname', '昵称', nickname, setNickname, { autoComplete: 'nickname', maxLength: 40 })}
        {kind !== 'reset' && input('email', '邮箱', email, value => { setEmail(value); setCode(''); setRetryAt(0); setSuccess(''); }, { type: 'email', autoComplete: 'email', maxLength: 254 })}
        {kind === 'register' && !bootstrap && <div className="code-field">{input('code', '邮箱验证码', code, setCode, { autoComplete: 'one-time-code', maxLength: 12, inputMode: 'numeric' })}<button className="button" type="button" disabled={!enabled || !!busy || retrySeconds > 0} onClick={() => void sendCode()}>{busy === 'code' ? <Spinner /> : retrySeconds ? `${retrySeconds} 秒后重发` : '发送验证码'}</button></div>}
        {kind !== 'forgot' && <PasswordField name="password" label={kind === 'reset' ? '新密码' : '密码'} value={password} onChange={setPassword} disabled={!!busy || completed} autoComplete={kind === 'login' ? 'current-password' : 'new-password'} error={errors.password} hint={kind !== 'login' && caps.available && passwordReady ? `${caps.password.min_length}–${caps.password.max_length} 位，建议使用较长且独有的密码。` : undefined} />}
        {kind === 'reset' && <PasswordField name="confirm-password" label="确认新密码" value={confirm} onChange={setConfirm} disabled={!!busy || completed} error={errors.confirm} />}
        {kind === 'login' && caps.features.password_reset && <div className="auth-forgot"><a href="/forgot-password">忘记密码？</a></div>}
        {kind === 'register' && !bootstrap && <div className="agreement"><label><input type="checkbox" checked={agreed} onChange={event => setAgreed(event.target.checked)} disabled={!legalReady} aria-describedby={errors.agreed ? 'agreement-error' : undefined} /><span>我已阅读并同意<a href="/terms" target="_blank" rel="noopener">用户协议</a>与<a href="/privacy" target="_blank" rel="noopener">隐私政策</a></span></label>{errors.agreed && <small id="agreement-error" className="field-error">{errors.agreed}</small>}</div>}
        {message && <div className="auth-feedback error" role="alert">{message}</div>}{errors.token && <div className="auth-feedback error" role="alert">{errors.token}</div>}
        {success && <div className="auth-feedback success" role="status"><CheckCircle2 size={17} /><span>{success}{(kind === 'register' || kind === 'reset') && <a href={`/login?next=${encodeURIComponent(next)}`}>前往登录<ArrowRight size={13} /></a>}</span></div>}
        <button className="button primary auth-submit" type="submit" disabled={loading || !enabled || !!busy || (kind === 'reset' && !token) || completed}>{busy === 'submit' ? <Spinner /> : null}{busy === 'submit' ? '正在提交…' : kind === 'login' ? '登录' : kind === 'register' ? '创建账号' : kind === 'forgot' ? '发送重置指引' : '保存新密码'}{!busy && <ArrowRight size={16} />}</button>
      </form><div className="auth-bottom">{kind === 'login' ? <>还没有账号？<a href={`/register?next=${encodeURIComponent(next)}`}>立即注册</a></> : kind === 'register' ? <>已有账号？<a href={`/login?next=${encodeURIComponent(next)}`}>前往登录</a></> : <a href="/login">返回登录</a>}</div>
    </section></div>;
}

function Guide({ accountsAvailable }: { accountsAvailable: boolean }) {
  return <article className="site-document site-container"><a className="site-text-link" href="/">← 返回官网</a><span className="site-kicker">GETTING STARTED</span><h1>从第一个问题开始。</h1><p className="document-lead">按自己的研究目标选择模式，在确认关键步骤后继续。</p><div className="guide-grid">{[
    ['01', '描述你的目标', '在工作台输入研究问题与实验背景。问答适合讨论方法和整理思路；需要执行数据分析时，选择 Agent 分析。'],
    ['02', '准备数据与资料', '在资源库上传分析数据，在知识库保存参考文档。选用文件会加入任务草稿，点击发送之前不会启动任务。提交分析时，请核对页面列出的完整可访问资源范围。'],
    ['03', '审核方案与结果', '等待确认时，阅读步骤、参数和方法。可以确认继续，或填写修改意见。具体可操作项以当前任务显示为准；断开页面连接不会自动停止任务。'],
    ['04', '保存并继续研究', '在结果页查看报告、执行记录与实际产物，下载所需文件。继续追问会创建新运行，并保留原运行记录。'],
  ].map(([number, title, text]) => <section key={number}><span>{number}</span><div><h2>{title}</h2><p>{text}</p></div></section>)}</div><section className="guide-note"><h2>本地预览中可以做什么？</h2><p>当前工作台支持文件保存与预览、离线问答、固定分析示例以及报告下载。固定示例用于验证确认和执行流程，不能分析任意上传文件，也不能用于判断科研推理质量。</p><p>{accountsAvailable ? "本地账号服务已接通，未确定的规则配置后才开放对应操作。测试邮件保存在本机测试收件箱；登录后的任务目录由服务端提供，可在同一账号的其他浏览器读取。" : "邮箱账号服务尚待接通。本地历史列表保存在当前浏览器；清除浏览器数据会丢失本地任务目录，跨设备历史需要账号与任务接口支持。"}</p><a className="button" href="/workspace">打开本地工作台<ArrowRight size={15} /></a></section></article>;
}
function PolicyPage({ kind }: { kind: 'terms' | 'privacy' }) {
  const [policy, setPolicy] = useState<Policy | null>(null); const [loading, setLoading] = useState(true); const [error, setError] = useState('');
  useEffect(() => { const controller = new AbortController(); setLoading(true); void auth.policy(kind, controller.signal).then(setPolicy).catch(error => { if (!controller.signal.aborted && !(error instanceof AuthError && [404, 503].includes(error.status))) setError(errorMessage(error)); }).finally(() => { if (!controller.signal.aborted) setLoading(false); }); return () => controller.abort(); }, [kind]);
  return <article className="site-document policy-document site-container"><span className="site-kicker">{kind === 'terms' ? 'TERMS OF SERVICE' : 'PRIVACY POLICY'}</span><h1>{kind === 'terms' ? '用户协议' : '隐私政策'}</h1>{loading ? <p><Spinner />正在读取正式文本…</p> : policy?.published && policy.markdown ? <><p className="muted">版本 {policy.version} {policy.updated_at ? `· ${new Date(policy.updated_at).toLocaleDateString('zh-CN', { timeZone: 'Asia/Shanghai' })}` : ''}</p><Markdown text={policy.markdown} /></> : <div className="guide-note"><h2>正式文本尚未发布。</h2><p>{error || '当前页面用于预留公开阅读入口。正式服务条款与隐私政策发布、账号服务接通后，才会开放注册。'}</p><a className="site-text-link" href="/">返回官网<ArrowRight size={14} /></a></div>}</article>;
}

export default function PublicPages({ path }: { path: string }) {
  const [session, setSession] = useState<WebsiteSession | null>(null); const [caps, setCaps] = useState(unavailableAuth); const [loading, setLoading] = useState(true); const [revision, setRevision] = useState(0);
  useEffect(() => {
    const controller = new AbortController(); setLoading(true);
    void Promise.allSettled([auth.capabilities(controller.signal), auth.session(controller.signal)]).then(([capabilities, identity]) => {
      if (controller.signal.aborted) return;
      // Confirmed logout/expired sessions must not restore old private drafts after a reset.
      if (identity.status === 'fulfilled' && !identity.value.authenticated) clearTasks();
      setCaps(capabilities.status === 'fulfilled' ? capabilities.value : unavailableAuth);
      setSession(identity.status === 'fulfilled' ? identity.value : null); setLoading(false);
    }); return () => controller.abort();
  }, [revision]);
  useEffect(() => { document.title = `${({ '/': '科研分析工作空间', '/login': '登录', '/register': '注册', '/forgot-password': '找回密码', '/reset-password': '重设密码', '/guide': '使用指南', '/terms': '用户协议', '/privacy': '隐私政策' } as Record<string, string>)[path] || '页面不存在'} · BioAgent`; }, [path]);
  let content: ReactNode;
  if (path === '/') content = <Home session={session} />;
  else if (['/login', '/register', '/forgot-password', '/reset-password'].includes(path)) content = <AuthForm key={path} path={path} caps={caps} loading={loading} session={session} retry={() => setRevision(value => value + 1)} />;
  else if (path === '/guide') content = <Guide accountsAvailable={caps.available} />;
  else if (path === '/terms' || path === '/privacy') content = <PolicyPage key={path} kind={path === '/terms' ? 'terms' : 'privacy'} />;
  else content = <article className="site-document site-container"><span className="site-kicker">404 / PAGE NOT FOUND</span><h1>暂时找不到这个页面。</h1><a className="button" href="/">返回官网<ChevronRight size={16} /></a></article>;
  return <div className="public-site"><a className="skip-link" href="#site-main">跳到主要内容</a><PublicHeader session={session} /><main id="site-main">{content}</main><SiteFooter /></div>;
}
