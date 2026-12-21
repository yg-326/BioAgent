import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { CheckCircle2, Eye, EyeOff, KeyRound, RefreshCw } from 'lucide-react';
import { auth, announceAuthChange, AuthError } from './auth';
import { errorMessage } from './api';
import { Modal, Spinner } from './components';
import { modelMessages, type ModelConfiguration } from './model-api';
import { timeLabel } from './model';

export default function ModelApiSection({ scope, onDirty }: { scope: string; onDirty: (dirty: boolean) => void }) {
  const [settings, setSettings] = useState<ModelConfiguration | null>(null);
  const [key, setKey] = useState('');
  const [baseURL, setBaseURL] = useState('');
  const [modelName, setModelName] = useState('');
  const [visible, setVisible] = useState(false);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [confirmDelete, setConfirmDelete] = useState(false);
  const controller = useRef(new AbortController());
  const dirty = useRef(false);
  const running = useRef(false);
  useEffect(() => {
    dirty.current = !!key || !!settings && (baseURL !== settings.base_url || modelName !== settings.models.main);
    onDirty(dirty.current);
  }, [key, baseURL, modelName, settings, onDirty]);
  const failed = useCallback((error: unknown) => {
    if (controller.current.signal.aborted) return;
    setError(errorMessage(error));
    if (error instanceof AuthError && error.status === 401) announceAuthChange('signed-out');
  }, []);
  const reload = useCallback(async () => {
    try {
      const data = await auth.modelConfiguration(controller.current.signal);
      if (!controller.current.signal.aborted) { setSettings(data); setBaseURL(data.base_url); setModelName(data.models.main); setError(''); }
    } catch (error) { failed(error); }
  }, [failed]);
  useEffect(() => {
    const abort = new AbortController(); controller.current = abort;
    void reload();
    const channel = new BroadcastChannel('bioagent-model-api');
    channel.onmessage = event => {
      if (event.data?.scope !== scope) return;
      if (dirty.current || running.current) setError(modelMessages.model_configuration_changed);
      else void reload();
    };
    return () => { abort.abort(); channel.close(); };
  }, [scope, reload]);
  const changed = () => {
    window.dispatchEvent(new CustomEvent('bioagent:model-api-change', { detail: scope }));
    const channel = new BroadcastChannel('bioagent-model-api'); channel.postMessage({ scope }); channel.close();
  };
  const run = async (kind: string, action: () => Promise<ModelConfiguration>) => {
    if (running.current) return;
    running.current = true; setBusy(kind); setError(''); setNotice('');
    try {
      const result = await action();
      if (controller.current.signal.aborted) return;
      setSettings(result); setBaseURL(result.base_url); setModelName(result.models.main);
      if (kind === 'save') { setKey(''); setVisible(false); onDirty(false); setNotice('账号模型配置已保存；后续任务使用此配置。'); }
      if (kind === 'delete') { setKey(''); onDirty(false); setVisible(false); setConfirmDelete(false); setNotice('模型 API 配置已删除，任务记录保留。'); }
      if (kind === 'check') setNotice(result.checks && Object.values(result.checks).every(check => check.ok) ? '主模型和辅助模型连接检查均已通过。' : '连接检查未全部通过，请查看下方具体原因。');
      changed();
    } catch (error) { failed(error); }
    finally { running.current = false; if (!controller.current.signal.aborted) setBusy(''); }
  };
  const modelChanged = !!settings && (baseURL !== settings.base_url || modelName !== settings.models.main);
  const save = (event: FormEvent) => {
    event.preventDefault(); if (!settings || !key.trim()) return;
    void run('save', () => auth.saveModelKey(key.trim(), settings.revision, controller.current.signal, baseURL.trim(), modelName.trim()));
  };
  return <section className="account-section model-api-section" aria-labelledby="model-api-title">
    <header><h2 id="model-api-title"><KeyRound size={19} />模型 API</h2><p>配置自己的 OpenAI-compatible API。各模型角色共用此端点和模型；结构化输出能力需由供应商支持，网络出口仍由部署者配置。</p></header>
    {!settings && !error && <p className="muted"><Spinner />正在读取模型配置…</p>}
    {error && <div className="notice danger" role="alert">{error}<button type="button" className="text-button" disabled={!!busy} onClick={() => void reload()}>重新读取模型配置</button></div>}
    {notice && <div className="notice" role="status"><CheckCircle2 size={17} />{notice}</div>}
    {settings && <>
      <div className="model-api-summary"><span className={`badge ${settings.configured ? 'green' : 'amber'}`}>{settings.configured ? '已配置' : '尚未配置'}</span><small>密钥在服务端加密保存，保存后不显示完整密钥。</small></div>
      <dl className="metadata model-api-models">{(['main', 'auxiliary'] as const).map(role => <div key={role}><dt>{role === 'main' ? '主模型' : '辅助模型'}</dt><dd><code>{settings.models[role]}</code><span className={settings.checks?.[role]?.ok ? 'green-text' : 'muted'}>{settings.checks?.[role] ? settings.checks[role].ok ? '已连接' : modelMessages[settings.checks[role].code] || '连接检查未通过' : '尚未检查'}</span></dd></div>)}</dl>
      {settings.checked_at && <p className="small muted">上次检查：{timeLabel(settings.checked_at, true)}</p>}
      <form noValidate autoComplete="off" onSubmit={save}>
        <label className="site-field">Base URL<input aria-label="Model API Base URL" value={baseURL} onChange={event => setBaseURL(event.target.value)} disabled={!!busy} maxLength={2048} placeholder="https://api.example.com/v1" /></label>
        <label className="site-field">Model<input aria-label="Model name" value={modelName} onChange={event => setModelName(event.target.value)} disabled={!!busy} maxLength={256} /></label>
        <label className="site-field" htmlFor="model-api-key">API Key</label>
        <div className="model-api-key-field"><input id="model-api-key" name="model-api-key" type={visible ? 'text' : 'password'} value={key} onChange={event => setKey(event.target.value)} maxLength={4096} disabled={!!busy} spellCheck={false} autoComplete="off" placeholder={settings.configured ? '输入新密钥以替换现有配置' : '输入你的 DeepSeek API Key'} /><button type="button" className="icon-button" aria-label={visible ? '隐藏 API 密钥' : '显示 API 密钥'} disabled={!!busy} onClick={() => setVisible(value => !value)}>{visible ? <EyeOff size={18} /> : <Eye size={18} />}</button></div>
        <p className="small muted">连接检查会发送简短请求，可能产生少量服务商 API 费用。保存操作不会自动调用模型。</p>
        <div className="model-api-actions"><button className="button primary" disabled={!key.trim() || !!busy}>{busy === 'save' && <Spinner />}{settings.configured ? '替换 API 配置' : '保存 API 配置'}</button><button type="button" className="button" disabled={!settings.configured || !!busy || !!key || modelChanged} onClick={() => void run('check', () => auth.checkModelKey(settings.revision, controller.current.signal))}>{busy === 'check' ? <Spinner /> : <RefreshCw size={15} />}检查模型连接</button><button type="button" className="text-button danger-text" disabled={!settings.configured || !!busy || !!key || modelChanged} onClick={() => setConfirmDelete(true)}>删除 API 配置</button></div>
      </form>
    </>}
    {confirmDelete && settings && <Modal title="删除模型 API 配置" onClose={() => { if (!busy) setConfirmDelete(false); }}><div className="modal-body"><p>删除后无法发起新的模型调用，已有任务记录保留。之后可以重新填写密钥。</p>{error && <p role="alert" className="inline-error">{error}</p>}<div className="modal-actions"><button type="button" className="button" disabled={!!busy} onClick={() => setConfirmDelete(false)}>返回</button><button type="button" className="button danger-button" disabled={!!busy} onClick={() => void run('delete', () => auth.deleteModelKey(settings.revision, controller.current.signal))}>{busy && <Spinner />}确认删除配置</button></div></div></Modal>}
  </section>;
}
