import { useCallback, useEffect, useState } from 'react';
import { Brain, RefreshCw } from 'lucide-react';
import { api, errorMessage } from './api';
import { Empty, Modal, Spinner } from './components';
import type { MemoryAuditPage, MemoryEpisode, MemoryFact, Session } from './types';
import './memory-page.css';

type Action = { kind: 'retract' | 'isolate' | 'correct'; fact: MemoryFact } | { kind: 'forget'; episode: MemoryEpisode };
const dateLabel = (value: string) => new Date(value).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', dateStyle: 'medium', timeStyle: 'short' });
const scopeLabel = (scope: MemoryFact['scope']) => scope.kind === 'user' ? '当前账号' : `${scope.kind === 'task' ? '任务' : '项目'}：${scope.id}`;
const statusLabel = (fact: MemoryFact) => fact.status === 'retracted' ? '已撤回' : fact.status === 'superseded' ? '已被新事实替代' :
  fact.status === 'expired' || Date.parse(fact.expires_at) <= Date.now() ? '已过期' : '有效';
const auditValue = (value: unknown) => value && typeof value === 'object' && 'value' in value ? String(value.value) : '未记录';
const auditAction = (value: unknown) => ({ create: '新增', correct: '修正原事实', create_correction: '新增修正记录', retract: '撤回',
  supersede: '替代', expire: '过期', forget_source: '来源遗忘', feedback_retract: '反馈撤回' }[String(value)] || String(value));

export default function MemoryPage({ session }: { session: Session }) {
  const [tab, setTab] = useState<'facts' | 'episodes'>('facts');
  const [status, setStatus] = useState('active');
  const [facts, setFacts] = useState<MemoryFact[]>([]);
  const [episodes, setEpisodes] = useState<MemoryEpisode[]>([]);
  const [next, setNext] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [action, setAction] = useState<Action | null>(null);
  const [reason, setReason] = useState('');
  const [replacement, setReplacement] = useState('');
  const [includeForgotten, setIncludeForgotten] = useState(false);
  const [audit, setAudit] = useState<{ factId: string; page: MemoryAuditPage } | null>(null);
  const load = useCallback(async (offset = 0, signal?: AbortSignal) => {
    setLoading(true); setError('');
    try {
      if (tab === 'facts') {
        const data = await api.memoryFacts(offset, status, signal);
        if (signal?.aborted) return;
        setFacts(previous => offset ? [...previous, ...data.items] : data.items); setNext(data.next_offset);
      } else {
        const data = await api.memoryEpisodes(offset, signal, includeForgotten);
        if (signal?.aborted) return;
        setEpisodes(previous => offset ? [...previous, ...data.items] : data.items); setNext(data.next_offset);
      }
    } catch (failure) { if (!signal?.aborted) setError(errorMessage(failure)); }
    finally { if (!signal?.aborted) setLoading(false); }
  }, [tab, status, session.scope, includeForgotten]);
  useEffect(() => {
    const controller = new AbortController();
    setFacts([]); setEpisodes([]); setNext(null); setNotice('');
    setAudit(null); setAction(null); setReason(''); setReplacement('');
    void load(0, controller.signal);
    return () => controller.abort();
  }, [load]);
  const confirm = async () => {
    if (!action || busy) return;
    setBusy(true); setError('');
    try {
      if (action.kind === 'forget') {
        const result = await api.forgetMemoryEpisode(action.episode.id);
        setNotice(result.index_cleanup === 'complete' ? '历史记忆已遗忘。' : '历史记忆已停止召回，向量清理将在检索服务可用时完成。');
      } else if (action.kind === 'correct') {
        if (!replacement.trim() || !reason.trim()) throw new Error('请填写新值和修正原因。');
        await api.correctMemoryFact(action.fact, replacement, reason);
        setNotice('修正已保存为新的用户陈述，原事实和变更审计保留；不会冒充原执行已证实的新结果。');
      } else {
        await api.retractMemoryFact(action.fact, reason.trim() || (action.kind === 'isolate' ? '用户隔离异常记忆' : '用户撤回事实'));
        setNotice(action.kind === 'isolate' ? '异常事实已隔离（撤回），不再进入后续可信历史上下文。' : '事实已撤回，后续记忆检索将不再采用它。');
      }
      setAction(null); await load();
    } catch (failure) { setError(errorMessage(failure)); }
    finally { setBusy(false); }
  };
  const showAudit = async (factId: string, offset = 0) => {
    setBusy(true); setError('');
    try { const page = await api.memoryFactAudit(factId, offset); setAudit(previous => ({ factId, page: { ...page,
      items: offset && previous?.factId === factId ? [...previous.page.items, ...page.items] : page.items } })); }
    catch (failure) { setError(errorMessage(failure)); } finally { setBusy(false); }
  };
  const retryIndex = async (episode: MemoryEpisode) => {
    setBusy(true); setError('');
    try { await api.retryMemoryEpisode(episode.id); setNotice('已提交该记忆的索引补偿；请刷新核对真实结果。'); await load(); }
    catch (failure) { setError(errorMessage(failure)); } finally { setBusy(false); }
  };
  const items = tab === 'facts' ? facts : episodes;
  return <div className="library-page memory-page"><section className="library-main">
    <header className="page-heading"><div><span className="eyebrow">PERSONAL MEMORY</span><h1><Brain size={26} aria-hidden="true" />记忆管理</h1>
      <p>查看当前账号保存的事实与历史任务，核对来源和适用范围。</p></div>
      <button className="button" disabled={loading || busy} onClick={() => void load()}><RefreshCw size={17} aria-hidden="true" />刷新记忆</button></header>
    <p className="library-hint">普通任务保存的记忆仅适用于原任务。此处列出本账号的记录，不会自动将任务记忆提升为跨任务偏好。</p>
    <div className="memory-toolbar"><div className="tabs" aria-label="记忆类型">
      <button className={tab === 'facts' ? 'active' : ''} disabled={busy} onClick={() => setTab('facts')}>事实记忆</button>
      <button className={tab === 'episodes' ? 'active' : ''} disabled={busy} onClick={() => setTab('episodes')}>历史任务</button></div>
      {tab === 'facts' && <label>事实状态<select value={status} disabled={busy} onChange={event => setStatus(event.target.value)} aria-label="事实状态">
        <option value="active">有效事实</option><option value="all">全部状态</option><option value="retracted">已撤回</option><option value="superseded">已替代</option><option value="expired">已过期</option></select></label>}
      {tab === 'episodes' && <label><input type="checkbox" checked={includeForgotten} onChange={event => setIncludeForgotten(event.target.checked)} />显示已遗忘及待清理记录</label>}</div>
    {notice && <p className="notice green" role="status" aria-label="记忆管理提示">{notice}</p>}
    {error && !action && <p className="notice danger" role="alert">{error}</p>}
    <div className="memory-list" aria-busy={loading}>
      {tab === 'facts' ? facts.map(fact => <article className="memory-card" key={fact.id} aria-label={`事实 ${fact.entity} ${fact.relation}`}>
        <header><div><strong>{fact.entity} · {fact.relation}</strong><span className="badge">{statusLabel(fact)}</span></div>
          <div><button className="button" disabled={busy || fact.status !== 'active'} onClick={() => { setError(''); setReason(''); setAction({ kind: 'retract', fact }); }}>撤回事实</button>
          <button className="button" disabled={busy || fact.status !== 'active'} onClick={() => { setError(''); setReason(''); setAction({ kind: 'isolate', fact }); }}>隔离异常</button>
          <button className="button" disabled={busy} onClick={() => { setError(''); setReason(''); setReplacement(fact.value); setAction({ kind: 'correct', fact }); }}>修正事实</button>
          <button className="button" disabled={busy} onClick={() => void showAudit(fact.id)}>变更记录</button></div></header>
        <p className="memory-value">{fact.value}</p><p className="small muted">{scopeLabel(fact.scope)} · 来源：{fact.source === 'user' ? '用户输入' : '执行结果'} · {dateLabel(fact.created_at)}</p>
        <details><summary>查看证据与有效期</summary><p className="small">有效期至：{dateLabel(fact.expires_at)} · 修订 {fact.revision}</p>
          <p className="small">验证：{fact.validation_status === 'evidence_verified' ? '具体执行证据已核验' : fact.validation_status === 'user_asserted' ? '用户陈述，未独立证明科学结论' : fact.validation_status === 'unverified' ? '具体结论尚未验证，不进入可信历史上下文' : '旧记录验证状态未知，不作为可信历史事实注入'}</p>
          {(fact.supporting_sources || []).map((source, index) => <p className="small" key={index}>来源 Run：{String(source.run_id)} · Task：{String(source.task_id)} · {source.active ? '来源可用' : '来源已遗忘，仅供审计'}</p>)}
          {fact.evidence.map((item, index) => <blockquote key={index}>{item.excerpt}<small>消息：{item.message_id}</small></blockquote>)}</details>
      </article>) : episodes.map(episode => <article className="memory-card" key={episode.id} aria-label={`历史记忆 ${episode.run_id}`}>
        <header><strong>{dateLabel(episode.created_at)}{episode.forgotten ? ' · 已遗忘' : ''}</strong>{!episode.forgotten && <button className="button" disabled={busy} onClick={() => { setError(''); setAction({ kind: 'forget', episode }); }}>遗忘记忆</button>}</header>
        <p className="small muted">原始摘要仅供核查，未经验证的自由结论不会直接注入。</p>
        <p className="memory-value">{episode.summary}</p><p className="small muted">{scopeLabel(episode.scope)} · 运行：{episode.run_id}</p>
        <p className="small">{episode.forgotten ? episode.index?.index_status === 'deleted' ? '已停止召回，向量清理已完成。' : '已停止召回，向量清理尚未确认完成。' : episode.index?.status === 'ready' ? '向量索引已就绪；实际召回仍受事实状态与范围限制。' : episode.index ? '记忆已保存，索引尚未就绪。' : '检索模型未启用，索引状态未核实。'}</p>
        {episode.verified_summary && <details><summary>查看经过验证的历史摘要</summary><p>{episode.verified_summary}</p></details>}
        {episode.index && <p className="small">索引：{episode.index.index_status || episode.index.status} · 已尝试 {episode.index.attempts || 0} 次{episode.index.error_code ? ` · ${episode.index.error_code}` : ''}</p>}
        {episode.index?.retryable && (episode.index.error_code || episode.index.status === 'failed' || episode.forgotten) && <button className="button" disabled={busy} onClick={() => void retryIndex(episode)}>重试索引补偿</button>}
      </article>)}
      {!items.length && !loading && !error && <Empty title={tab === 'facts' ? '当前筛选下没有事实记忆' : '尚无历史任务记忆'}>开启任务中的“保存本次记忆”，完成后可在此核对。</Empty>}
      {loading && <p role="status" aria-label="读取记忆"><Spinner />正在读取记忆…</p>}
      {next !== null && <button className="button" disabled={loading || busy} onClick={() => void load(next)}>加载更多记忆</button>}
    </div>
    {audit && <Modal title="事实变更审计" onClose={() => setAudit(null)}><div className="modal-body">{audit.page.items.map((item, index) => <article key={index}><strong>{auditAction(item.action)} · {String(item.actor)}</strong><p>{String(item.reason)}</p><p className="memory-value">原值：{auditValue(item.before)}<br />变更后：{auditValue(item.after)}</p><small>{typeof item.created_at === 'string' ? dateLabel(item.created_at) : '时间未记录'}</small><details><summary>查看完整审计资料</summary><pre>{JSON.stringify({ before: item.before, after: item.after }, null, 2)}</pre></details></article>)}{!audit.page.items.length && <p>没有可查询的变更记录；旧记录不补造审计历史。</p>}{audit.page.next_offset !== null && <button className="button" disabled={busy} onClick={() => void showAudit(audit.factId, audit.page.next_offset!)}>加载更多变更</button>}</div></Modal>}
    {action && <Modal title={action.kind === 'forget' ? '遗忘这条历史记忆' : action.kind === 'correct' ? '修正这条事实' : action.kind === 'isolate' ? '隔离异常事实' : '撤回这条事实'} onClose={() => { if (!busy) setAction(null); }}><div className="modal-body">
      <p className="memory-value">{action.kind === 'forget' ? action.episode.summary : action.fact.value}</p>
      <p>{action.kind === 'forget' ? '遗忘后，这条历史记忆立即停止召回；仅依赖它的事实也会失效。其他仍有来源支持的事实继续保留。' : action.kind === 'correct' ? '修正会新建用户陈述并保留原事实和审计，不代表原执行证明了新值。' : '撤回后，后续检索将不再采用这条事实及包含失效事实的历史摘要。'}</p>
      {action.kind !== 'forget' && <label className="field">处理原因<textarea aria-label="记忆处理原因" value={reason} onChange={event => setReason(event.target.value)} /></label>}
      {action.kind === 'correct' && <label className="field">修正值<textarea aria-label="事实修正值" value={replacement} onChange={event => setReplacement(event.target.value)} /></label>}
      <p className="small muted">已有对话和分析报告保留。</p>{error && <p role="alert">{error}</p>}
      <div className="decision-actions"><button className="button" disabled={busy} onClick={() => setAction(null)}>取消</button>
        <button className="button danger" disabled={busy} onClick={() => void confirm()}>{busy ? '正在处理…' : action.kind === 'forget' ? '确认遗忘' : action.kind === 'correct' ? '确认修正' : action.kind === 'isolate' ? '确认隔离' : '确认撤回'}</button></div>
    </div></Modal>}
  </section></div>;
}
