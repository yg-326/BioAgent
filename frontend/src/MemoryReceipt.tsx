import { useState } from 'react';
import { api, errorMessage } from './api';
import type { MemoryRunReceipt } from './types';
import './memory-receipt.css';

export default function MemoryReceipt({ receipt, taskId, runId, onRefresh }: {
  receipt?: MemoryRunReceipt | null; taskId: string; runId: string; onRefresh: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const read = receipt?.read, write = receipt?.write;
  if (!receipt) return null;
  const labels = { skipped: '本次未保存记忆', pending_index: '记忆已保存，等待建立索引',
    ready: '记忆已保存，索引已就绪', failed: '记忆已落库，索引重试暂未成功', unknown: '记忆保存结果待核实', forgotten: '这条记忆已遗忘，后续检索不再使用' };
  const retry = async () => {
    if (busy) return;
    setBusy(true); setError('');
    try { await api.retryMemory(taskId, runId); onRefresh(); }
    catch (failure) { setError(errorMessage(failure)); }
    finally { setBusy(false); }
  };
  const scope = (kind?: string) => kind === 'user' ? '当前账号' : kind === 'project' ? '当前项目' : '当前任务';
  return <section className="memory-receipt" aria-label="本次记忆回执">
    <h3>本次记忆</h3><a className="small" href="/settings/memory">查看与管理我的记忆</a>
    {read?.status === 'skipped' && <p className="small muted">历史记忆读取已关闭；本次不注入长期记忆。保存开关独立生效。</p>}
    {read?.status === 'error' && <div className="notice amber" role="alert"><p>{read.error_message || '历史记忆检索失败，未取得的事实不会作为已知资料。'}</p>
      <p>错误类别：{read.error_code || '未知'} · 已尝试 {read.attempts ?? 0} 次（最多 3 次）</p>
      <p>{read.disposition === 'paused' ? '必需记忆尚未满足，相关步骤已暂停；请使用当前恢复操作重新检索或终止。' : '本次按当前输入降级继续；检索失败与无匹配结果已分别记录。'}</p></div>}
    {read?.required && read.disposition === 'paused' && read.status !== 'error' && <p className="notice amber" role="status">{read.outcome === 'disabled' ? '读取已关闭，无法取得必需记忆。' : '检索已结束，但尚未取得满足已确认条件的必需记忆。'}相关步骤已暂停。</p>}
    {read && !['skipped', 'error'].includes(read.status || 'skipped') && <p className="small muted">{read.status === 'no_matches' ? read.required ? '未命中满足要求的记忆。' : '未命中相关记忆，本次按现有输入继续。' :
      read.status === 'pending_index' ? `还有 ${read.pending_indexes || 0} 条历史记忆待索引，本次召回可能不完整。` :
      `本次使用 ${(read.facts || []).length} 条事实和 ${(read.episodes || []).length} 条历史任务参考。`}</p>}
    {!!read?.diagnostics?.length && <details><summary>查看检索诊断记录</summary>{read.diagnostics.map((item, index) => <p className="small" key={index}>第 {String(item.attempt)} 次 · {String(item.error_code)} · 诊断 {String(item.id)}</p>)}</details>}
    {write && write.status !== 'skipped' && <div className={`notice ${write.status === 'ready' ? 'green' : 'amber'}`}>
      <span role="status" aria-atomic="true">{write.status === 'failed' && !write.stored ? '记忆保存未完成' : labels[write.status || 'skipped']}</span>
      {write.scope && <span className="small">适用范围：{scope(write.scope.kind)}</span>}
      {!!write.attempts && !['ready', 'forgotten'].includes(write.status || '') && <span className="small">已尝试 {write.attempts} 次，分析结果已保留。</span>}
      {write.error_code && <span className="small">索引／保存错误：{write.error_code}</span>}
      {write.index_status && <span className="small">索引状态：{write.index_status}</span>}
      {write.validation_status && write.validation_status !== 'verified' && <span className="small">包含尚未验证的诊断记录；自由摘要和未证实结论不会作为可信历史事实使用。</span>}
      {write.retryable && (write.error_code || write.status === 'failed') && <button className="button" disabled={busy} onClick={() => void retry()}>{busy ? '正在提交重试…' : '重试记忆索引'}</button>}
    </div>}
    {write?.working_state === 'failed' && <p className="small" role="alert">任务工作状态保存失败，请保留本次运行记录。</p>}
    {error && <p className="small" role="alert">{error}</p>}
    {!!((read?.facts || []).length || (read?.episodes || []).length) && <details><summary>查看本次记忆来源</summary>
      {(read?.facts || []).map(fact => <article key={fact.id} className="memory-fact"><strong>{fact.entity} · {fact.relation}</strong><p>{fact.value}</p>
        <small>来源：{fact.source === 'user' ? '用户输入' : '实际执行结果'} · 范围：{scope(fact.scope.kind)}</small>
        {(fact.evidence || []).map((evidence, index) => <blockquote key={index}>{evidence.excerpt}</blockquote>)}</article>)}
      {(read?.episodes || []).map(episode => <article key={episode.id} className="memory-fact"><strong>历史任务参考 · {scope(episode.scope.kind)}</strong><p>{episode.summary}</p><small>历史结论需结合当前任务重新核实。</small></article>)}
    </details>}
  </section>;
}
