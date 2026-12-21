import { useState } from 'react';
import type { PendingDecision, TaskPlan } from './types';
import { errorMessage } from './api';
import './RecoveryCard.css';
import { useReviewDraft } from './review-drafts';
import RevisionEditor from './RevisionEditor';

type Props = {
  pending: PendingDecision;
  busy: boolean;
  plan?: TaskPlan | null;
  onDecision: (action: string, comment: string, extra: Record<string, unknown>) => Promise<void>;
};

export function codeDifference(before: string, after: string): string {
  const a = before.split('\n'), b = after.split('\n');
  let start = 0, endA = a.length, endB = b.length;
  while (start < endA && start < endB && a[start] === b[start]) start++;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) { endA--; endB--; }
  if (start === endA && start === endB) return '代码未变化';
  return [`@@ 从第 ${start + 1} 行开始 @@`, ...a.slice(start, endA).map(line => `- ${line}`),
    ...b.slice(start, endB).map(line => `+ ${line}`)].join('\n');
}

export function RecoveryCard({ pending, busy, plan, onDecision }: Props) {
  const review = pending.execution_recovery;
  const approvedPlan = plan || review?.approved_plan;
  const initial = review?.draft || review?.original_code;
  const [draft, setDraft] = useReviewDraft(pending.id + ':code', initial?.text || '');
  const [comment, setComment] = useReviewDraft(pending.id + ':revision-comment', '');
  const [error, setError] = useState('');
  const dirty = (initial?.text || '') !== draft;
  const checked = !dirty && !!review?.review_digest;
  const regenerate = review?.status === 'ready' && pending.options.includes('continue')
    && review.failure_codes?.some(code => ['pre_submission_revalidated', 'stopped_unknown_correctable'].includes(code));
  const language = initial?.language || 'python';
  const submit = async (action: string, extra: Record<string, unknown> = {}, note = '') => {
    setError('');
    try { await onDecision(action, note, extra); } catch (e) { setError(errorMessage(e)); }
  };
  const correction = { kind: 'execute', language, text: draft };
  const diagnosis = pending.payload.code_diagnosis as { phase?: string; proposal?: { diagnosis?: string; corrected_code?: string } } | undefined;
  return <section className="decision-card recovery-card" aria-label="执行失败恢复">
    <header><span className="badge amber">执行已暂停</span><h3>诊断与修正稿</h3></header>
    <p>诊断、核验与执行批准分别进行。编辑或核验修正稿不会提交计算。</p>
    {review && <div className="notice" aria-label="恢复继续入口">
      {review.status === 'plan_revision_required' && pending.options.includes('revise') && approvedPlan
        ? <p>需要核对具体方案变更；请使用下方修订编辑器，不能仅重新批准原计划。</p>
        : regenerate
          ? <><p>技术前置条件已重新核验。可交回 Main 自主修正代码，随后仍按原代码审批与执行准入规则处理。</p>
            <button className="button primary" disabled={busy || dirty || !checked}
              onClick={() => void submit('continue')}>交回 Main 重新生成代码</button></>
        : review.status === 'ready' && pending.options.includes('repair_code')
          ? <><p>修正稿已核验，提交后仍会经过代码与执行端授权检查。</p>
            <button className="button primary" disabled={busy || !checked}
              onClick={() => void submit('repair_code', { code_correction: correction, review_digest: review.review_digest },
                '提交已核验修正稿，重新经过代码和执行授权检查')}>继续执行已核验修正稿</button></>
          : <><p>{review.blockers?.length ? `暂不能继续：${review.blockers.join('；')}` : '先核验修正稿，系统会显示可用的继续或批准入口。'}</p>
            {pending.options.includes('check_repair') && <button className="button" disabled={busy || !draft.trim()}
              onClick={() => void submit('check_repair', { code_correction: correction })}>检查修正稿能否继续</button>}</>}
      {dirty && <p>修正稿已编辑，需要重新核验；先前的核验不能用于执行。</p>}
      {dirty && (review.status === 'ready' || review.status === 'plan_revision_required') && pending.options.includes('check_repair') &&
        <button className="button" disabled={busy || !draft.trim()}
          onClick={() => void submit('check_repair', { code_correction: correction })}>重新核验修改后的修正稿</button>}
    </div>}
    {!review ? <p className="notice amber">这是此前保存的恢复记录，请先核对当前 SQL 回执与批准状态。</p> : <>
      <p className="small muted">原执行：{review.execution_id} · {review.submission_state === 'not_submitted' ? '尚未提交业务计算' : review.submission_state === 'submitted' ? '已提交过业务计算' : '提交状态待核对'}</p>
      <details open><summary>原始错误</summary><pre className="code-block">{review.original_error}</pre></details>
      {diagnosis?.proposal && <details><summary>代码诊断与模型建议（不自动执行）</summary>
        <p>{diagnosis.proposal.diagnosis}</p>
        {diagnosis.proposal.corrected_code && <><pre className="code-block">{diagnosis.proposal.corrected_code}</pre>
          <button className="button" disabled={busy || dirty} onClick={() => setDraft(diagnosis.proposal!.corrected_code!)}>载入模型建议到修正稿</button></>}
      </details>}
      <div className="notice amber" role="status" aria-live="polite">
        <p>{dirty && review.review_digest ? '修正稿已编辑，先前核验已失效，请重新核验。' : review.message}</p>
        {!!review.blockers?.length && <ul>{review.blockers.map((message, i) => <li key={i}>{message}</li>)}</ul>}
        {review.submission_state === 'submitted' && <p>停止核实：{review.stopped ? '已确认' : '未确认'}；重试风险范围：{review.risk_known ? '已核实' : '未核实'}。人工确认不能覆盖这些条件。</p>}
      </div>
      <div className="recovery-code-columns">
        <details><summary>原执行代码（只读）</summary><pre className="code-block">{review.original_code.text}</pre></details>
        <label className="field">修正稿<textarea aria-label="修正稿代码" spellCheck={false} value={draft}
          disabled={busy} onChange={e => { setDraft(e.target.value); setError(''); }} /></label>
      </div>
      <details><summary>查看代码差异</summary><pre className="code-block">{codeDifference(review.original_code.text, draft)}</pre></details>
      {dirty && <p className="small muted">有未保存的修改。先保存或核验修正稿，再核对条件或重新诊断。</p>}
    </>}
    {error && <p role="alert" className="notice danger">{error}</p>}
    <div className="decision-actions">
      {pending.options.includes('review_recovery') && <button className="button" disabled={busy || dirty}
        onClick={() => void submit('review_recovery')}>核对恢复条件</button>}
      {pending.options.includes('diagnose_code') && <button className="button" disabled={busy || dirty}
        onClick={() => void submit('diagnose_code')}>重新诊断代码</button>}
      {pending.options.includes('diagnose_retrieval') && <button className="button" disabled={busy || dirty}
        onClick={() => void submit('diagnose_retrieval')}>检索解决资料</button>}
      {review && pending.options.includes('save_repair') && <button className="button" disabled={busy || !draft.trim()}
        onClick={() => void submit('save_repair', { code_correction: correction })}>保存修正稿（不执行）</button>}
      {review && pending.options.includes('check_repair') && <button className="button" disabled={busy || !draft.trim()}
        onClick={() => void submit('check_repair', { code_correction: correction })}>核验修正稿（不执行）</button>}
      {review && pending.options.includes('repair_code') && <button className="button primary"
        disabled={busy || !checked || review.status !== 'ready'} onClick={() => void submit('repair_code',
          { code_correction: correction, review_digest: review.review_digest }, '提交已核验修正稿，重新经过代码和执行授权检查')}>
        提交修正稿</button>}
      {pending.options.includes('stop') && <button className="button" disabled={busy}
        onClick={() => void submit('stop', {}, '停止当前恢复，不修改原执行回执')}>停止本次任务</button>}
    </div>
    {review && pending.options.includes('revise') && <section aria-label="恢复计划修订">
      <p>该修正需要重新批准计划。旧回执与重试核验义务仍然保留。</p>
      {approvedPlan && <RevisionEditor id={pending.id + ':recovery'} plan={approvedPlan} stepId={pending.step_id} busy={busy || !checked}
        submit={extra => onDecision('revise', comment, { ...extra, review_digest: review.review_digest })} />}
      <label className="field">计划修订说明<textarea value={comment} disabled={busy}
        onChange={e => setComment(e.target.value)} placeholder="需要更改方法、参数或步骤时，请描述修改内容" /></label>
      <button className="button" disabled={busy || !checked || !comment.trim()}
        onClick={() => void submit('revise', { review_digest: review.review_digest }, comment)}>提交计划修订说明</button>
    </section>}
  </section>;
}
