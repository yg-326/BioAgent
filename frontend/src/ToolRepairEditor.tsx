import { useState } from 'react';
import type { PendingDecision, UserDecision } from './types';
import { errorMessage } from './api';
import { useReviewDraft } from './review-drafts';

type Plan = NonNullable<UserDecision['tool_repair_plan']>;
export default function ToolRepairEditor({ pending, busy, onDecision }: {
  pending: PendingDecision; busy: boolean;
  onDecision: (action: string, comment: string, extra: Record<string, unknown>) => Promise<void>;
}) {
  const original = pending.payload.tool_repair_plan as Plan | undefined;
  const [draft, setDraft] = useReviewDraft<Plan | undefined>(pending.id + ':tool-repair', original);
  const [error, setError] = useState('');
  if (!original || !draft) return <p className="notice amber">原修复方案尚未加载，请刷新后编辑。</p>;
  const submit = async () => {
    setError('');
    if (!draft.diagnosis.trim()) { setError('请填写修复说明。'); return; }
    if (draft.action === 'continue_from_result' && !draft.code?.trim()) { setError('从原结果继续需要填写续接代码。'); return; }
    try { await onDecision('check_tool_repair', '', { tool_repair_plan: draft }); }
    catch (e) { setError(errorMessage(e)); }
  };
  return <details><summary>编辑工具输出修复稿</summary><fieldset disabled={busy}>
    <p>核验只准备新的修复方案，原工具结果和 Schema 保留；执行另行批准。</p>
    <label className="field">修复动作<select aria-label="修复动作" value={draft.action} onChange={e => setDraft({ ...draft, action: e.target.value as Plan['action'] })}>
      <option value="continue_from_result">从已保存结果继续</option><option value="reexecute">提出重新执行</option><option value="request_input">需要补充信息</option><option value="unrepairable">无法修复</option></select></label>
    <label className="field">修复说明<textarea aria-label="修复说明" value={draft.diagnosis} onChange={e => setDraft({ ...draft, diagnosis: e.target.value })} /></label>
    <label className="field">修复代码<textarea aria-label="工具修复代码" rows={10} spellCheck={false} value={draft.code || ''} onChange={e => setDraft({ ...draft, code: e.target.value })} /></label>
    <details><summary>查看原方案与修正稿</summary><pre className="code-block">{JSON.stringify({ original, proposed: draft }, null, 2)}</pre></details>
    {error && <p role="alert" className="inline-error">{error}</p>}
    <button className="button" onClick={() => void submit()}>核验工具修复稿（不执行）</button>
  </fieldset></details>;
}
