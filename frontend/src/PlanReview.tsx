import { asPlan } from './model';
import type { PendingDecision, PlanReviewDraft, TaskPlan } from './types';

// Decision payloads are extensible. Validate the parts this form renders and
// submit the existing typed UserDecision fields; never fabricate plan steps.
export function planChoices(pending: PendingDecision): { id: string; comparison: string; plan: TaskPlan }[] {
  if (!Array.isArray(pending.payload.candidate_plans)) return [];
  return pending.payload.candidate_plans.flatMap(item => {
    if (!item || typeof item !== 'object') return [];
    const raw = item as Record<string, unknown>;
    if (typeof raw.id !== 'string' || typeof raw.comparison !== 'string') return [];
    const base = asPlan(pending.payload.plan);
    const plan = base && asPlan({ ...base, draft: raw.draft });
    return plan ? [{ id: raw.id, comparison: raw.comparison, plan }] : [];
  });
}

export function initialPlanReview(pending: PendingDecision, saved?: PlanReviewDraft): PlanReviewDraft {
  const candidates = planChoices(pending);
  const source = saved?.decisionId === pending.id ? saved : undefined;
  const candidateId = candidates.some(item => item.id === source?.candidateId) ? source!.candidateId : '';
  const plan = candidates.find(item => item.id === candidateId)?.plan || asPlan(pending.payload.plan);
  const ids = new Set(plan?.draft.steps.map(step => step.id));
  const selection = pending.payload.review_selection as Partial<{ mode: string; step_ids: unknown }> | undefined;
  const mode = source?.mode ?? selection?.mode;
  const stepIds = source?.stepIds ?? selection?.step_ids;
  return { decisionId: pending.id, candidateId, mode: mode === 'selected' || mode === 'all' ? mode : 'final',
    stepIds: Array.isArray(stepIds) ? stepIds.filter((id): id is string => typeof id === 'string' && ids.has(id)) : [] };
}

export default function PlanReview({ pending, value, disabled, onChange }: {
  pending: PendingDecision; value: PlanReviewDraft; disabled: boolean; onChange: (value: PlanReviewDraft) => void;
}) {
  const candidates = planChoices(pending);
  const plan = candidates.find(item => item.id === value.candidateId)?.plan || asPlan(pending.payload.plan);
  if (!plan) return null;
  return <fieldset className="plan-review" disabled={disabled}>
    <legend>选择需要你审核的步骤结果</legend>
    {candidates.length > 0 && <label className="field">执行方案<select aria-label="执行方案" value={value.candidateId} onChange={event => {
      const selected = candidates.find(item => item.id === event.target.value);
      const target = selected?.plan || asPlan(pending.payload.plan);
      onChange({ ...value, candidateId: selected?.id || '', stepIds: value.stepIds.filter(id => target?.draft.steps.some(step => step.id === id)) });
    }}><option value="">当前展示方案</option>{candidates.map(item => <option key={item.id} value={item.id}>{item.id} · {item.plan.draft.goal}</option>)}</select></label>}
    {candidates.length > 0 && <div className="candidate-comparisons">{candidates.map(item => <p className="small" key={item.id}><strong>{item.id}</strong> · {item.comparison}</p>)}<p className="small muted">切换方案会移除已不存在的审核步骤，请核对下面的选择。</p></div>}
    <label className="field">人工审核方式<select aria-label="人工审核方式" value={value.mode} onChange={event => onChange({ ...value, mode: event.target.value as PlanReviewDraft['mode'] })}>
      <option value="final">只审核最终结果</option><option value="selected">审核我勾选的步骤</option><option value="all">逐步审核，并审核最终结果</option>
    </select></label>
    {value.mode === 'selected' && <div className="review-step-list">{plan.draft.steps.map((step, index) => <label key={step.id}><input type="checkbox" checked={value.stepIds.includes(step.id)} onChange={event => onChange({ ...value, stepIds: event.target.checked ? [...value.stepIds, step.id] : value.stepIds.filter(id => id !== step.id) })} /><span>{index + 1}. {step.goal}<small>{step.method}</small></span></label>)}</div>}
    {plan.draft.steps.map(step => step.tool_calls && <details key={step.id}>
      <summary>{step.goal} · {step.tool_calls.max_calls_per_step_attempt == null
        ? '调用留痕，按 Tool 规则与执行资源限制运行'
        : `每次尝试最多调用 ${step.tool_calls.max_calls_per_step_attempt} 次 Tool`}</summary>
      {step.tool_calls.calls.map(rule => <div key={rule.tool}><strong>{rule.tool} · {rule.max_calls == null
        ? '调用留痕，无单独次数上限' : `最多 ${rule.max_calls} 次`}</strong>
        <pre>{JSON.stringify({ arguments: rule.arguments, resource_bindings: rule.resource_bindings }, null, 2)}</pre></div>)}
    </details>)}
    <p className="small muted">{value.mode === 'selected' ? '勾选的步骤完成后暂停，展示结果与文件，确认后继续。其余步骤按方案自动检查；最终报告整理后直接完成。' : value.mode === 'all' ? '每个步骤完成后暂停，确认后继续；最终报告还会单独确认。' : '各步骤按方案自动检查，最终报告完成后暂停，由你确认。'}</p>
    <p className="small muted">自动审查发现问题时先尝试修正；无法继续时仍会暂停。调整已批准的方法或参数需要重新确认方案。</p>
    {plan.draft.steps.some(step => step.automatic_review === false) && <p className="notice amber">以下步骤在方案中关闭了模型自动审查：{plan.draft.steps.filter(step => step.automatic_review === false).map(step => step.goal).join('、')}。它们仍检查执行状态与必要产物；如需自动审查，请提出修改。</p>}
  </fieldset>;
}
