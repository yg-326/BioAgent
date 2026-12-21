import { useState } from 'react';
import type { PlanDraft, PlanStep, TaskPlan } from './types';
import { errorMessage } from './api';
import { useReviewDraft } from './review-drafts';

type Props = { id: string; plan: TaskPlan; stepId?: string | null; busy: boolean;
  submit: (extra: Record<string, unknown>) => Promise<void> };
function object(text: string): Record<string, unknown> {
  const value: unknown = JSON.parse(text);
  if (!value || Array.isArray(value) || typeof value !== 'object') throw new Error('参数必须是 JSON 对象。');
  return value as Record<string, unknown>;
}
function ParameterFields({ step, text, onChange, disabled }: { step: PlanStep; text: string; onChange: (text: string) => void; disabled: boolean }) {
  let values: Record<string, unknown>;
  try { values = object(text); } catch { return <label className="field">参数 JSON<textarea value={text} disabled={disabled} onChange={e => onChange(e.target.value)} /></label>; }
  const schema = step.parameter_schema as { properties?: Record<string, { type?: string | string[]; enum?: unknown[]; minimum?: number; maximum?: number }>; required?: string[] } | undefined;
  const names = [...new Set([...Object.keys(values), ...Object.keys(schema?.properties || {})])];
  const update = (key: string, value: unknown) => onChange(JSON.stringify({ ...values, [key]: value }, null, 2));
  return <>{names.map(name => {
    const rule = schema?.properties?.[name]; const value = values[name];
    const type = typeof rule?.type === 'string' ? rule.type : typeof value;
    return <label className="field" key={name}>{name}{schema?.required?.includes(name) ? '（必填）' : ''}
      {rule?.enum ? <select disabled={disabled} value={JSON.stringify(value) ?? ''} onChange={e => update(name, JSON.parse(e.target.value))}>
        <option value="" disabled>请选择</option>{rule.enum.map((item, i) => <option key={i} value={JSON.stringify(item)}>{JSON.stringify(item)}</option>)}</select>
      : type === 'boolean' ? <select disabled={disabled} value={value === undefined ? '' : String(value)} onChange={e => update(name, e.target.value === 'true')}><option value="" disabled>请选择</option><option value="true">是</option><option value="false">否</option></select>
      : type === 'number' || type === 'integer' ? <input disabled={disabled} type="number" step={type === 'integer' ? 1 : 'any'} min={rule?.minimum} max={rule?.maximum} value={typeof value === 'number' ? value : ''} onChange={e => update(name, e.target.value === '' ? null : Number(e.target.value))} />
      : type === 'string' ? <input disabled={disabled} value={typeof value === 'string' ? value : ''} onChange={e => update(name, e.target.value)} />
      : <span className="small muted">复合值或空值请在下方参数 JSON 中编辑。</span>}</label>;
  })}<label className="field">参数 JSON（支持复合值）<textarea aria-label={`${step.id} 参数 JSON`} value={text} disabled={disabled} onChange={e => onChange(e.target.value)} rows={4} spellCheck={false} /></label></>;
}

export default function RevisionEditor({ id, plan, stepId, busy, submit }: Props) {
  const [storedDraft, setDraft] = useReviewDraft<PlanDraft>(id + ':plan', plan.draft);
  // Earlier recovery cards cached an empty placeholder under this same decision ID.
  const draft = !storedDraft.goal.trim() && !storedDraft.steps.length && plan.draft.steps.length ? plan.draft : storedDraft;
  const [parameters, setParameters] = useReviewDraft<Record<string, string>>(id + ':parameters', Object.fromEntries(plan.draft.steps.map(s => [s.id, JSON.stringify(s.parameters || {}, null, 2)])));
  const [selectors, setSelectors] = useReviewDraft<Record<string, string>>(id + ':selectors', Object.fromEntries(plan.draft.steps.map(s => [s.id, JSON.stringify(s.upstream_outputs || {}, null, 2)])));
  const [error, setError] = useState('');
  const [fullJson, setFullJson] = useReviewDraft(id + ':full-json', JSON.stringify(plan.draft, null, 2));
  const patch = (index: number, change: Partial<PlanStep>) => {
    const oldId = draft.steps[index].id;
    if (change.id && change.id !== oldId && selectors[oldId]) setSelectors(old => ({ ...old, [change.id!]: old[oldId] }));
    if (change.id && change.id !== oldId && parameters[oldId]) setParameters(old => ({ ...old, [change.id!]: old[oldId] }));
    setDraft(old => ({ ...old, steps: old.steps.map((s, i) => i === index ? { ...s, ...change } : s) }));
  };
  const send = async (onlyParameters = false) => {
    setError('');
    try {
      const steps = draft.steps.map(s => {
        const selected = object(selectors[s.id] || JSON.stringify(s.upstream_outputs || {}));
        if (Object.values(selected).some(values => !Array.isArray(values) || values.some(v => typeof v !== 'string'))) throw new Error('产物引用必须是上游步骤 ID 到名称数组的对象。');
        return { ...s, parameters: object(parameters[s.id] || JSON.stringify(s.parameters || {})), upstream_outputs: selected as Record<string, string[]> };
      });
      if (!draft.goal.trim() || !steps.length || steps.some(s => !s.id.trim() || !s.goal.trim() || !s.method.trim())) throw new Error('请填写方案目标和每个步骤的标识、目标及方法。');
      if (new Set(steps.map(s => s.id)).size !== steps.length) throw new Error('步骤标识不能重复。');
      if (onlyParameters) {
        const step = steps.find(s => s.id === stepId); if (!step) throw new Error('当前步骤已变化，请提交完整方案修订。');
        await submit({ parameters: step.parameters });
      } else await submit({ replacement_plan: { ...draft, steps } });
    } catch (e) { setError(errorMessage(e)); }
  };
  return <details><summary>编辑方案与参数修正稿</summary><fieldset disabled={busy}>
    <p className="small muted">提交后由后端校验，并重新展示待批准方案。当前已批准的方案不会在编辑时改变。</p>
    <details><summary>完整方案 JSON（资源、环境与其他字段）</summary>
      <p className="small muted">完整修订稿仍须通过后端校验和原有授权流程。编辑 JSON 后可直接提交校验。</p>
      <textarea aria-label="完整方案 JSON" rows={16} value={fullJson} onChange={e => setFullJson(e.target.value)} />
      <button className="button" onClick={() => { setError(''); try { setFullJson(JSON.stringify({ ...draft, steps: draft.steps.map(s => ({ ...s,
        parameters: object(parameters[s.id] || JSON.stringify(s.parameters || {})), upstream_outputs: object(selectors[s.id] || JSON.stringify(s.upstream_outputs || {})) })) }, null, 2)); } catch (e) { setError(errorMessage(e)); } }}>从表单更新 JSON</button>
      <button className="button primary" onClick={() => { void (async () => { setError(''); try {
        const value = object(fullJson); if (typeof value.goal !== 'string' || !value.goal.trim() || !Array.isArray(value.steps) || !value.steps.length) throw new Error('请提供完整方案目标和步骤。');
        await submit({ replacement_plan: value });
      } catch (e) { setError(errorMessage(e)); } })(); }}>提交完整 JSON 校验</button>
    </details>
    <label className="field">方案目标<input value={draft.goal} onChange={e => setDraft({ ...draft, goal: e.target.value })} /></label>
    {draft.steps.map((step, index) => <section key={index} aria-label={`修订步骤 ${index + 1}`}>
      <h4>步骤 {index + 1}</h4>
      <label className="field">步骤标识<input value={step.id} onChange={e => patch(index, { id: e.target.value })} /></label>
      <label className="field">步骤目标<input value={step.goal} onChange={e => patch(index, { goal: e.target.value })} /></label>
      <label className="field">方法<textarea aria-label="方法" value={step.method} onChange={e => patch(index, { method: e.target.value })} /></label>
      <label className="field">资源标识（逗号分隔）<input aria-label={`${step.id} 资源标识`} value={(step.resource_ids || []).join(', ')} onChange={e => patch(index, { resource_ids: e.target.value.split(',').map(v => v.trim()).filter(Boolean) })} /></label>
      <label className="field">输入（逗号分隔）<input value={(step.inputs || []).join(', ')} onChange={e => patch(index, { inputs: e.target.value.split(',').map(v => v.trim()).filter(Boolean) })} /></label>
      <label className="field">依赖步骤（逗号分隔）<input value={(step.depends_on || []).join(', ')} onChange={e => patch(index, { depends_on: e.target.value.split(',').map(v => v.trim()).filter(Boolean) })} /></label>
      <ParameterFields step={step} text={parameters[step.id] || JSON.stringify(step.parameters || {}, null, 2)} disabled={busy} onChange={text => setParameters(old => ({ ...old, [step.id]: text }))} />
      <label className="field">上游产物引用 JSON<textarea aria-label={`${step.id} 上游产物引用`} rows={4} value={selectors[step.id] ?? JSON.stringify(step.upstream_outputs || {}, null, 2)} onChange={e => setSelectors(old => ({ ...old, [step.id]: e.target.value }))} /></label>
      {draft.steps.slice(0, index).filter(upstream => step.depends_on?.includes(upstream.id)).map(upstream => {
        let selected: Record<string, unknown>; try { selected = object(selectors[step.id] || JSON.stringify(step.upstream_outputs || {})); } catch { return null; }
        const names = selected[upstream.id]; if (!Array.isArray(names)) return null;
        return names.map((name, i) => <label className="field" key={`${upstream.id}:${i}`}>选择 {upstream.id} 的产物 {i + 1}<select aria-label={`${step.id} ${upstream.id} 产物 ${i + 1}`} value={String(name)} onChange={e => setSelectors(old => ({ ...old, [step.id]: JSON.stringify({ ...selected, [upstream.id]: names.map((n, j) => j === i ? e.target.value : n) }, null, 2) }))}>
          <option value={String(name)}>{String(name)}（当前值）</option>{(upstream.outputs || []).map((o, j) => <option key={j} value={o.filename || o.name}>{o.filename || o.name}</option>)}</select></label>);
      })}
      {(step.outputs || []).map((output, i) => <div key={i}><label className="field">交付物名称<input value={output.name} onChange={e => patch(index, { outputs: step.outputs!.map((o, j) => j === i ? { ...o, name: e.target.value } : o) })} /></label>
        <label className="field">交付文件 · {output.name}<input value={output.filename || ''} onChange={e => patch(index, { outputs: step.outputs!.map((o, j) => j === i ? { ...o, filename: e.target.value || null } : o) })} /></label>
        <label><input type="checkbox" checked={output.required !== false} onChange={e => patch(index, { outputs: step.outputs!.map((o, j) => j === i ? { ...o, required: e.target.checked } : o) })} />必须交付</label>
        <button className="button" onClick={() => patch(index, { outputs: step.outputs!.filter((_, j) => j !== i) })}>移除此交付物</button></div>)}
      <button className="button" onClick={() => patch(index, { outputs: [...(step.outputs || []), { name: `output_${(step.outputs || []).length + 1}`, required: true }] })}>新增交付物</button>
      <button className="button" onClick={() => setDraft(old => ({ ...old, steps: old.steps.filter((_, i) => i !== index) }))}>删除此步骤</button>
    </section>)}
    <div className="decision-actions"><button className="button" onClick={() => setDraft(old => ({ ...old, steps: [...old.steps, { id: `step_${old.steps.length + 1}`, goal: '', method: '', parameters: {} }] }))}>新增步骤</button>
      {stepId && <button className="button" onClick={() => void send(true)}>提交当前步骤参数修订</button>}
      <button className="button primary" onClick={() => void send()}>提交完整方案修订</button></div>
    <details><summary>查看方案修订前后内容</summary><pre className="code-block">{JSON.stringify({ original: plan.draft, proposed: draft, parameter_drafts: parameters, upstream_output_drafts: selectors }, null, 2)}</pre></details>
    {error && <p role="alert" className="inline-error">{error}</p>}
  </fieldset></details>;
}
