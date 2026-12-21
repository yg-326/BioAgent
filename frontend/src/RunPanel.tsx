import { lazy, Suspense, useState } from 'react';
import { RecoveryCard } from './RecoveryCard';
import RevisionEditor from './RevisionEditor';
import { ReviewDraftScope, useReviewDraft } from './review-drafts';
import ToolRepairEditor from './ToolRepairEditor';

function FailureDiagnosis({ value }: { value: unknown }) {
  if (!value || typeof value !== 'object') return null;
  const entry = value as { phase?: string; proposal?: { diagnosis?: string; corrected_code?: string; requires_plan_revision?: boolean } };
  if (entry.phase !== 'complete') return <p className="notice amber">未能完成自动诊断，原始错误已保留。</p>;
  return <section aria-label="执行错误诊断"><h4>执行错误诊断与修正建议</h4><p>{entry.proposal?.diagnosis}</p>
    {entry.proposal?.corrected_code && <details><summary>查看修正代码</summary><pre className="code-block">{entry.proposal.corrected_code}</pre></details>}
    <p className="small muted">{entry.proposal?.requires_plan_revision ? '该建议需要先修订并确认方案。' : '修正代码尚未执行；重试仍需通过授权和执行安全检查。'}</p></section>;
}
import { modelMessages } from './model-api';
const KnowledgeSummary = lazy(() => import('./RagPanel').then(module => ({ default: module.KnowledgeSummary })));
const RagDecisionCard = lazy(() => import('./RagPanel').then(module => ({ default: module.RagDecisionCard })));
const RevisionDocuments = lazy(() => import('./RagPanel').then(module => ({ default: module.SupplementDocuments })));
const EvidenceResult = lazy(() => import('./RagPanel').then(module => ({ default: module.EvidenceResult })));
import { ArrowRight, Check, ChevronDown, Circle, Clipboard, Download, Dna, FileText, LockKeyhole, Pause, Play, RefreshCw, Square, X } from 'lucide-react';
import { download, errorMessage, runPath } from './api';
import { Empty, IconButton, Markdown, Spinner } from './components';
import { asPlan, executionLabel, sizeLabel, statusLabel, statusTone, terminal, timeLabel } from './model';
import type { Artifact, PendingDecision, PlanReviewDraft, Resource, RunEvent, RunIndex, RunView, RunResult, TaskPlan, RagReviewDraft } from './types';
import PlanReview, { initialPlanReview, planChoices } from './PlanReview';
import MemoryReceipt from './MemoryReceipt';
import SoftwareImportDialog, { useDependencyImports } from './SoftwareImportDialog';
import ResultFiles from './ResultFiles';

export const nodeName = (node: string) => ({ context_prepare: '准备当前步骤上下文', context_query: '读取任务事实与操作资料', context_answer: '解释当前步骤问题', prepare: '准备资源', memory: '读取上下文', rag: '检索参考资料', rag_route: '确定检索需求', rag_prepare: '准备检索问题', rag_retrieve: '自动检索与筛选', capability_select: '筛选知识与所需工具', dependency_prepare: '准备分析依赖', plan: '制定分析方案', plan_gate: '方案确认', generate: '生成分析内容', execute: '执行分析步骤', execution_diagnose: '诊断执行错误并准备修正', step_check: '检查步骤结果', step_review: '自动审查步骤', step_commit: '保存已检查步骤', select_step: '选择下一步骤', finalize: '整理结果', persist: '保存结果', format_result: '整理报告', final_gate: '结果确认', await_decision: '等待用户确认' }[node] || node || '任务进度');
export function Status({ view, fallback }: { view?: RunView; fallback?: string }) {
  return <span className={`badge ${statusTone(view, fallback)}`}><span className="status-dot" />{statusLabel(view, fallback)}</span>;
}
export function PlanSteps({ plan }: { plan: TaskPlan }) {
  return <div className="plan-steps">{plan.draft.steps.map((step, index) => <div className="plan-step" key={step.id}><span className="step-number">{String(index + 1).padStart(2, '0')}</span>
    <div><strong>{step.goal}</strong><p>{step.method}</p>{!!step.memory_requirements?.length && <div className="notice amber">必需历史记忆：{step.memory_requirements.map(item => `${item.entity} · ${item.relation}${item.value ? ` = ${item.value}` : ''}`).join('；')}。缺失时暂停，重新检索满足后按本方案继续。</div>}{step.parameters && Object.keys(step.parameters).length > 0 && <details><summary>查看参数</summary><pre>{JSON.stringify(step.parameters, null, 2)}</pre></details>}</div></div>)}</div>;
}

function DecisionArtifacts({ taskId, runId, artifacts }: { taskId: string; runId: string; artifacts: Artifact[] }) {
  if (!artifacts.length) return null;
  return <div className="decision-artifacts" aria-label="本次待审核文件"><ResultFiles taskId={taskId} runId={runId} artifacts={artifacts} inlineFigures /></div>;
}

type CapabilityCandidate = { id: string; name: string; version?: string; owner_id?: string; source?: string; description?: string; environment_id?: string };
function capabilityLabel(item: CapabilityCandidate) {
  const cache = item.description?.match(/; environment ([0-9a-f]{64})$/)?.[1];
  const origin = item.source === 'managed-dependency' ? '受管软件' : item.owner_id === '@system' || item.source === 'system' ? '平台' : item.owner_id ? '个人' : '已登记';
  return [item.name, item.version || '未标版本', origin, item.environment_id,
    cache ? `缓存 ${cache.slice(0, 8)}` : `ID ${item.id.slice(0, 8)}`].filter(Boolean).join(' · ');
}

function DecisionCard({ pending, busy, onDecision, saved, onChange, taskId, runId, artifacts, approvedPlan, result }: {
  pending: PendingDecision; busy: boolean; onDecision: (action: string, comment: string, extra: Record<string, unknown>) => Promise<void>;
  saved?: PlanReviewDraft; onChange: (draft: PlanReviewDraft) => void; taskId: string; runId: string; artifacts: Artifact[];
  approvedPlan?: TaskPlan | null;
  result?: RunResult | null;
}) {
  const [editing, setEditing] = useState(false);
  const [revisionMode, setRevisionMode] = useReviewDraft(pending.id + ':revision-mode', 'inherited');
  const revisionExtra = revisionMode === 'global' ? {revision_mode:'global'} : {};
  const [comment, setComment] = useReviewDraft(pending.id + ':comment', '');
  const [advanced, setAdvanced] = useState(false);
  const [json, setJson] = useReviewDraft(pending.id + ':json', '{}');
  const [error, setError] = useState('');
  const [capabilityChoices, setCapabilityChoices] = useState<Record<string, string>>({});
  const [externalChoices, setExternalChoices] = useState<Record<string, 'task' | 'persistent' | 'reject'>>({});
  const [review, setReview] = useState(() => initialPlanReview(pending, saved));
  const changeReview = (value: PlanReviewDraft) => {
    if (value.candidateId !== review.candidateId) setExternalChoices({});
    setError(''); setReview(value); onChange(value);
  };
  const conflicts = (pending.payload.capability_conflicts || []) as { key: string; candidates: CapabilityCandidate[] }[];
  const versionChanges = (pending.payload.dependency_version_changes || []) as { package: string; suggested: string; resolved: string | null }[];
  const environmentBlocked = pending.payload.environment_resolution_blocked === true;
  const externalIssue = ({
    external_authorization_rejected: '外部资源授权已失效。可重新查看授权范围，或修订当前步骤。',
    external_mcp_unavailable: '暂时无法连接已授权的 MCP 服务。可重试连接，或修订当前步骤。',
    external_mcp_access_denied: 'MCP 服务返回了 HTTP 401/403。请核对该资源的服务权限或凭据；增加目标主机授权不能代替服务端授权。',
    external_mcp_schema_changed: 'MCP 服务公布的工具接口已变化。可重新检查工具目录，或修订当前步骤。',
    external_proposal_invalid: '当前步骤的外部资源提案无法应用。请修订方案。',
  } as Record<string, string>)[String(pending.payload.reason_code || '')];
  const plannerRecovery = pending.payload.recovery_origin === 'planner' || pending.payload.reason_code === 'planner_output_invalid';
  const failure = pending.payload.failure as { code?: string; message?: string; failure?: {kind?: string} } | undefined;
  const automaticRepair = pending.payload.automatic_repair as { reason?: string } | undefined;
  const failureCode = failure?.code || String(pending.payload.reason_code || '');
  const recoveryMessage = failureCode === 'plan_selection_conflict' || failureCode.includes('binding') || failureCode.includes('conflict')
    ? '方案引用与本次资源选择或绑定不一致，请核对资源标识、版本和绑定后提交修订。'
    : failureCode.startsWith('environment_') ? '环境或依赖条件未满足，请根据具体约束修订方案或恢复环境配置。'
    : failureCode === 'budget_exhausted' ? '运行预算不足，请通过现有预算入口处理；重新规划不会增加预算。'
    : failureCode === 'planner_output_invalid' ? '方案模型的返回格式未通过校验；原始响应已保存，本次输出尚未应用。'
    : '方案未通过校验，请查看具体原因并提交修订。';
  const plan = planChoices(pending).find(item => item.id === review.candidateId)?.plan || asPlan(pending.payload.plan)
    || approvedPlan || (plannerRecovery && pending.payload.draft ? asPlan({ revision: pending.plan_revision || 1, binding_revision: 0, approved: false,
      draft: pending.payload.draft }) : null) || (plannerRecovery ? asPlan({ revision: pending.plan_revision || 1, binding_revision: 0, approved: false, draft: { goal: '', steps: [] } }) : null);
  type ExternalOffer = { id: string; candidate_handle?: string; use: { candidate: { kind: 'mcp' | 'public_fetch'; name: string; url: string;
    channel: string; source_record: string; evidence_url: string }; purpose: string; operations: string[]; transmitted_fields: string[]; redirect_hosts?: string[] } };
  const externalOffers = (review.candidateId
    ? (pending.payload.external_resources_by_candidate as Record<string, ExternalOffer[]> | undefined)?.[review.candidateId]
    : pending.payload.external_resources as ExternalOffer[] | undefined) || [];
  const step = pending.payload.step as { goal?: string; method?: string } | undefined;
  const recoveryCode = pending.payload.recovery_code as { text?: unknown } | undefined;
  const code = pending.payload.code as { text?: string; language?: string } | string | undefined;
  const executionIds = new Set((result?.steps || []).filter(item => !pending.step_id || item.step_id === pending.step_id).flatMap(item => item.execution_ids || []));
  if (!executionIds.size && pending.execution_id) executionIds.add(pending.execution_id);
  const reviewedExecutions = (result?.executions || []).filter(record => executionIds.has(record.request.execution_id));
  const kindLabels: Record<string, string> = { plan: '分析方案', result: '结果审核', code: '执行内容确认', budget: '运行额度确认', recovery: '恢复确认', rag_query: '检索问题确认', rag_evidence: '检索证据确认' };
  const submit = async (action: string) => {
    setError('');
    if (action === 'other' && !comment.trim()) { setError('请填写希望调整的内容。'); return; }
    try {
      const extra = JSON.parse(json);
      if (!extra || Array.isArray(extra) || typeof extra !== 'object') throw new Error('高级确认参数需要是 JSON 对象。');
      const allowed = ['review_selection', 'replacement_plan', 'parameters', 'candidate_id', 'capability_choices', 'revision_mode', 'revision_step_ids'];
      if (Object.keys(extra).some(key => !allowed.includes(key))) throw new Error('高级参数中含有不支持的字段。');
      if (pending.kind === 'plan' && plan && ('review_selection' in extra || 'candidate_id' in extra)) throw new Error('审核步骤和执行方案请使用上方控件选择。');
      if (pending.kind === 'plan' && plan && action === 'accept' && review.mode === 'selected' && !review.stepIds.length) throw new Error('请至少勾选一个审核步骤，或改为只审核最终结果。');
      if (action === 'accept' && externalOffers.some(offer => !externalChoices[offer.id])) throw new Error('请为每项外部资源选择授权范围或拒绝。');
      await onDecision(action, comment, { ...(['revise','other'].includes(action) ? revisionExtra : {}), ...extra, ...(conflicts.length ? { capability_choices: capabilityChoices } : {}),
        ...(action === 'accept' && externalOffers.length ? { external_choices: externalOffers.map(offer => ({ candidate_id: offer.id, choice: externalChoices[offer.id] })) } : {}),
        ...(pending.kind === 'plan' && plan && action === 'accept' ? { review_selection: { mode: review.mode, step_ids: review.mode === 'selected' ? review.stepIds : [] },
          ...(review.candidateId ? { candidate_id: review.candidateId } : {}) } : {}) });
    } catch (error) { setError(errorMessage(error)); }
  };
  if (pending.execution_recovery || pending.options.includes('review_recovery')) {
    return <RecoveryCard pending={pending} busy={busy} plan={approvedPlan} onDecision={onDecision} />;
  }
  return <section className="decision-card" aria-label={kindLabels[pending.kind] || '待确认内容'}>
    <header><span className="badge amber">需要确认</span><h3>{environmentBlocked ? '环境需要修订' : kindLabels[pending.kind] || '待确认内容'}</h3></header>
    {environmentBlocked && <div className="notice amber" role="status">
      <p>环境要求与当前可用配置不兼容，请修订方案。方案和已有结果已保留；配置已调整时可以重新检查环境，此操作不会批准或执行代码。</p>
      {typeof pending.payload.diagnostic === 'string' && <pre className="code-block">{pending.payload.diagnostic}</pre>}
    </div>}
    {versionChanges.length > 0 && <div className="notice" aria-label="依赖版本调整">
      <strong>依赖版本调整</strong>
      <ul>{versionChanges.map(change => <li key={change.package}>{change.package} · {change.suggested} → {change.resolved ?? '安装前由当前环境解析'}</li>)}</ul>
    </div>}
    {externalOffers.length > 0 && <section className="detail-section" aria-label="外部访问授权"><h3>外部访问授权</h3>
      {externalOffers.map(({ id, candidate_handle, use }) => <fieldset key={id} disabled={busy}><legend>{use.candidate.name}</legend>
        <dl className="metadata"><div><dt>类型</dt><dd>{use.candidate.kind === 'mcp' ? 'MCP · Streamable HTTP' : '公开下载 · HTTPS'}</dd></div>
          <div><dt>目标地址</dt><dd className="mono">{use.candidate.url}</dd></div>
          {!!use.redirect_hosts?.length && <div><dt>额外允许的 HTTPS 目标主机</dt><dd className="mono">{use.redirect_hosts.join('、')}<br />仅开放所列主机的 443 端口，不包含子域名或 API 数据外发权限。</dd></div>}
          <div><dt>来源</dt><dd>{use.candidate.channel} · {use.candidate.source_record}<br />{use.candidate.evidence_url}</dd></div>
          <div><dt>用途</dt><dd>{use.purpose}</dd></div><div><dt>操作</dt><dd>{use.operations.join('、')}</dd></div>
          <div><dt>传输字段</dt><dd>{use.transmitted_fields.join('、') || '无任务字段'}</dd></div></dl>
        {use.candidate.kind === 'mcp' && use.transmitted_fields.length > 0 && <details><summary>查看本计划的调用参数</summary>
          {(plan?.draft.steps || []).filter(step => step.external_use?.remote_tool_name &&
            (!candidate_handle || step.external_use.candidate_id === candidate_handle) &&
            use.operations.includes(`tool:${step.external_use.remote_tool_name}`)).map(step => <div key={step.id}>
            <p className="small muted">{step.goal}</p><pre className="code-block">{JSON.stringify(step.parameters, null, 2)}</pre>
          </div>)}</details>}
        {use.candidate.kind === 'public_fetch' && <p className="small muted">代理限制目标主机和端口。计划中的 HTTPS 路径、方法和正文在隧道内传输。</p>}
        <label className="field">授权范围<select value={externalChoices[id] || ''} onChange={event => {
          const choice = event.target.value as 'task' | 'persistent' | 'reject';
          setExternalChoices(previous => ({ ...previous, [id]: choice }));
        }}><option value="">选择范围</option><option value="task">仅本任务</option>
          <option value="persistent">允许相同范围跨任务复用</option><option value="reject">拒绝，寻找替代</option></select></label>
      </fieldset>)}
      {pending.options.includes('accept') && <button className="button primary" disabled={busy}
        onClick={() => void submit('accept')}>{busy ? <Spinner /> : <Play size={16} />}确认目标授权并继续</button>}
    </section>}
    {pending.kind === 'plan' && plan && !externalOffers.length && pending.options.includes('accept') && <div className="notice" aria-label="方案继续入口">
      <p>{environmentBlocked ? '请先调整下方方案的环境要求；重复检查相同方案和配置不会解决不兼容。' : `当前方案共 ${plan.draft.steps.length} 个步骤，正在等待你的批准。可以查看下方方案，或编辑后重新提交审核。`}</p>
      <button className="button primary" disabled={busy} onClick={() => void submit('accept')}>
        <Play size={16} />{environmentBlocked ? '重新检查环境' : '确认方案并继续'}</button>
    </div>}
    {plan ? <><p className="decision-goal">{plan.draft.goal}</p><PlanSteps plan={plan} />{plan.draft.limitations?.map((text, index) => <p key={index} className="muted small">{text}</p>)}</>
      : pending.kind === 'code' ? <section aria-label="待执行代码"><p className="small muted">{typeof code === 'object' ? code?.language?.toUpperCase() : ''} · 确认后执行</p><pre className="code-block">{typeof code === 'string' ? code : code?.text || '本次未提供可展示的代码。'}</pre></section>
        : typeof pending.payload.candidate === 'string' ? <Markdown text={pending.payload.candidate} /> : <p>请检查本次返回的内容，再选择是否继续。</p>}
    {pending.kind === 'plan' && plan && <PlanReview pending={pending} value={review} disabled={busy} onChange={changeReview} />}
    {externalIssue && <div className="notice amber" role="status"><p>{externalIssue}</p>
      {typeof pending.payload.original_error === 'string' && <details><summary>查看原始错误</summary><pre className="code-block">{pending.payload.original_error}</pre></details>}
    </div>}
    {pending.payload.reason_code === 'external_destination_required' && <div className="notice amber" role="status">
      <p>受控代理记录了本步骤对未获授权目标的连接请求。系统仅准备了当前步骤的目标范围变更，已完成步骤保持不变。</p>
      <p>请在下方选择是否授权新增目标。代理只能证明 HTTPS 目标主机，不能证明完整重定向地址或目标网站的 HTTP 状态。拒绝不会自动重试，也不会撤销原授权。</p>
    </div>}
    {pending.payload.reason_code === 'external_mcp_scope_changed' && <div className="notice amber" role="status">
      <p>远端公布的工具接口与先前记录不一致。请查看新接口，确认新范围或修订当前步骤。</p>
      <details><summary>查看实际发现的工具及字段</summary><pre className="code-block">{JSON.stringify(pending.payload.external_tool_evidence, null, 2)}</pre></details>
    </div>}
    {pending.kind === 'plan' && Array.isArray(pending.payload.discovery_catalog) && <details>
      <summary>查看已发现候选资源（不代表授权）</summary>
      <p>按来源分组，保留精确候选。可使用下方方案修订或填写调整意见选择替代资源，仍须确认外部访问范围。</p>
      {(pending.payload.discovery_catalog as {source_key: string; channel: string; source_record: string; candidates: {id: string; name: string; url: string; evidence_url?: string; schema_digest?: string}[]}[]).map(group =>
        <details key={group.source_key}><summary>{group.channel} · {group.source_record} · {group.candidates.length} 条证据</summary>
          <ul>{group.candidates.map(candidate => <li key={candidate.id}><strong>{candidate.name}</strong><br />
            <code>{candidate.id}</code><br /><span className="mono">{candidate.url}</span>
            {candidate.evidence_url && <p>来源证据：{candidate.evidence_url}</p>}
            {candidate.schema_digest && <p>Schema 摘要：<code>{candidate.schema_digest}</code></p>}</li>)}</ul>
        </details>)}
    </details>}

    {pending.options.includes('revise') && (plan || approvedPlan) && <RevisionEditor id={pending.id} plan={(plan || approvedPlan)!} stepId={pending.step_id} busy={busy}
      submit={extra => onDecision('revise', comment, { ...revisionExtra, ...extra })} />}
    {pending.options.includes('check_tool_repair') && <ToolRepairEditor pending={pending} busy={busy} onDecision={onDecision} />}
    {pending.kind === 'plan' && !!pending.payload.recovery_code && <details><summary>查看本次关联的修正稿</summary>
      <p>原执行回执与重试核验义务保留。批准计划后，代码仍需经过 Code Gate 和执行端复验。</p>
      <pre className="code-block">{typeof recoveryCode?.text === 'string' ? recoveryCode.text : JSON.stringify(pending.payload.recovery_code, null, 2)}</pre></details>}
    {pending.payload.reason_code === 'memory_required' && <div className="notice amber" role="status"><p>必需历史记忆尚未满足，步骤已暂停。</p><p>重试会重新检索并验证；满足条件后按原方案继续。只有修改条件、方法或参数才重新确认方案。</p></div>}
    {pending.payload.reason_code === 'context_query_limit' && <p className="notice amber" role="status">本步骤经过 {typeof pending.payload.context_query_count === 'number' ? pending.payload.context_query_count : 4} 次只读补充查询，仍未解决信息缺口，已暂停。请补充说明或修订方案；已有结果和已确认参数已保留。</p>}
    {pending.payload.reason_code === 'tool_output_repair_required' && <div className="notice amber" role="status">
      <p>工具已返回，但输出契约未通过。诊断和生成代码不会自动授权执行。</p>
      {typeof pending.payload.diagnosis === 'string' && <p>{pending.payload.diagnosis}</p>}
      <p>原执行状态未知时必须先核查原回执；点击确认不能绕过停止核实。新尝试可能重复已发生的副作用。</p>
      {typeof pending.payload.code === 'string' && <pre>{pending.payload.code}</pre>}
    </div>}
    {pending.payload.reason_code === 'capability_selection_invalid' && <p className="notice amber" role="status">工具／软件筛选返回了候选目录以外的资源，纠正后仍未通过校验。已保留确认的资料，尚未执行分析；可重试筛选或停止。</p>}
    {plannerRecovery && <div className="notice amber" role="status"><p>{recoveryMessage}</p>
      {failure?.message && <p>{failure.message}</p>}
      {automaticRepair?.reason && <p>自动纠错已暂停：{automaticRepair.reason}。原始异常与预算凭据保留。</p>}
      {(pending.payload.diagnostics as { reason?: string } | undefined)?.reason === 'truncated' && <p>本次规划输出被截断。</p>}
      {!!pending.payload.revision_retry && <p>原方案和修改意见已保留；本次修订尚未应用。</p>}</div>}
    {plannerRecovery && <><p className="small muted">人工修订不受自动纠正额度限制。提交后重新校验和审核。</p>{!pending.payload.plan && !approvedPlan && !pending.payload.draft && <p className="notice amber">此记录未保存可编辑的完整方案。可手工新建完整修订稿，或补充说明后重新规划；历史缺失内容不会被补造。</p>}
      <details open><summary>具体字段错误</summary><pre className="code-block">{JSON.stringify((pending.payload.diagnostics as {issues?: unknown})?.issues || pending.payload.diagnostics, null, 2)}</pre></details>
      <DecisionArtifacts taskId={taskId} runId={runId} artifacts={[...new Map([...artifacts, ...((pending.payload.evidence_artifacts as Artifact[] | undefined) || [])].map(a => [a.id, a])).values()].filter(a => (pending.payload.evidence_artifact_ids as string[] | undefined)?.includes(a.id) || (pending.payload.attempt_artifacts as Artifact[] | undefined)?.some(ref => ref.id === a.id))} /></>}
    {plannerRecovery && Array.isArray((pending.payload.diagnostics as {revision_diagnostics?:unknown[]}|undefined)?.revision_diagnostics) &&
      ((pending.payload.diagnostics as {revision_diagnostics:Record<string,unknown>[]}).revision_diagnostics).map((report,index) => <details key={index}>
        <summary>本次修订比较 · 候选 {index + 1}</summary>
        <p>{report.progress ? '已证明修复进展，仍须通过原有校验与批准。' : '尚未证明有效修复进展；请查看新增问题、范围外修改及未完成的检查。'}</p>
        <dl>{[['resolved','已解决的旧问题'],['remaining','仍然存在的问题'],['introduced','本次引入的问题'],['newly_discovered','新发现的历史问题'],['origin_unverified','来源尚待核实的问题'],['not_checked','尚不能检查'],['out_of_scope','范围外修改（未应用）']].map(([key,label]) => <div key={key}><dt>{label}</dt><dd>{Array.isArray(report[key]) ? (report[key] as unknown[]).length : 0}</dd></div>)}</dl>
        <pre className="code-block">{JSON.stringify(report,null,2)}</pre>
      </details>)}
    {plannerRecovery && !!pending.payload.draft && <details><summary>本次未应用的方案草稿（参考）</summary><pre className="code-block">{JSON.stringify(pending.payload.draft,null,2)}</pre></details>}
    {plannerRecovery && !!pending.payload.selection && <details><summary>本次资源选择与绑定（只读依据）</summary><pre className="code-block">{JSON.stringify(pending.payload.selection, null, 2)}</pre></details>}
    {typeof pending.payload.handoff === 'string' && <p className="small muted">{pending.payload.handoff}</p>}
    {pending.payload.reason_code === 'execution_infrastructure_blocked' && <p className="notice amber" role="status">执行被环境、输入材料或执行证据问题阻止。代码、方案和已有结果已保留；本次技术阻断未消耗代码修复额度，请先处理对应组件。</p>}
    {pending.payload.reason_code === 'execution_authorization_blocked' && <p className="notice amber" role="status">当前授权或资源绑定不能用于新执行。请通过原有授权流程核对；修改科学计算代码不能解决此问题。</p>}
    {plannerRecovery && !!pending.payload.diagnostics && <details><summary>查看方案校验原因</summary><pre className="code-block">{JSON.stringify(pending.payload.diagnostics, null, 2)}</pre></details>}
    {pending.kind === 'result' && <><p className="decision-goal">{pending.step_id ? `步骤结果 · ${step?.goal || pending.step_id}` : '最终结果确认'}</p>
      {step?.method && <p className="small muted">方法：{step.method}</p>}
      {pending.payload.reason_code === 'step_repair_limit' && typeof pending.payload.repair_attempts === 'number' && typeof pending.payload.max_step_repairs === 'number' && <p className="notice amber" role="status">本步骤已自动修正 {pending.payload.repair_attempts} / {pending.payload.max_step_repairs} 次，达到上限，已暂停等待你处理。执行失败的步骤需修订后重新确认。</p>}
      {typeof pending.payload.feedback === 'string' && <p className="notice amber">{pending.payload.feedback}</p>}
      {Array.isArray(pending.payload.issues) && <ul className="inline-error">{pending.payload.issues.filter((issue): issue is string => typeof issue === 'string').map((issue, index) => <li key={index}>{issue}</li>)}</ul>}
      {typeof pending.payload.reason === 'string' && <p className="small muted">{pending.payload.reason}</p>}
      {!!reviewedExecutions.length && <section aria-label="本次执行代码与输出"><h4>实际执行与输出</h4>{reviewedExecutions.map(record => <div key={record.request.execution_id}>
        <p className="small muted">{record.request.language.toUpperCase()} · {executionLabel(record.result)}</p>
        <details><summary>查看实际执行代码</summary><pre className="code-block">{record.request.code}</pre></details>
        <pre className="code-block">{record.result.stdout || record.result.summary || '本次执行没有标准输出，请查看下方结果文件。'}</pre>
        {record.result.stderr && <details><summary>运行提示与错误输出</summary><pre className="code-block">{record.result.stderr}</pre></details>}
      </div>)}</section>}
      <DecisionArtifacts taskId={taskId} runId={runId} artifacts={artifacts.filter(artifact => Array.isArray(pending.payload.artifacts) && pending.payload.artifacts.some(item => item && typeof item === 'object' && 'id' in item && item.id === artifact.id))} /></>}
    {Array.isArray(pending.payload.observations) && <details><summary>查看执行观察</summary><pre>{pending.payload.observations.join('\n\n')}</pre></details>}
    {conflicts.some(conflict => conflict.candidates.some(item => item.source === 'managed-dependency')) && <p className="small muted">历史软件记录保留原身份；包需求由 EnvironmentManager 与批准回执核验。更改资源选择后需要重新确认方案。</p>}
    {conflicts.map(conflict => <label className="field" key={conflict.key}>选择本次工具或软件版本 · {conflict.candidates[0]?.name || conflict.key}<select value={capabilityChoices[conflict.key] || ''} onChange={event => setCapabilityChoices(previous => ({ ...previous, [conflict.key]: event.target.value }))}><option value="" disabled>请选择</option>{conflict.candidates.map(item => <option key={item.id} value={item.id}>{capabilityLabel(item)}</option>)}</select></label>)}
    <FailureDiagnosis value={pending.payload.code_diagnosis} />
    {advanced && <details className="decision-payload"><summary>查看原始确认数据<ChevronDown size={14} /></summary><pre>{JSON.stringify(pending.payload, null, 2)}</pre></details>}
    {(editing || plannerRecovery) && plan && pending.options.includes('revise') && <label className="field">修订范围<select aria-label="修订范围" value={revisionMode} disabled={busy} onChange={event => setRevisionMode(event.target.value)}>
      <option value="inherited">沿用原修改范围（异常纠错仅修改问题及必要关联部分）</option>
      <option value="global">明确请求全局重新规划（仍保留执行、预算和授权约束）</option>
    </select></label>}
    {editing && <label className="field">修改意见<textarea aria-label="修改意见" value={comment} onChange={event => setComment(event.target.value)} placeholder="说明要调整的方法、参数或结果呈现…" rows={3} /></label>}
    <details open={advanced} onToggle={event => setAdvanced(event.currentTarget.open)}><summary className="small muted">高级确认参数（JSON）</summary>
      <textarea className="json-editor" aria-label="高级确认参数" value={json} onChange={event => setJson(event.target.value)} rows={5} spellCheck={false} />
      <p className="small muted">适用于参数修订、候选方案和检索证据选择。确认标识由当前审核卡片提供。</p></details>
    {error && <p className="inline-error" role="alert">{error}</p>}
    <div className="decision-actions">
      {plannerRecovery && pending.options.includes('other') && !editing && <button className="button" disabled={busy} onClick={() => setEditing(true)}>补充规划说明</button>}
      {pending.options.includes('accept') && <button className="button primary" disabled={busy} onClick={() => void submit('accept')}>{busy ? <Spinner /> : <Play size={16} />}{environmentBlocked ? '重新检查环境' : pending.payload.reason_code === 'external_destination_required' ? '确认目标授权并继续' : pending.kind === 'result' ? '确认结果并继续' : '确认并继续'}</button>}
      {pending.options.includes('continue') && <button className="button primary" disabled={busy} onClick={() => void submit('continue')}><Play size={16} />{pending.payload.reason_code === 'tool_output_repair_required' ? '批准此修复／重执行方案' : pending.payload.reason_code === 'capability_selection_invalid' ? '重试能力筛选' : plannerRecovery ? '重新生成方案' : pending.payload.reason_code === 'memory_required' ? '重试记忆并继续' : '继续'}</button>}
      {pending.options.includes('other') && <button className="button" disabled={busy} onClick={() => editing ? void submit('other') : setEditing(true)}>{plannerRecovery ? (editing ? '提交意见并重新规划' : '补充意见重新规划') : editing ? '提交修改意见' : '提出修改'}</button>}
      {pending.options.includes('diagnose') && <button className="button" disabled={busy} onClick={() => void submit('diagnose')}>只读诊断（历史记录）</button>}
      {advanced && pending.options.includes('revise') && <button className="button" disabled={busy} onClick={() => void submit('revise')}>提交参数修订</button>}
      {pending.options.includes('format') && <button className="button" disabled={busy} onClick={() => editing ? (comment.trim() ? void submit('format') : setError('请先填写呈现修改要求。')) : setEditing(true)}>{editing ? '提交呈现修改' : '调整呈现'}</button>}
    </div>
  </section>;
}

export function RunContent({ run, view, events, streamState, actionBusy, requestError, onDecision, onResume, onPause, onRecover, onStop, onRefresh, onNewRun, notify, ragReview, onRagReview, planReview, onPlanReview, historical = false, draftScope = '' }: {
  run: RunIndex; view?: RunView; events: RunEvent[]; streamState: string; actionBusy: boolean; requestError: string;
  onDecision: (action: string, comment: string, extra: Record<string, unknown>) => Promise<void>;
  onResume: () => void; onPause: () => void; onRecover: () => void; onStop: () => void; onRefresh: () => void; onNewRun: () => void; notify: (text: string) => void;
  ragReview?: RagReviewDraft; onRagReview: (draft: RagReviewDraft) => void;
  planReview?: PlanReviewDraft; onPlanReview: (draft: PlanReviewDraft) => void;
  historical?: boolean;
  draftScope?: string;
}) {
  const [tab, setTab] = useState('summary');
  const [importOpen, setImportOpen] = useState(false);
  const importsAvailable = useDependencyImports();
  const [downloadBusy, setDownloadBusy] = useState(false);
  const [includeExecution, setIncludeExecution] = useState(false);
  const result = view?.result;
  const lastExecution = result?.executions.at(-1);
  const planValidationFailed = result?.error_code === 'plan_validation_failed';
  const actions = historical && terminal(view?.status || run.status) ? [] : view?.available_actions || [];
  const dependency = view?.dependency_preparation;
  const dependencyStopped = !!view && terminal(view.status) && dependency?.stage !== 'ready';
  const report = async (format: 'markdown' | 'html' | 'json') => {
    setDownloadBusy(true);
    try { await download(`${runPath(view!.task_id, run.id)}/report?format=${format}&include_execution=${includeExecution}`, `bioagent-${run.id.slice(0, 8)}.${format === 'markdown' ? 'md' : format}`); }
    catch (error) { notify(errorMessage(error)); } finally { setDownloadBusy(false); }
  };
  const resultText = result?.markdown || result?.candidate || '';
  const originalFailure = result?.error_code;
  return <div className="conversation">
    {importOpen && <SoftwareImportDialog onClose={() => setImportOpen(false)} onDone={onRefresh} />}
    <article className="user-message"><span className="avatar small-avatar">你</span><div><strong className="message-name">你</strong><div className="user-bubble">{run.query}</div><time>{timeLabel(run.createdAt)}</time></div></article>
    <article className="agent-message"><Dna size={30} className="agent-mark" strokeWidth={1.4} /><div className="agent-content">
      <div className="message-heading"><strong>BioAgent</strong><Status view={view} fallback={run.status} /></div>
      {!view && <div className="notice"><Spinner />{run.status === 'submission_unknown' ? '提交结果待核对，正在查询原运行。' : run.status === 'rejected' ? '本次请求未被接受，可调整后新建运行。' : '正在读取服务端运行状态…'}<button className="text-button" onClick={onRefresh}>核对状态</button></div>}
      {requestError && <p className="inline-error" role="alert">{requestError}</p>}
      {streamState === 'reconnecting' && view && !terminal(view.status) && <div className="notice small"><RefreshCw size={15} />连接中断，正在重新连接。任务状态以服务端为准。</div>}
      {streamState === 'service_error' && view && <div className="notice small danger">运行状态接口读取失败，正在重试。下方保留最近一次成功读取的状态，不能据此判断任务失败；请勿重复提交任务。</div>}
      {view && !terminal(view.status) && <div className="progress-block"><span className="eyebrow">TASK PROGRESS</span><div className="progress-current">{view.status === 'blocked' ? <Pause size={18} /> : <span className="live-indicator" />}<span>{statusLabel(view)}{view.last_node ? ` · ${(view.last_node === 'await_decision' && !view.pending_decision ? '用户决定已接收' : nodeName(view.last_node))}` : ''}</span></div>
        {events.filter((event, index) => index === 0 || event.summary !== events[index - 1].summary || event.node !== events[index - 1].node).slice(-3).map(event => <div className="progress-line" key={event.id}><Circle size={8} /><span>{event.summary || nodeName(event.node) || event.type}</span></div>)}</div>}
      {dependency && <section className={`dependency-progress ${dependency.stage === 'blocked' ? 'dependency-blocked' : ''}`} aria-label="分析依赖准备">
        <header><strong>{dependencyStopped ? '依赖准备已停止' : dependency.stage === 'unverified' ? '部分依赖尚未验证' : dependency.stage === 'ready' ? '分析依赖已就绪' : dependency.stage === 'blocked' ? '分析依赖准备暂停' : '正在准备分析依赖'}</strong>
          {typeof dependency.elapsed_seconds === 'number' && <span className="small muted">已用 {dependency.elapsed_seconds} 秒</span>}</header>
        {dependency.limits_enabled === false ? <p className="small muted">本机测试已关闭依赖准备的资源与总时限上限。</p> : typeof dependency.timeout_seconds === 'number' && <p className="small muted">本次依赖准备总时限 {dependency.timeout_seconds} 秒，超时后暂停并保留已确认方案。</p>}
        <p role="status">{dependencyStopped ? `最后记录：${dependency.message}` : dependency.message}</p>
        {dependency.verification && <ul>{Object.entries(dependency.verification).map(([name,fact])=><li key={name}>{name} · {String(fact.status)}：{String(fact.reason)}</li>)}</ul>}
        {dependency.package && <p className="small"><span className="muted">软件包：</span>{dependency.package}</p>}
        {dependency.repository && <p className="small break-all"><span className="muted">当前仓库：</span>{dependency.repository}</p>}
        {dependency.download_file && typeof dependency.downloaded_bytes === 'number' && <p className="small break-all">
          <span className="muted">{!dependencyStopped && dependency.stage !== 'blocked' && !!dependency.active_downloads ? '当前传输' : '最近传输'}：</span>{dependency.download_file} · 已接收 {sizeLabel(dependency.downloaded_bytes)}
          {!dependencyStopped && dependency.stage !== 'blocked' && !!dependency.active_downloads && ` · ${dependency.active_downloads} 个文件传输中`}</p>}
        {!!dependency.log_tail?.length && <details><summary>查看补包日志</summary><pre>{dependency.log_tail.join('\n')}</pre></details>}
        {typeof dependency.total_bytes === 'number' && typeof dependency.downloaded_bytes === 'number' && <progress aria-label="依赖下载进度" max={dependency.total_bytes || 1} value={dependency.downloaded_bytes} />}
        <p className="small muted">{typeof dependency.total_bytes === 'number' && `文件大小 ${sizeLabel(dependency.total_bytes)} · `}
          {typeof dependency.bytes_per_second === 'number' && `${sizeLabel(dependency.bytes_per_second)}/秒 · `}
          {typeof dependency.eta_seconds === 'number' && `预计剩余 ${Math.ceil(dependency.eta_seconds)} 秒 · `}
          {dependency.retry_attempt && `第 ${dependency.retry_attempt} 次尝试 · `}{dependency.cache_hit ? '缓存命中' : dependency.resumed ? '断点续传' : ''}</p>
        {(dependency.stage === 'blocked' || view?.recovery_reason?.code === 'dependency_preparation_required') && <><p className="small">{dependency.verification && Object.values(dependency.verification).some(fact=>fact.status==='unverified') ? '尚未证明依赖在实际执行环境中可用；请核查上方原因后恢复。未验证不代表需要安装。' : '下载未完成的部分已保留。也可手动下载匹配当前环境的包及其依赖，导入后再重试当前任务。'}</p>
          {importsAvailable && <button className="button" onClick={() => setImportOpen(true)}>导入本地依赖 / Tool</button>}</>}
      </section>}
      {view?.status === 'blocked' && lastExecution && <div className="notice small" role="status" aria-label="原执行处理状态">
        <strong>{executionLabel(lastExecution.result)}</strong><span>{lastExecution.result.summary}</span>
        {lastExecution.result.error_code && <span>错误代码：{lastExecution.result.error_code}</span>}</div>}
      {view?.knowledge?.processing && <div className="notice small" role="status">参考证据处理：{String(view.knowledge.processing.message || view.knowledge.processing.stage)}{typeof view.knowledge.processing.attempts === 'number' && ` · 已尝试 ${view.knowledge.processing.attempts} 次`}</div>}
      {view?.pending_decision && actions.includes('decision') && (view.pending_decision.kind === 'rag_documents'
        ? <Suspense fallback={<Spinner />}><RagDecisionCard key={view.pending_decision.id} pending={view.pending_decision} busy={actionBusy} onDecision={onDecision} saved={ragReview} onChange={onRagReview} /></Suspense>
        : <ReviewDraftScope.Provider value={draftScope}><DecisionCard key={view.pending_decision.id} pending={view.pending_decision} busy={actionBusy} onDecision={onDecision} saved={planReview} onChange={onPlanReview} taskId={view.task_id} runId={view.run_id} artifacts={result?.artifacts || []} approvedPlan={result?.plan} result={result} /></ReviewDraftScope.Provider>)}
      {!!result?.recovery_diagnostics?.length && <section className="step-receipts" aria-label="恢复诊断记录"><h3>恢复诊断记录</h3>{result.recovery_diagnostics.map((item, index) => <p key={index}>诊断 {String(item.operation_id)} · {String(item.phase)}{item.error_code ? ` · ${String(item.error_code)}` : ''}；原执行回执和重试限制保持有效。</p>)}</section>}
      {view?.pending_decision?.step_id && result?.plan?.approved && ['code','result','plan'].includes(view.pending_decision.kind) && view.pending_decision.options.includes('revise') && actions.includes('decision') && <Suspense fallback={<Spinner />}><RevisionDocuments busy={actionBusy} onDecision={onDecision}/></Suspense>}
      {!!result?.steps.length && <section className="step-receipts" aria-label="步骤审核记录"><h3>步骤审核记录</h3>{result.steps.map(step => <div key={step.step_id}>
        <strong>{result.plan?.draft.steps.find(item => item.id === step.step_id)?.goal || step.step_id}</strong><span>{({ pending: '待执行', running: '进行中', awaiting_review: '等待审核', complete: '已完成', blocked: '已暂停' })[step.status || 'pending']}</span>
        <small>{step.user_accepted ? '已人工确认 · ' : ''}自动审查 {step.reviews ?? 0} 次 · 修正 {step.repairs ?? 0} 次</small>
        {!!step.notes?.length && <details><summary>查看审查意见</summary>{step.notes.map((note, index) => <p key={index} className="small">{note}</p>)}</details>}
      </div>)}</section>}
      {view?.knowledge && view?.pending_decision?.kind !== 'rag_documents' && <Suspense fallback={<Spinner />}><KnowledgeSummary packet={view.knowledge} /></Suspense>}
      {view?.status === 'pausing' && <section className="recovery-card">
        <p role="status">已请求暂停，等待当前{view.last_node === 'dependency_prepare' ? '依赖准备' : '操作'}结束并保存检查点。暂停确认后即可继续任务。</p>
        <div className="decision-actions">
          <button className="button primary" disabled><Play size={16} />继续任务</button>
          <button className="button" disabled={actionBusy} onClick={onRefresh}><RefreshCw size={16} />刷新状态</button>
        </div>
      </section>}
      {view?.status === 'paused' && <section className="recovery-card"><span className="badge amber">已主动暂停</span><h3>结果与检查点已保存</h3><p>点击继续任务，从尚未执行的节点继续；已完成的计算不会因暂停重新运行。</p><button className="button primary" disabled={actionBusy || !actions.includes('ordinary_resume')} onClick={onResume}><Play size={16} />继续任务</button></section>}
      {view?.status === 'blocked' && !view.pending_decision && <section className="recovery-card"><span className="badge amber">{statusLabel(view)}</span><h3>{view.cancel_requested ? '正在确认停止结果' : originalFailure === 'budget_exhausted' || view.recovery_reason?.code === 'budget_exhausted' ? '运行预算已耗尽' : view.recovery_reason?.code === 'dependency_preparation_required' ? '修复依赖准备问题后继续' : view.recovery_reason ? '先核查执行结果，再继续' : '运行已暂停'}</h3>
        {originalFailure && <p aria-label="原始阻塞原因">原始原因：{originalFailure}{originalFailure === 'budget_exhausted' ? '。预算与原始用量保留，继续操作不会自动补充额度。' : originalFailure.startsWith('environment_') ? '。环境或依赖未满足，需按实际约束处理。' : ''}</p>}
        <p>{view.recovery_reason?.message || (view.cancel_requested ? '停止请求已提交，执行结果尚未确认。' : '已有运行记录已保存，请根据当前可用操作继续。')}</p>
        <div className="decision-actions">{actions.includes('execution_recovery') && <button className="button primary" disabled={actionBusy} onClick={onRecover}><Play size={16} />核查并继续</button>}
          {actions.includes('ordinary_resume') && <button className="button primary" disabled={actionBusy} onClick={onResume}><Play size={16} />{view.recovery_reason?.code === 'dependency_preparation_required' ? '重试依赖并继续' : '恢复运行'}</button>}
          <button className="button" disabled={actionBusy} onClick={onRefresh}><RefreshCw size={16} />刷新状态</button></div>
        {actions.includes('execution_recovery') && <p className="small muted">查询原执行回执，确认后继续后续步骤。</p>}</section>}
      {view && terminal(view.status) && <>
        {result?.error_code === 'knowledge_context_too_large' && <div className="notice amber" role="alert">筛选出的资料全文超过本次上下文上限。请重新发起分析，在资料确认页排除部分资料后继续。</div>}
        {planValidationFailed && <div className="notice danger" role="alert" aria-label="方案校验失败"><div><strong>分析方案未通过校验</strong>
          {result?.warnings?.map((warning, index) => <p key={index}>{warning}</p>)}
          <p>该版方案尚未提交执行。已有运行记录和文件保留，修复后可继续对话重新发起分析。</p></div></div>}
        {view.status !== 'complete' && !planValidationFailed && <div className={`notice ${view.status === 'failed' ? 'danger' : 'amber'}`}><strong>{statusLabel(view)}</strong><span>{view.status === 'partial' ? '请查看已有结果和未完成事项。' : view.status === 'cancelled' ? '运行已取消，已有记录保留。' : '本次运行已结束，已有记录和文件保留。'}</span></div>}
        <div className="tabs result-tabs">{[['summary', '结果概览'], ['execution', '执行记录'], ['evidence', '引用资料']].map(([key, label]) => <button className={tab === key ? 'active' : ''} onClick={() => setTab(key)} key={key}>{label}</button>)}</div>
        {tab === 'summary' && (result ? <ResultFiles taskId={view.task_id} runId={view.run_id} artifacts={result.artifacts} result={result}>
          {open => resultText ? <Markdown text={resultText} artifacts={result.artifacts} onArtifact={open} /> : <p className="muted">本次运行没有可展示的结果正文。</p>}
        </ResultFiles> : <p className="muted">本次运行没有可展示的结果正文。</p>)}
        {tab === 'execution' && (result?.executions?.length ? result.executions.map((record, index) => <details className="execution-item" key={index}><summary>执行 {index + 1} · {record.request.language} · {executionLabel(record.result)}</summary><pre>{record.request.code}</pre><pre>{record.result.stdout || record.result.summary || '无标准输出'}</pre>{record.result.stderr && <pre>{record.result.stderr}</pre>}</details>) : <p className="muted">本次运行没有代码执行记录。</p>)}
        {tab === 'evidence' && <Suspense fallback={<Spinner />}><EvidenceResult evidence={result?.evidence} /></Suspense>}
        {!planValidationFailed && !!result?.warnings?.length && <details className="warnings"><summary>运行说明与警告（{result.warnings.length}）</summary>{result.warnings.map((warning, index) => <p key={index}>{warning}</p>)}</details>}
        {result?.error_code && (modelMessages[result.error_code] ? <div className="notice danger" role="alert"><span>{modelMessages[result.error_code]}</span>{result.error_code !== 'model_context_exceeded' && <a href="/settings/account">检查模型 API 配置</a>}</div> : <p className="small muted">错误类别：<code>{result.error_code}</code></p>)}
        {result && <div className="report-actions"><button className="button primary" disabled={downloadBusy} onClick={() => void report('markdown')}>{downloadBusy ? <Spinner /> : <Download size={16} />}下载报告</button>
          <button className="button" disabled={downloadBusy} onClick={() => void report('html')}>HTML 报告</button>
          <button className="button" disabled={downloadBusy} onClick={() => void report('json')}>JSON</button>
          <label className="file-history small"><input type="checkbox" checked={includeExecution} onChange={event => setIncludeExecution(event.target.checked)} />附执行记录</label>
          {resultText && <IconButton label="复制结果正文" onClick={() => { void navigator.clipboard.writeText(resultText).then(() => notify('结果正文已复制')).catch(() => notify('复制未完成，请手动选择正文复制。')); }}><Clipboard size={17} /></IconButton>}
        </div>}
      </>}
      {view && <MemoryReceipt key={`${view.task_id}:${view.run_id}`} receipt={view.memory} taskId={view.task_id} runId={view.run_id} onRefresh={onRefresh} />}
      {actions.includes('pause') && <button className="text-button" disabled={actionBusy} onClick={onPause}><Pause size={14} />暂停任务</button>}
      {actions.includes('cancel') && <button className="text-button stop-link" disabled={actionBusy} onClick={onStop}><Square size={12} />{view?.cancel_requested ? '再次请求停止' : '停止任务'}</button>}
      {!historical && (actions.includes('new_run_draft') || run.status === 'rejected') && <button className="text-button new-run-link" onClick={onNewRun}>继续对话<ArrowRight size={14} /></button>}
      {!!events.length && <details className="event-log"><summary>查看状态事件（{events.length}）</summary>{events.map(event => <div key={event.id}><time>{timeLabel(event.created_at)}</time><span>{event.summary || nodeName(event.node) || event.type}</span></div>)}</details>}
    </div></article>
  </div>;
}

export function RunDetails({ view, resources, onClose }: { view?: RunView; resources: Resource[]; onClose: () => void; notify: (text: string) => void }) {
  const [tab, setTab] = useState('artifacts');
  const artifacts = view?.result?.artifacts || [];
  const plan = asPlan(view?.pending_decision?.payload.plan) || view?.result?.plan;
  return <aside className="details-panel run-details"><div className="details-heading"><h2>任务详情</h2><IconButton label="关闭任务详情" onClick={onClose}><X size={18} /></IconButton></div>
    <div className="tabs"><button className={tab === 'artifacts' ? 'active' : ''} onClick={() => setTab('artifacts')}>产物</button><button className={tab === 'data' ? 'active' : ''} onClick={() => setTab('data')}>数据与计划</button></div>
    {tab === 'artifacts' ? <section className="detail-section"><h3>生成文件</h3>{artifacts.length && view ? <ResultFiles key={`${view.task_id}:${view.run_id}`} taskId={view.task_id} runId={view.run_id} artifacts={artifacts} result={view.result || undefined} compact /> : <Empty title="暂无生成文件">{view && terminal(view.status) ? '本次运行没有登记文件产物。' : '任务生成的图表和文件会显示在这里。'}</Empty>}</section>
      : <><section className="detail-section"><h3>实际绑定资源</h3>{resources.length ? resources.map(resource => <div className="bound-resource" key={resource.id}><FileText size={17} /><span>{resource.definition.name}<small>r{resource.revision} · {resource.definition.kind}</small></span></div>) : <p className="muted small">本次尚无已绑定资源。</p>}</section>
        {plan && <section className="detail-section"><h3>分析计划 · r{plan.revision}</h3>{plan.draft.steps.map(step => {
          const progress = view?.result?.steps?.find(item => item.step_id === step.id);
          return <div className="plan-track" key={step.id}>{progress?.status === 'complete' ? <Check size={16} className="green-text" /> : <Circle size={14} />}<span>{step.goal}<small>{step.method}</small></span></div>;
        })}</section>}</>}
    {view?.knowledge?.step_context && <section className="detail-section" aria-label="当前步骤知识与流程事实"><h3>当前步骤知识与 Flow Context</h3>
      <p className="small">知识来源、版本、原文位置和查询状态由后端提供；计划参数与实际执行请求参数分别记录，缺失历史不推断。</p>
      <pre>{JSON.stringify(view.knowledge.step_context,null,2)}</pre></section>}
    {view && <section className="detail-section"><h3>运行信息</h3><dl className="metadata"><div><dt>运行编号</dt><dd className="mono break-all">{view.run_id.slice(0, 12)}</dd></div><div><dt>状态</dt><dd>{statusLabel(view)}</dd></div></dl></section>}
    <div className="panel-footer"><LockKeyhole size={14} />个人任务与资源</div>
  </aside>;
}
