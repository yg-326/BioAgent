import { useState } from 'react';
import { BookOpen, Download, FileText } from 'lucide-react';
import { api, download, errorMessage, referenceText } from './api';
import { Modal, Spinner, UploadDialog } from './components';
import type { KnowledgeDocument, KnowledgePacket, PendingDecision, RagReviewDraft, Resource } from './types';

interface Evidence {
  parent_id: string; parent_text: string; parent_start: number; score: number;
  matched_queries: string[]; spans: { start: number; end: number }[];
  source: { resource_id: string; revision: string; kind: string; name: string; source: string };
}
function sourceLocation(source: string) {
  const start = source.indexOf('{');
  if (start < 0) return source;
  try {
    const part = JSON.parse(source.slice(start));
    const labels = [source.slice(0, start).trim(), part.page_number ? `第 ${part.page_number} 页` : '',
      typeof part.json_path === 'string' ? part.json_path : '', part.extraction === 'ocr' ? 'OCR 提取' : ''].filter(Boolean);
    return labels.join(' · ');
  } catch { return source; }
}

function SourceCard({ doc, location, children, excluded, onExclude }: {
  doc: KnowledgeDocument; location?: string; children?: React.ReactNode; excluded?: boolean; onExclude?: () => void;
}) {
  const [preview, setPreview] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const original = async () => {
    if (!doc.revision) return;
    setBusy(true); setError('');
    try { setPreview(await referenceText(doc.id, doc.revision, doc.kind ?? undefined)); }
    catch (error) { setError(errorMessage(error)); } finally { setBusy(false); }
  };
  return <article className={`rag-source ${excluded ? 'excluded' : ''}`}>
    <header><FileText size={18} /><strong>{doc.name}</strong><span className="badge muted">{doc.revision ? `r${doc.revision}` : '内置资料'}</span></header>
    {location && <p className="small muted break-all">{sourceLocation(location)}</p>}
    {children || <pre className="rag-excerpt">{doc.excerpt}</pre>}
    {doc.truncated && <p className="small muted">此处为预览，后端保留完整原文。</p>}
    <div className="rag-source-actions">
      {!!doc.revision && <button className="text-button" disabled={busy} onClick={() => void original()}>{busy ? <Spinner /> : <BookOpen size={14} />}{doc.kind && doc.kind !== 'know_how' ? '预览来源' : '查看原文'}</button>}
      {!!doc.revision && <button className="text-button" disabled={busy} onClick={() => { setError(''); void download(`/v1/resources/${encodeURIComponent(doc.id)}/content?revision=${doc.revision}`, doc.name).catch(error => setError(errorMessage(error))); }}><Download size={14} />下载原文件</button>}
      {onExclude && <button className="text-button" onClick={onExclude}>{excluded ? '恢复使用' : '排除此资料'}</button>}
      {excluded && <span className="small amber-text">已排除</span>}
    </div>
    {error && <p className="inline-error" role="alert">{error}</p>}
    {preview !== null && <Modal title={`${doc.name} · r${doc.revision}`} wide onClose={() => setPreview(null)}><div className="modal-body">{doc.kind && doc.kind !== 'know_how' && <p className="small muted">此处为来源预览，完整内容请下载原文件。</p>}<pre className="rag-original">{preview}</pre></div></Modal>}
  </article>;
}

export function KnowledgeSummary({ packet }: { packet?: KnowledgePacket | null }) {
  if (!packet || packet.source === 'approved-rag') return null;
  const used = packet.documents.filter(doc => !doc.excluded);
  return <details className="rag-summary"><summary><BookOpen size={16} />{packet.confirmed ? `本次参考资料 · ${used.length} 份` : '自动筛选结果待确认'}</summary>
    <p className="small muted">{packet.candidate_count !== null && packet.candidate_count !== undefined ? `后端从 ${packet.candidate_count} 份可用目录资料中筛选。` : '由后端筛选。'}{packet.method === 'model' ? '模型自动选择。' : packet.method === 'lexical' ? '当前为词法筛选。' : ''}</p>
    {packet.documents.length ? packet.documents.map(doc => <SourceCard key={doc.id} doc={doc} excluded={doc.excluded} />) : <p className="muted">没有筛选出可用参考资料。</p>}
  </details>;
}

export function SupplementDocuments({ busy, onDecision }: { busy: boolean; onDecision: (action:string, comment:string, extra:Record<string,unknown>)=>Promise<void> }) {
  const [open,setOpen] = useState(false), [upload,setUpload] = useState(false), [loading,setLoading] = useState(false);
  const [items,setItems] = useState<Resource[]>([]), [selected,setSelected] = useState<string[]>([]), [error,setError] = useState('');
  const [limit,setLimit] = useState<number|null>(null);
  const choose = async () => {
    setOpen(true); setLoading(true); setError('');
    try {
      const allResources = async () => { const result:Resource[]=[]; for(let offset=0;;offset+=500) { const page=await api.resources(offset); result.push(...page); if(page.length<500) return result; } };
      const [resources,caps] = await Promise.all([allResources(),api.capabilities()]);
      setItems(resources.filter(r=>r.enabled && r.definition.kind==='data' && !!r.definition.know_how_schema));
      setLimit(caps.limits.enabled === false ? null : caps.limits.file_bytes);
    } catch (e) { setError(errorMessage(e)); } finally { setLoading(false); }
  };
  const submit = async () => {
    setError('');
    try { await onDecision('revise','根据所选文档修订后续分析，保留未变化的已完成步骤、用户硬约束和输入资源。',{rag_documents:items.filter(r=>selected.includes(r.id)).map(r=>({id:r.id,revision:r.revision}))}); setOpen(false); }
    catch(e) { setError(errorMessage(e)); }
  };
  return <><button className="button" disabled={busy} onClick={()=>void choose()}>用补充文档修订后续分析</button>
    {open && !upload && <Modal title="补充当前步骤参考证据" onClose={()=>setOpen(false)}><div className="modal-body">
      <p>选择已登记的 Know-how 文档作为方案修订的参考。</p>
      <p>选择“用文档修订后续分析”会提交明确的需求变更，重新经过原方案与环境审批；文档本身不授予安装或执行权限。</p>
      {loading ? <Spinner/> : items.map(item=><label className="field" key={item.id}><span><input type="checkbox" checked={selected.includes(item.id)} onChange={()=>setSelected(v=>v.includes(item.id)?v.filter(id=>id!==item.id):[...v,item.id])}/>{item.definition.name} · r{item.revision}</span></label>)}
      {!loading && !items.length && <p>当前没有可选择的知识文档。</p>}{error && <p role="alert">{error}</p>}
      <div className="decision-actions"><button className="button" disabled={loading || busy} onClick={()=>setUpload(true)}>上传新知识文档</button><button className="button primary" disabled={busy || loading || !selected.length} onClick={()=>void submit()}>用文档修订后续分析</button></div>
    </div></Modal>}
    {upload && <UploadDialog knowledge limit={limit} onClose={()=>setUpload(false)} onUploaded={resource=>{setItems(v=>[resource,...v.filter(r=>r.id!==resource.id)]);setSelected(v=>[...v.filter(id=>id!==resource.id),resource.id]);setUpload(false);}}/>}
  </>;
}

export function RagDecisionCard({ pending, busy, saved, onChange, onDecision }: {
  pending: PendingDecision; busy: boolean; saved?: RagReviewDraft; onChange: (draft: RagReviewDraft) => void;
  onDecision: (action: string, comment: string, extra: Record<string, unknown>) => Promise<void>;
}) {
  const draft = saved?.decisionId === pending.id ? saved : { decisionId: pending.id, excluded: [] };
  const [error, setError] = useState('');
  const packet = pending.payload as unknown as KnowledgePacket;
  const remaining = packet.documents.filter(doc => !draft.excluded.includes(doc.id)).length;
  const confirm = async (withoutDocuments: boolean) => {
    setError('');
    try {
      await onDecision('accept', '', { document_exclusions: draft.excluded, documents_without_knowledge: withoutDocuments });
    } catch (e) { setError(errorMessage(e)); }
  };
  return <section className="decision-card">
    <h3>确认 Know-how 资料</h3>
    {packet.query && <p>{packet.query}</p>}
    {packet.documents.map(doc => <SourceCard key={doc.id} doc={doc} excluded={draft.excluded.includes(doc.id)}
      onExclude={() => onChange({ ...draft, excluded: draft.excluded.includes(doc.id)
        ? draft.excluded.filter(id => id !== doc.id) : [...draft.excluded, doc.id] })} />)}
    {error && <p role="alert">{error}</p>}
    <div className="decision-actions">
      <button className="button primary" disabled={busy || !remaining} onClick={() => void confirm(false)}>使用选中资料</button>
      <button className="button" disabled={busy} onClick={() => void confirm(true)}>继续且不添加资料</button>
      {pending.options.includes("stop") && <button className="button" disabled={busy} onClick={() => void onDecision("stop", "", {}).catch(e => setError(errorMessage(e)))}>停止任务</button>}
    </div>
  </section>;
}

export function EvidenceResult({ evidence }: { evidence?: Record<string, unknown> }) {
  const items = Object.entries(evidence || {}) as [string, { source?: Evidence['source']; excerpts?: { text: string; start: number; end: number }[] }][];
  if (!items.length) return <p className="muted">本次运行没有登记检索证据。</p>;
  return <div className="rag-evidence">{items.map(([id, item]) => item.source ? <SourceCard key={id} doc={{ id: item.source.resource_id, name: item.source.name, revision: Number(item.source.revision) || undefined, excerpt: '', kind: item.source.kind }} location={item.source.source}>
    <span className="small muted break-all">引用编号：{id}</span>{item.excerpts?.map(span => <pre className="rag-excerpt" key={span.start}>{span.text}</pre>)}
  </SourceCard> : null)}</div>;
}
