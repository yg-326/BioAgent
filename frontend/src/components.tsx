import { createContext, useContext, useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { Check, FileUp, LoaderCircle, X, Upload, FileText, AlertCircle } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { errorMessage, upload } from './api';
import { sizeLabel } from './model';
import type { Artifact, Resource } from './types';

export function IconButton({ label, children, onClick, disabled }: { label: string; children: ReactNode; onClick?: () => void; disabled?: boolean }) {
  return <button className="icon-button" type="button" aria-label={label} title={label} onClick={onClick} disabled={disabled}>{children}</button>;
}
export function Spinner() { return <LoaderCircle className="spin" size={17} aria-label="正在加载" />; }
export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="empty"><FileText size={32} strokeWidth={1.2} /><strong>{title}</strong>{children && <p>{children}</p>}</div>;
}
const MarkdownFiles = createContext<{ artifacts: Artifact[]; onArtifact?: (artifact: Artifact) => void }>({ artifacts: [] });
function MarkdownLink({ children, href }: { children?: ReactNode; href?: string }) {
  const { artifacts, onArtifact } = useContext(MarkdownFiles);
  const artifact = artifacts.find(item => href === `#bioagent-artifact-${encodeURIComponent(item.id)}`);
  return artifact && onArtifact ? <a href={href} onClick={event => { event.preventDefault(); onArtifact(artifact); }}>{children} · {artifact.original.filename}</a>
    : <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>;
}
const markdownComponents = {
  a: MarkdownLink,
  img: ({ alt }: { alt?: string }) => <span className="muted">[图片：{alt || '请在产物列表查看'}]</span>,
};
export function Markdown({ text, artifacts = [], onArtifact }: { text: string; artifacts?: Artifact[]; onArtifact?: (artifact: Artifact) => void }) {
  const linkedText = onArtifact ? text.replace(/\[artifact:([^\]\n]+)\]/g, (original, id: string) => {
    const artifact = artifacts.find(item => item.id === id);
    return artifact ? `[查看文件](#bioagent-artifact-${encodeURIComponent(id)})` : original;
  }) : text;
  return <MarkdownFiles.Provider value={{ artifacts, onArtifact }}><div className="markdown"><ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>{linkedText}</ReactMarkdown></div></MarkdownFiles.Provider>;
}
export function Modal({ title, children, onClose, wide = false }: { title: string; children: ReactNode; onClose: () => void; wide?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const id = useId();
  const closeRef = useRef(onClose); closeRef.current = onClose;
  useEffect(() => {
    const previous = document.activeElement as HTMLElement;
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    ref.current?.focus();
    const keydown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); closeRef.current(); }
      if (event.key !== 'Tab') return;
      const items = [...(ref.current?.querySelectorAll<HTMLElement>('button:not(:disabled),input:not(:disabled),textarea:not(:disabled),select:not(:disabled),a[href],[tabindex="0"]') || [])].filter(item => item.getClientRects().length);
      if (!items.length) { event.preventDefault(); return; }
      const first = items[0], last = items[items.length - 1];
      if (event.shiftKey && (document.activeElement === first || document.activeElement === ref.current)) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && (document.activeElement === last || document.activeElement === ref.current)) { event.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', keydown);
    return () => { document.body.style.overflow = oldOverflow; document.removeEventListener('keydown', keydown); previous?.focus(); };
  }, []);
  return <div className="modal-shade" onMouseDown={event => { if (event.target === event.currentTarget) onClose(); }}>
    <div className={`modal ${wide ? 'wide' : ''}`} role="dialog" aria-modal="true" aria-labelledby={id} tabIndex={-1} ref={ref}>
      <header><h2 id={id}>{title}</h2><IconButton label="关闭弹窗" onClick={onClose}><X size={19} /></IconButton></header>
      {children}
    </div>
  </div>;
}

interface UploadJob { file: File; progress: number; state: 'pending' | 'uploading' | 'done' | 'error'; message?: string }
export function UploadDialog({ limit, knowledge, onClose, onUploaded }: {
  limit: number | null; knowledge: boolean; onClose: () => void; onUploaded: (resource: Resource) => void;
}) {
  const [jobs, setJobs] = useState<UploadJob[]>([]);
  const purpose = knowledge ? 'knowledge' : 'analysis';
  const [busy, setBusy] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const controller = useRef(new AbortController());
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; controller.current.abort(); }; }, []);
  const addFiles = (files: File[]) => setJobs(previous => [...previous, ...files.map(file => {
    let message = '';
    if (!file.size) message = '文件为空，请检查内容。';
    if (limit !== null && file.size > limit) message = `超过当前服务限制 ${sizeLabel(limit)}`;
    if (file.name.length > 256) message = '文件名过长，请缩短后上传。';
    if (purpose !== 'analysis' && !/\.(txt|md|csv|tsv|json|pdf)$/i.test(file.name)) message = '知识文档支持 TXT、Markdown、CSV、TSV、JSON 和 PDF。';
    return { file, progress: 0, state: message ? 'error' : 'pending', message } as UploadJob;
  })]);
  const start = async () => {
    if (busy) return;
    setBusy(true); controller.current = new AbortController();
    for (let index = 0; index < jobs.length; index++) {
      if (!alive.current || controller.current.signal.aborted) break;
      const job = jobs[index];
      if (job.state !== 'pending') continue;
      const update = (changes: Partial<UploadJob>) => { if (alive.current) setJobs(current => current.map((item, i) => i === index ? { ...item, ...changes } : item)); };
      update({ state: 'uploading' });
      try {
        const resource = await upload(job.file, purpose, progress => update({ progress }), controller.current.signal);
        if (alive.current) { update({ state: 'done', progress: 100 }); onUploaded(resource); }
      } catch (error) { update({ state: 'error', message: errorMessage(error) }); }
    }
    if (alive.current) setBusy(false);
  };
  return <Modal title={knowledge ? '上传我的文档' : '上传分析数据'} onClose={() => { if (!busy) onClose(); }}>
    <div className="modal-body">
      <p className="muted">文件保存在你的个人资源库中。{limit === null ? '本机测试未设置文件大小上限。' : `每个文件不超过 ${sizeLabel(limit)}。`}</p>
      {purpose !== 'analysis' && <p className="small muted">支持 JSON 和 PDF；扫描 PDF 使用本机中英文 OCR。这会显式登记为 Know-how 并准备 Selection Schema 索引。</p>}
      <input ref={picker} hidden type="file" multiple accept={purpose === 'analysis' ? undefined : '.txt,.md,.csv,.tsv,.json,.pdf'} onChange={event => { addFiles([...(event.target.files || [])]); event.target.value = ''; }} />
      <button className="dropzone" disabled={busy} onClick={() => picker.current?.click()} onDragOver={event => event.preventDefault()}
        onDrop={event => { event.preventDefault(); if (!busy) addFiles([...event.dataTransfer.files]); }}>
        <FileUp size={29} /><strong>选择文件，或拖到这里</strong><span>原始文件会完整保存</span>
      </button>
      <div className="upload-list" aria-live="polite">{jobs.map((job, index) => <div className="upload-item" key={`${job.file.name}-${index}`}>
        <div className="upload-name"><FileText size={18} /><span>{job.file.name}<small>{sizeLabel(job.file.size)}</small></span>
          {job.state === 'done' ? <Check size={18} className="green-text" /> : job.state === 'error' ? <AlertCircle size={18} className="amber-text" /> : job.state === 'uploading' ? <Spinner /> : null}
        </div>
        {job.state === 'uploading' && <progress value={job.progress} max="100" aria-label={`${job.file.name} 上传进度`} />}
        {job.message && <p className="inline-error">{job.message}</p>}
        {job.state === 'done' && <small className="green-text">已保存到个人资源库</small>}
      </div>)}</div>
      {busy && <p className="muted small">正在保存文件，请等待服务器确认。</p>}
      <div className="modal-actions"><button className="button" disabled={busy} onClick={onClose}>完成</button>
        <button className="button primary" disabled={busy || !jobs.some(job => job.state === 'pending')} onClick={start}>{busy ? <Spinner /> : <Upload size={16} />}开始上传</button></div>
    </div>
  </Modal>;
}
