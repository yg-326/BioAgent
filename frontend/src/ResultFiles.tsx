import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight, Download, FileText, Image as ImageIcon, Search, Table2 } from 'lucide-react';
import { artifactBlob, download, errorMessage, request, runPath } from './api';
import { Markdown, Modal, Spinner } from './components';
import { sizeLabel } from './model';
import type { Artifact, ArtifactContent, RunResult } from './types';
import './result-files.css';

type FileKind = 'image' | 'table' | 'markdown' | 'json' | 'html' | 'pdf' | 'text' | 'binary';
function kindOf(file: Artifact): FileKind {
  const name = file.original.filename.toLowerCase(), mime = file.media_type;
  if (/\.(png|jpe?g|webp|gif|bmp|svg|tiff?)$/.test(name) || mime.startsWith('image/')) return 'image';
  if (/\.(csv|tsv|tab)$/.test(name) || ['text/csv', 'text/tab-separated-values'].includes(mime)) return 'table';
  if (/\.(html?|md|markdown|json|jsonl|ndjson|pdf)$/.test(name)) {
    if (/\.html?$/.test(name)) return 'html';
    if (/\.(md|markdown)$/.test(name)) return 'markdown';
    if (/\.pdf$/.test(name)) return 'pdf';
    return 'json';
  }
  if (mime === 'application/pdf') return 'pdf';
  if (mime === 'text/html') return 'html';
  if (mime === 'text/markdown') return 'markdown';
  if (mime === 'application/json') return 'json';
  if (mime.startsWith('text/') || /\.(txt|log|r|rmd|py|ya?ml|xml|bed|vcf|gmt)$/.test(name)) return 'text';
  return 'binary';
}
const kindLabels: Record<FileKind, string> = { image: '图片', table: '表格', markdown: 'Markdown', json: 'JSON', html: 'HTML 报告', pdf: 'PDF', text: '文本 / 代码', binary: '数据文件' };
const roleLabels: Record<string, string> = { result: '分析结果', report: '报告', log: '运行日志', raw: '原始回执', preview: '预览' };
function artifactPath(taskId: string, runId: string, artifact: Artifact) {
  return `${runPath(taskId, runId)}/artifacts/${encodeURIComponent(artifact.id)}`;
}
function externalLink(value: string) {
  if (!/^https?:\/\/\S+$/i.test(value)) return null;
  try { const url = new URL(value); return url.username || url.password ? null : url.href; } catch { return null; }
}
function currentFiles(result: RunResult | undefined, files: Artifact[]) {
  if (!result?.steps.length) return files;
  const executionIds = new Set(result.steps.flatMap(step => step.execution_ids));
  const latest = new Map<string, string>();
  result.executions.filter(record => executionIds.has(record.request.execution_id) && record.result.status === 'success').forEach(record => {
    (record.result.artifacts || []).forEach(file => { if (file.id) latest.set(JSON.stringify([record.request.step_id, file.title || file.original.filename]), file.id); });
  });
  const ids = new Set(latest.values());
  return files.filter(file => !file.execution_id || ids.has(file.id));
}

export function ArtifactPreview({ artifact, taskId, runId, artifacts, onClose, onOpen }: {
  artifact: Artifact; taskId: string; runId: string; artifacts: Artifact[]; onClose: () => void; onOpen: (file: Artifact) => void;
}) {
  const kind = kindOf(artifact), path = artifactPath(taskId, runId, artifact);
  const [offset, setOffset] = useState(0);
  const [pages, setPages] = useState<number[]>([]);
  const [content, setContent] = useState<ArtifactContent | null>(null);
  const [blobUrl, setBlobUrl] = useState('');
  const [busy, setBusy] = useState(false), [saving, setSaving] = useState(false), [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController(); let url = '';
    setContent(null); setBlobUrl(''); setError('');
    if (kind === 'binary') return () => controller.abort();
    // Unsupported browser image formats stay downloadable without pretending to render them.
    if (kind === 'image' && /\.tiff?$/i.test(artifact.original.filename)) {
      setError('此图片格式需要对应软件打开，请下载原文件。'); return () => controller.abort();
    }
    if ((kind === 'image' || kind === 'pdf') && artifact.original.size_bytes > 32 * 1024**2) {
      setError('文件较大，请下载原文件查看；网页未加载完整文件。'); return () => controller.abort();
    }
    setBusy(true);
    void (async () => {
      try {
        if (kind === 'image' || kind === 'pdf') {
          const blob = await artifactBlob(path, controller.signal);
          if (!controller.signal.aborted) { url = URL.createObjectURL(blob); setBlobUrl(url); }
        } else {
          const data = await request<ArtifactContent>(`${path}/content?offset=${offset}&limit=50`, { signal: controller.signal });
          if (!controller.signal.aborted) setContent(data);
        }
      } catch (failure) { if (!controller.signal.aborted) setError(errorMessage(failure)); }
      finally { if (!controller.signal.aborted) setBusy(false); }
    })();
    return () => { controller.abort(); if (url) URL.revokeObjectURL(url); };
  }, [artifact.id, artifact.original.filename, artifact.original.size_bytes, kind, path, offset, retry]);
  const save = async () => {
    setSaving(true);
    try { await download(path, artifact.original.filename); }
    catch (failure) { setError(errorMessage(failure)); } finally { setSaving(false); }
  };
  // Render original JSON text: parsing through JS numbers can round large identifiers.
  const text = content?.text || '';
  const html = '<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">' + text;
  return <Modal title={artifact.original.filename} onClose={onClose} wide>
    <div className="modal-body artifact-preview">
      <div className="file-preview-toolbar"><span>{kindLabels[kind]} · {sizeLabel(artifact.original.size_bytes)}</span>
        <button className="button small-button" disabled={saving} onClick={() => void save()}>{saving ? <Spinner /> : <Download size={16} />}下载原文件</button></div>
      {!!artifact.caption && <p className="small muted">{artifact.caption}</p>}
      {busy && <div className="file-loading" role="status"><Spinner />正在读取文件预览…</div>}
      {error && <div className="notice amber" role="alert"><span>{error}</span><button className="text-button" onClick={() => setRetry(value => value + 1)}>重新加载</button></div>}
      {kind === 'binary' && <div className="file-loading"><FileText size={30} /><p>此类数据需要对应软件读取，请下载原文件。RDS、压缩包等不会在浏览器中执行或解包。</p></div>}
      {!busy && blobUrl && kind === 'image' && <div className="file-image"><img src={blobUrl} alt={artifact.original.filename} onError={() => setError('浏览器无法解码此图片，请下载原文件核查。')} /></div>}
      {!busy && blobUrl && kind === 'pdf' && <><iframe className="file-document" src={blobUrl} title={`PDF 预览：${artifact.original.filename}`} sandbox="allow-same-origin" /><p className="small muted">若浏览器未显示 PDF，请使用上方下载按钮。</p></>}
      {!busy && content && <>
        {content.warnings.map((warning, index) => <p className="small amber-text" key={index}>{warning}</p>)}
        {content.kind === 'table' && <>
          <p className="small muted" role="status">{content.rows.length ? `数据行 ${content.offset + 1}–${content.offset + content.rows.length}` : '当前页没有数据行'} · {content.total_columns ?? content.columns.length} 列 · 按原文件顺序展示，预览不改变数值</p>
          {content.columns.length ? <div className="file-table-scroll" tabIndex={0} role="region" aria-label="表格数据，可横向滚动"><table className="file-data-table"><caption className="sr-only">{artifact.original.filename} 当前页</caption><thead><tr><th scope="col">行</th>{content.columns.map((name, index) => <th scope="col" key={index}>{name || `未命名列 ${index + 1}`}</th>)}</tr></thead>
            <tbody>{content.rows.map((row, rowIndex) => <tr key={rowIndex}><th scope="row">{content.offset + rowIndex + 1}</th>{row.map((value, columnIndex) => { const href = externalLink(value); return <td key={columnIndex}>{href ? <a href={href} target="_blank" rel="noopener noreferrer">{value}</a> : value}</td>; })}</tr>)}</tbody></table></div> : <p>此文件为空，没有可展示的表头。</p>}
          <div className="file-pagination"><button className="button small-button" disabled={!pages.length} onClick={() => { setOffset(pages[pages.length - 1]); setPages(value => value.slice(0, -1)); }}><ChevronLeft size={16} />上一页</button>
            <span>第 {pages.length + 1} 页</span><button className="button small-button" disabled={content.next_offset === null} onClick={() => { setPages(value => [...value, offset]); setOffset(content.next_offset!); }}>下一页<ChevronRight size={16} /></button></div>
        </>}
        {content.kind === 'markdown' && <Markdown text={text} artifacts={artifacts} onArtifact={onOpen} />}
        {content.kind === 'html' && (content.truncated ? <><p className="small amber-text">HTML 内容不完整，以下展示文本预览；完整报告请下载。</p><pre>{text}</pre></> : <><iframe className="file-document" title={`HTML 预览：${artifact.original.filename}`} sandbox="" srcDoc={html} /><p className="small muted">HTML 以静态方式预览，交互脚本与外部资源未加载。</p></>)}
        {['text', 'json'].includes(content.kind) && <pre className="file-text">{text || '文件为空。'}</pre>}
        {content.kind === 'unsupported' && <p>此格式请下载原文件查看。</p>}
      </>}
    </div>
  </Modal>;
}

function InlineFigure({ artifact, taskId, runId, onOpen }: {
  artifact: Artifact; taskId: string; runId: string; onOpen: () => void;
}) {
  const [url, setUrl] = useState(''), [error, setError] = useState('');
  const kind = kindOf(artifact), path = artifactPath(taskId, runId, artifact);
  useEffect(() => {
    const controller = new AbortController(); let blobUrl = '';
    setUrl(''); setError('');
    void artifactBlob(path, controller.signal).then(blob => {
      if (!controller.signal.aborted) { blobUrl = URL.createObjectURL(blob); setUrl(blobUrl); }
    }).catch(failure => { if (!controller.signal.aborted) setError(errorMessage(failure)); });
    return () => { controller.abort(); if (blobUrl) URL.revokeObjectURL(blobUrl); };
  }, [path]);
  return <figure className="review-figure">
    <figcaption><strong>{artifact.title || artifact.original.filename}</strong><button className="text-button" onClick={onOpen}>放大查看</button></figcaption>
    {!url && !error && <p role="status"><Spinner />正在加载图表…</p>}
    {error && <p className="inline-error" role="alert">图表加载失败：{error}。可通过下方文件列表重试或下载。</p>}
    {url && (kind === 'pdf' ? <iframe className="file-document" src={url} title={`图表：${artifact.original.filename}`} sandbox="allow-same-origin" />
      : <img src={url} alt={`图表：${artifact.original.filename}`} onError={() => setError('浏览器无法显示此图片')} />)}
    {!!artifact.caption && <p className="small muted">{artifact.caption}</p>}
  </figure>;
}

export default function ResultFiles({ taskId, runId, artifacts, result, compact = false, inlineFigures = false, children }: {
  taskId: string; runId: string; artifacts: Artifact[]; result?: RunResult; compact?: boolean; inlineFigures?: boolean;
  children?: (open: (artifact: Artifact) => void) => ReactNode;
}) {
  const [selected, setSelected] = useState<Artifact | null>(null), [filter, setFilter] = useState('outputs');
  const [query, setQuery] = useState(''), [history, setHistory] = useState(false), [page, setPage] = useState(0);
  const [saving, setSaving] = useState(''), [error, setError] = useState('');
  const current = useMemo(() => currentFiles(result, artifacts), [result, artifacts]);
  const visible = useMemo(() => (history ? artifacts : current).filter(file => {
    const kind = kindOf(file);
    const matches = filter === 'all' || (filter === 'outputs' && !['log', 'raw'].includes(file.role)) || (filter === 'images' && kind === 'image') || (filter === 'tables' && kind === 'table') || (filter === 'logs' && ['log', 'raw'].includes(file.role));
    return matches && `${file.original.filename} ${file.title || ''} ${file.caption || ''}`.toLowerCase().includes(query.toLowerCase());
  }), [artifacts, current, history, filter, query]);
  useEffect(() => setPage(0), [filter, query, history]);
  const lastPage = Math.max(0, Math.ceil(visible.length / 20) - 1), activePage = Math.min(page, lastPage);
  const save = async (artifact: Artifact) => {
    setSaving(artifact.id); setError('');
    try { await download(artifactPath(taskId, runId, artifact), artifact.original.filename); }
    catch (failure) { setError(errorMessage(failure)); } finally { setSaving(''); }
  };
  const figures = inlineFigures ? current.filter(file => ['image', 'pdf'].includes(kindOf(file)) && !['log', 'raw'].includes(file.role)
    && !/\.tiff?$/i.test(file.original.filename) && file.original.size_bytes <= 32 * 1024**2) : [];
  return <>{children?.(setSelected)}{!!figures.length && <section className="review-figures" aria-label="本次结果图表"><h4>结果图表</h4>
    {figures.map(file => <InlineFigure key={file.id} artifact={file} taskId={taskId} runId={runId} onOpen={() => setSelected(file)} />)}
  </section>}{!!artifacts.length && <section className={`result-files ${compact ? 'compact' : ''}`} aria-label="结果文件">
    <header><div><h3>结果文件</h3><p className="small muted">点击文件名查看，或下载完整原文件。</p></div><span className="badge">{visible.length} 个文件</span></header>
    <div className="file-filters"><label className="file-search"><Search size={16} /><input aria-label="搜索结果文件" placeholder="搜索文件" value={query} onChange={event => setQuery(event.target.value)} /></label>
      <select aria-label="结果文件类型" value={filter} onChange={event => setFilter(event.target.value)}><option value="outputs">分析结果与报告</option><option value="all">全部文件</option><option value="images">图片</option><option value="tables">表格</option><option value="logs">日志与回执</option></select></div>
    {current.length < artifacts.length && <label className="file-history small"><input type="checkbox" checked={history} onChange={event => setHistory(event.target.checked)} />包含历史执行文件</label>}
    {error && <p className="inline-error" role="alert">{error}</p>}
    <div className="file-catalog-scroll"><table className="file-catalog"><caption className="sr-only">结果文件列表</caption><thead><tr><th scope="col">文件</th><th scope="col">类型 / 大小</th><th scope="col">操作</th></tr></thead><tbody>
      {visible.slice(activePage * 20, (activePage + 1) * 20).map(file => { const kind = kindOf(file); return <tr key={file.id}>
        <td><div className="file-name">{kind === 'image' ? <ImageIcon size={18} /> : kind === 'table' ? <Table2 size={18} /> : <FileText size={18} />}<div><a href={`#file-${encodeURIComponent(file.id)}`} onClick={event => { event.preventDefault(); setSelected(file); }}>{file.original.filename}</a><small>{file.caption || file.title || roleLabels[file.role] || file.role}</small></div></div></td>
        <td><span>{kindLabels[kind]}</span><small>{sizeLabel(file.original.size_bytes)}</small></td>
        <td><button className="text-button" onClick={() => setSelected(file)} aria-label={`查看 ${file.original.filename}`}>查看</button><button className="text-button" disabled={!!saving} onClick={() => void save(file)} aria-label={`下载 ${file.original.filename}`}>{saving === file.id ? '下载中…' : '下载'}</button></td>
      </tr>; })}</tbody></table></div>
    {!visible.length && <p className="small muted">没有匹配的文件。可切换类型或查看历史文件。</p>}
    {lastPage > 0 && <div className="file-pagination"><button className="button small-button" disabled={activePage === 0} onClick={() => setPage(activePage - 1)}>上一页</button><span>{activePage + 1} / {lastPage + 1}</span><button className="button small-button" disabled={activePage >= lastPage} onClick={() => setPage(activePage + 1)}>下一页</button></div>}
  </section>}
    {selected && <ArtifactPreview key={selected.id} artifact={selected} taskId={taskId} runId={runId} artifacts={artifacts} onClose={() => setSelected(null)} onOpen={setSelected} />}
  </>;
}
