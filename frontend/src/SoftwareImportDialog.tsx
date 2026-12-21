import { useEffect, useRef, useState } from 'react';
import { api, request, errorMessage } from './api';
import { Modal, Spinner } from './components';
import { sizeLabel } from './model';
import type { components } from './generated/api';

type ImportView = components['schemas']['DependencyImportView'];
type Ecosystem = components['schemas']['DependencyImportRequest']['ecosystem'];
const base = '/v1/software/imports';

export function useDependencyImports() {
  const [available, setAvailable] = useState(false);
  useEffect(() => {
    let active = true;
    void api.capabilities().then(value => {
      if (active) setAvailable(value.retrieval.managed_dependencies.local_imports === true);
    }).catch(() => {});
    return () => { active = false; };
  }, []);
  return available;
}

export default function SoftwareImportDialog({ onClose, onDone, initial = 'r' }: {
  onClose: () => void; onDone: () => void; initial?: Ecosystem;
}) {
  const [ecosystem, setEcosystem] = useState<Ecosystem>(initial);
  const [files, setFiles] = useState<File[]>([]);
  const [imports, setImports] = useState<ImportView[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [entrypoint, setEntrypoint] = useState('');
  const [schema, setSchema] = useState('{"type":"object","properties":{},"additionalProperties":false}');
  const controller = useRef<AbortController | null>(null);
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; controller.current?.abort(); }; }, []);
  useEffect(() => {
    if (!imports.some(item => item.status === 'preparing')) return;
    const timer = window.setInterval(() => {
      void Promise.all(imports.map(item => request<ImportView>(`${base}/${item.id}`))).then(values => {
        if (alive.current) setImports(values);
      }).catch(reason => { if (alive.current) setError(errorMessage(reason)); });
    }, 2000);
    return () => window.clearInterval(timer);
  }, [imports]);
  const update = (item: ImportView) => {
    if (alive.current) setImports(previous => [...previous.filter(old => old.id !== item.id), item]);
  };
  const upload = async () => {
    setBusy(true); setError('');
    controller.current = new AbortController();
    const signal = controller.current.signal;
    try {
      const session = await request<{ scope: string }>('/session');
      for (const file of files) {
        const key = `bioagent:package-upload:${session.scope}:${ecosystem}:${file.name}:${file.size}:${file.lastModified}`;
        const stored = localStorage.getItem(key);
        let item: ImportView | undefined;
        if (stored) {
          try { item = await request<ImportView>(`${base}/${encodeURIComponent(stored)}`, { signal }); }
          catch (reason) { if (signal.aborted) throw reason; }
        }
        if (!item) {
          item = await request<ImportView>(base, { method: 'POST', signal, body: JSON.stringify({
            filename: file.name, total_bytes: file.size, ecosystem,
            ...(ecosystem === 'tool' ? { entrypoint, input_schema: JSON.parse(schema) } : {}),
          }) });
          localStorage.setItem(key, item.id);
        }
        update(item);
        while (item.status === 'uploading' && item.received_bytes < file.size) {
          // Chunk size controls RAM use, not the allowed package size.
          const chunk = file.slice(item.received_bytes, item.received_bytes + 4 * 1024 * 1024);
          item = await request<ImportView>(`${base}/${item.id}/content?offset=${item.received_bytes}`, {
            method: 'PUT', body: chunk, signal, headers: { 'Content-Type': 'application/octet-stream' },
          });
          update(item);
        }
        if (item.status === 'uploading') {
          item = await request<ImportView>(`${base}/${item.id}/complete`, { method: 'POST', body: '{}', signal });
          update(item);
        }
      }
    } catch (reason) {
      if (alive.current) setError(signal.aborted ? '上传已暂停，已接收部分保留；重新选择同一文件即可续传。' : errorMessage(reason));
    } finally { if (alive.current) setBusy(false); }
  };
  const prepare = async () => {
    setBusy(true); setError('');
    try {
      const pending = imports.filter(value => ['uploaded', 'blocked'].includes(value.status));
      if (ecosystem !== 'tool' && pending.length > 1) {
        const ids = pending.map(value => value.id);
        update(await request<ImportView>(`${base}/${ids[0]}/prepare`, {
          method: 'POST', body: JSON.stringify({ confirmed: true, import_ids: ids.slice(1) }),
        }));
        for (const id of ids.slice(1)) update(await request<ImportView>(`${base}/${id}`));
      } else for (const item of pending) {
        update(await request<ImportView>(`${base}/${item.id}/prepare`, {
          method: 'POST', body: JSON.stringify({ confirmed: true }),
        }));
      }
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  };
  const preparing = imports.some(item => item.status === 'preparing');
  const ready = imports.length > 0 && imports.every(item => item.status === 'ready');
  return <Modal title="导入本地依赖或 Tool" onClose={onClose} wide><div className="modal-body">
    <p>已下载的包保存到个人缓存，与自动补包共用。先上传所需包及依赖，再确认安装；缺少依赖时会列出原因。</p>
    <label className="field">文件类型<select value={ecosystem} disabled={busy || preparing || imports.length > 0} onChange={event => setEcosystem(event.target.value as Ecosystem)}>
      <option value="r">R 包（.tar.gz / .zip）</option><option value="python">Python Wheel（.whl）</option><option value="tool">Python Tool（.py）</option>
    </select></label>
    {ecosystem === 'tool' && <><label className="field">入口函数<input value={entrypoint} onChange={event => setEntrypoint(event.target.value)} /></label>
      <label className="field">输入 JSON Schema<textarea value={schema} onChange={event => setSchema(event.target.value)} rows={4} /></label></>}
    <label className="field">选择安装包（可多选）<input type="file" multiple disabled={busy || preparing}
      accept={ecosystem === 'r' ? '.tar.gz,.tgz,.zip' : ecosystem === 'python' ? '.whl' : '.py'}
      onChange={event => setFiles(Array.from(event.target.files || []))} /></label>
    <p className="small muted">不设包文件大小上限。关闭窗口会暂停上传并保留已接收部分；已确认的安装继续运行，可重新选择原文件查看状态。</p>
    {error && <p className="notice danger" role="alert">{error}</p>}
    <div aria-live="polite">{imports.map(item => <div className="notice" key={item.id}><div>
      <strong>{item.filename}</strong><p>{sizeLabel(item.received_bytes)} / {sizeLabel(item.total_bytes)} · {
        ({ uploading: '上传中', uploaded: '已缓存，等待确认', preparing: '安装与验证中', ready: '已验证并登记', blocked: '需要补充依赖或重试' })[item.status]}</p>
      {item.status === 'uploading' && <progress max={item.total_bytes} value={item.received_bytes} aria-label={`${item.filename} 上传进度`} />}
      {item.progress?.message && <p>{item.progress.message}</p>}
      {item.error && <pre>{item.error}</pre>}
    </div></div>)}</div>
    <div className="decision-actions">
      <button className="button" disabled={!files.length || busy || preparing} onClick={() => void upload()}>{busy ? <Spinner /> : null}上传并缓存</button>
      {busy && <button className="button" onClick={() => controller.current?.abort()}>暂停上传</button>}
      <button className="button primary" disabled={busy || preparing || !imports.length || imports.some(item => item.status === 'uploading') || ready}
        onClick={() => void prepare()}>确认从本地缓存安装并验证</button>
      {ready && <button className="button primary" onClick={() => { onDone(); onClose(); }}>完成并刷新</button>}
    </div></div></Modal>;
}
