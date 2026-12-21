import { useEffect, useRef, useState } from 'react';
import { ApiError, errorMessage, request, resourceText } from './api';
import { Modal, Spinner } from './components';
import type { Resource } from './types';

export default function ResourceEditor({ resource, onClose, onSaved }: { resource: Resource; onClose: () => void; onSaved: () => void }) {
  const def = resource.definition;
  const binding = def.binding as { backend?: string; artifact?: { filename?: string }; entrypoint?: string } | undefined;
  const knowHow = !!def.know_how_schema;
  const textual = ['txt', 'md', 'json', 'csv', 'tsv', 'yaml', 'yml', 'xml', 'html'].includes(def.format || '');
  const [mode, setMode] = useState('metadata');
  const [description, setDescription] = useState(def.description);
  const [version, setVersion] = useState(def.version);
  const [enabled, setEnabled] = useState(resource.enabled);
  const [content, setContent] = useState('');
  const [original, setOriginal] = useState('');
  const [schema, setSchema] = useState(JSON.stringify(def.input_schema || {}, null, 2));
  const [outputSchema, setOutputSchema] = useState(JSON.stringify(def.output_schema ?? null, null, 2));
  const [manifest, setManifest] = useState<Record<string, unknown>>({});
  const [knowSchemas, setKnowSchemas] = useState('[]');
  const [knowMetadata, setKnowMetadata] = useState('{}');
  const [annotations, setAnnotations] = useState('');
  const [definition, setDefinition] = useState(JSON.stringify(def, null, 2));
  const [replaceDefinition, setReplaceDefinition] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loaded, setLoaded] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const contents = useRef<Record<string, { content: string; original: string; manifest: Record<string, unknown>; knowSchemas: string; knowMetadata: string; annotations: string }>>({});
  const switchMode = (next: string) => {
    if (loaded === mode) contents.current[mode] = { content, original, manifest, knowSchemas, knowMetadata, annotations };
    setMode(next);
  };
  useEffect(() => {
    if (mode === 'metadata') return;
    const saved = contents.current[mode];
    if (saved) {
      setContent(saved.content); setOriginal(saved.original); setManifest(saved.manifest); setKnowSchemas(saved.knowSchemas);
      setKnowMetadata(saved.knowMetadata); setAnnotations(saved.annotations); setLoaded(mode); setLoading(false);
      return;
    }
    let active = true;
    setLoading(true); setError(''); setLoaded('');
    const load = async () => {
      const text = await resourceText(resource.id, resource.revision);
      let metadata: Record<string, unknown> = {};
      if (mode === 'knowhow') {
        const response = await request<{ manifest: Record<string, unknown> }>(`/v1/know-how/${encodeURIComponent(resource.id)}?revision=${resource.revision}`);
        metadata = response.manifest;
      }
      if (active) { setContent(text); setOriginal(text); setManifest(metadata); setKnowSchemas(JSON.stringify(metadata.schemas || [], null, 2)); setKnowMetadata(JSON.stringify(metadata.metadata || {}, null, 2)); setAnnotations(String(metadata.annotations || '')); setLoaded(mode); }
    };
    void load().catch(e => { if (active) setError(errorMessage(e)); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [mode, resource.id, resource.revision]);
  const save = async () => {
    setError(''); setBusy(true);
    const id = encodeURIComponent(resource.id), revision = `?expected_revision=${resource.revision}`;
    try {
      const common = { name: def.name, description, version, source: def.source, conflict_key: def.conflict_key ?? null };
      let path: string, method: string, body: Record<string, unknown>;
      if (mode === 'metadata') {
        path = `/v1/resources/${id}`; method = 'PATCH';
        body = { description, version, enabled, ...(replaceDefinition ? { definition: JSON.parse(definition) } : {}) };
      } else if (mode === 'source') {
        path = `/v1/tools/${id}/source`; method = 'PUT';
        body = { ...common, entrypoint: binding?.entrypoint, source_code: content, input_schema: JSON.parse(schema), output_schema: JSON.parse(outputSchema) };
      } else if (mode === 'knowhow') {
        path = `/v1/know-how/${id}`; method = 'PUT';
        body = { name: def.name, description, content, schemas: JSON.parse(knowSchemas),
          metadata: JSON.parse(knowMetadata), annotations, source: manifest.source };
      } else {
        path = `/v1/data/${id}/content`; method = 'PUT';
        body = { ...common, filename: def.artifact?.filename || def.name, content, format: def.format, purpose: def.purpose || 'analysis', encoding: 'utf-8' };
      }
      await request(path + revision, { method, body: JSON.stringify(body) });
      onSaved(); onClose();
    } catch (e) { setError(e instanceof ApiError && e.status === 409 ? '资源已有新修订。当前草稿已保留，请刷新并核对新版本后重新编辑。' : errorMessage(e)); }
    finally { setBusy(false); }
  };
  return <Modal title={`修订资源 · ${def.name} · r${resource.revision}`} onClose={() => { if (!busy) onClose(); }} wide><div className="modal-body">
    <p>保存会创建资源新修订；已提交任务仍引用原版本。请在新任务中核对并选择新修订。</p>
    <label className="field">修订内容<select aria-label="修订内容" disabled={busy} value={mode} onChange={e => switchMode(e.target.value)}>
      <option value="metadata">资源定义与说明</option>
      {def.kind === 'tool' && binding?.backend === 'python' && binding.artifact && <option value="source">Python Tool 源码与 Schema</option>}
      {def.kind === 'data' && !knowHow && textual && <option value="content">文本内容</option>}
      {knowHow && <option value="knowhow">Know-how 正文</option>}
    </select></label>
    <label className="field">资源说明<textarea aria-label="资源说明" disabled={busy} value={description} onChange={e => setDescription(e.target.value)} /></label>
    {mode !== 'knowhow' && <label className="field">版本<input disabled={busy} value={version} onChange={e => setVersion(e.target.value)} /></label>}
    {mode === 'metadata' ? <><label><input type="checkbox" disabled={busy} checked={enabled} onChange={e => setEnabled(e.target.checked)} />启用资源</label>
      <details><summary>高级资源定义</summary><label><input type="checkbox" disabled={busy} checked={replaceDefinition} onChange={e => setReplaceDefinition(e.target.checked)} />同时提交完整定义修订</label>
        <textarea className="json-editor" aria-label="资源定义 JSON" disabled={busy} rows={12} value={definition} onChange={e => setDefinition(e.target.value)} /></details></>
      : loading ? <Spinner /> : <><label className="field">修正内容<textarea aria-label="资源修正内容" spellCheck={false} disabled={busy || loaded !== mode} rows={14} value={content} onChange={e => setContent(e.target.value)} /></label>
        <details><summary>查看原内容</summary><pre className="code-block">{original}</pre></details>
        {mode === 'source' && <><label className="field">输入 Schema<textarea aria-label="输入 Schema" disabled={busy} value={schema} onChange={e => setSchema(e.target.value)} rows={5} /></label><label className="field">输出 Schema<textarea aria-label="输出 Schema" disabled={busy} value={outputSchema} onChange={e => setOutputSchema(e.target.value)} rows={5} /></label></>}
        {mode === 'knowhow' && <><label className="field">Know-how Schemas（JSON）<textarea aria-label="Know-how Schemas" rows={6} disabled={busy} value={knowSchemas} onChange={e => setKnowSchemas(e.target.value)} /></label>
          <label className="field">元数据（JSON）<textarea aria-label="元数据" disabled={busy} value={knowMetadata} onChange={e => setKnowMetadata(e.target.value)} /></label>
          <label className="field">注释<textarea aria-label="注释" disabled={busy} value={annotations} onChange={e => setAnnotations(e.target.value)} /></label></>}
      </>}
    {error && <p className="inline-error" role="alert">{error}</p>}
    <div className="decision-actions"><button className="button" disabled={busy} onClick={onClose}>取消</button><button className="button primary" disabled={busy || loading || !description.trim() || (mode !== 'metadata' && loaded !== mode)} onClick={() => void save()}>{busy ? '正在保存…' : '保存资源新修订'}</button></div>
  </div></Modal>;
}
