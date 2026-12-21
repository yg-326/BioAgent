import { useMemo, useRef, useState } from 'react';
import { ArrowUpRight, Database, Download, Eye, FileText, LockKeyhole, Plus, RefreshCw, Search, Trash2, X } from 'lucide-react';
import { api, ApiError, download, errorMessage, request } from './api';
import { Empty, IconButton, Modal, Spinner } from './components';
import { sizeLabel, timeLabel } from './model';
import type { Resource, Session } from './types';
import SoftwareImportDialog, { useDependencyImports } from './SoftwareImportDialog';
import ResourceEditor from './ResourceEditor';
import type { components } from './generated/api';

export default function Library({ knowledge, session, resources, loading, error, hasMore, onReload, onMore, onUpload, onChoose, onRemoved, notify }: {
  knowledge: boolean; session: Session | null; resources: Resource[]; loading: boolean; error: string; hasMore: boolean;
  onReload: () => void; onMore: () => void; onUpload: () => void; onChoose: (resource: Resource) => void;
  onRemoved: (resource: Resource) => void; notify: (text: string) => void;
}) {
  const [scope, setScope] = useState('mine');
  const [kind, setKind] = useState('data');
  const [search, setSearch] = useState('');
  const [format, setFormat] = useState('all');
  const [selectedId, setSelectedId] = useState('');
  const [preview, setPreview] = useState<{ title: string; text: string; truncated?: boolean;
    parsed?: boolean; format?: string; ocrUsed?: boolean } | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [downloadBusy, setDownloadBusy] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const [editingResource, setEditingResource] = useState<Resource | null>(null);
  const [removeTarget, setRemoveTarget] = useState<Resource | null>(null);
  const [removeBusy, setRemoveBusy] = useState(false);
  const [removeError, setRemoveError] = useState('');
  const [externalGrants, setExternalGrants] = useState<components['schemas']['ExternalGrantView'][] | null>(null);
  const [externalBusy, setExternalBusy] = useState(false);
  const removeFlight = useRef(false);
  const importsAvailable = useDependencyImports();
  const selected = resources.find(resource => resource.id === selectedId);
  const filtered = useMemo(() => resources.filter(resource => {
    const def = resource.definition;
    if (scope === 'mine' ? resource.owner_id !== session?.user.id : resource.owner_id !== '@system') return false;
    if (knowledge ? def.kind !== 'data' || !def.know_how_schema : def.kind !== kind) return false;
    if (!knowledge && def.kind === 'data' && def.purpose === 'knowledge') return false;
    if (format !== 'all' && def.format !== format) return false;
    return `${def.name} ${def.description} ${def.artifact?.filename || ''}`.toLocaleLowerCase().includes(search.toLocaleLowerCase());
  }), [resources, scope, kind, knowledge, search, format, session]);
  const formats = [...new Set(resources.map(resource => resource.definition.format).filter(Boolean))] as string[];
  const readExternalGrants = async () => {
    setExternalBusy(true);
    try { setExternalGrants(await request<components['schemas']['ExternalGrantView'][]>('/v1/external-grants')); }
    catch (error) { notify(errorMessage(error)); }
    finally { setExternalBusy(false); }
  };
  const revokeExternalGrant = async (id: string) => {
    setExternalBusy(true);
    try {
      await request(`/v1/external-grants/${encodeURIComponent(id)}`, { method: 'DELETE' });
      setExternalGrants(previous => previous?.filter(grant => grant.id !== id) ?? null);
      notify('已撤销外部访问授权。');
    } catch (error) { notify(errorMessage(error)); }
    finally { setExternalBusy(false); }
  };
  const openPreview = async () => {
    if (!selected) return;
    setPreviewBusy(true);
    try {
      const data = await api.preview(selected);
      setPreview({ title: selected.definition.name, text: data.preview ?? '当前格式暂不支持文本预览，请下载原文件查看。',
        truncated: data.truncated, parsed: data.parsed, format: data.format, ocrUsed: data.ocr_used });
    } catch (error) { notify(errorMessage(error)); }
    finally { setPreviewBusy(false); }
  };
  const getFile = async () => {
    if (!selected) return;
    setDownloadBusy(true);
    try { await download(`/v1/resources/${encodeURIComponent(selected.id)}/content?revision=${selected.revision}`, selected.definition.artifact?.filename || selected.definition.name); }
    catch (error) { notify(errorMessage(error)); } finally { setDownloadBusy(false); }
  };
  const removeResource = async () => {
    if (!removeTarget || removeFlight.current || removeTarget.owner_id !== session?.user.id || removeTarget.owner_id === '@system') return;
    const target = removeTarget;
    removeFlight.current = true; setRemoveBusy(true); setRemoveError('');
    try {
      await api.removeResource(target);
      onRemoved(target);
      setSelectedId(''); setRemoveTarget(null);
      notify('资源已移除，原文件和历史记录保留。');
    } catch (error) {
      setRemoveError(error instanceof ApiError && error.status === 409
        ? '资源版本已发生变化，本次未移除。请刷新资源列表，核对后重新确认。' : errorMessage(error));
    } finally { removeFlight.current = false; setRemoveBusy(false); }
  };
  return <div className={`library-page ${selected ? 'with-details' : ''}`}>
    <section className="library-main">
      {importOpen && <SoftwareImportDialog onClose={() => setImportOpen(false)} onDone={onReload} />}
      <div className="page-heading"><div><span className="eyebrow">{knowledge ? 'RESEARCH KNOWLEDGE' : 'RESEARCH RESOURCES'}</span>
        <h1>{knowledge ? '知识库' : '资源库'}</h1><p>{knowledge ? '管理研究参考资料，查看来源与版本。' : '管理分析数据与研究工具，为下一项任务做好准备。'}</p></div>
        <div className="decision-actions">{!knowledge && <button className="button" disabled={!session || externalBusy} onClick={() => void readExternalGrants()}>外部授权</button>}
        {!knowledge && importsAvailable && <button className="button" disabled={!session} onClick={() => setImportOpen(true)}>导入依赖 / Tool</button>}
        <button className="button primary" disabled={!session} onClick={onUpload}><Plus size={17} />{knowledge ? '上传我的文档' : '上传数据'}</button></div>
      </div>
      <div className="tabs source-tabs"><button className={scope === 'mine' ? 'active' : ''} onClick={() => { setScope('mine'); setSelectedId(''); }}>{knowledge ? '我的文档' : '我的资源'}</button>
        <button className={scope === 'system' ? 'active' : ''} onClick={() => { setScope('system'); setSelectedId(''); }}>{knowledge ? '平台知识' : '平台公共'}</button></div>
      {!knowledge && <div className="tabs category-tabs">{[['data', '数据'], ['tool', '工具'], ['mcp_service', 'MCP'], ['software', '软件'], ['skill', 'Skill']].map(([value, label]) =>
        <button key={value} className={kind === value ? 'active' : ''} onClick={() => { setKind(value); setSelectedId(''); }}>{label}</button>)}</div>}
      {knowledge && scope === 'system' && <p className="library-hint">平台维护的参考资料可在任务中选用，来源与修订保持可追溯。</p>}
      <div className="library-toolbar"><label className="search"><Search size={17} /><input aria-label="搜索资源" placeholder="搜索已加载资源的名称或说明" value={search} onChange={event => setSearch(event.target.value)} /></label>
        <select aria-label="筛选文件格式" value={format} onChange={event => setFormat(event.target.value)}><option value="all">全部格式</option>{formats.map(value => <option key={value} value={value}>{value.toUpperCase()}</option>)}</select>
        <IconButton label="刷新资源" onClick={onReload} disabled={loading}><RefreshCw size={18} className={loading ? 'spin' : ''} /></IconButton></div>
      {error && <div className="notice danger" role="alert">{error}<button className="text-button" onClick={onReload}>重试</button></div>}
      <div className="resource-table-wrap" aria-busy={loading}>
        <table className="resource-table"><thead><tr><th>名称</th><th>格式</th><th>大小</th><th>更新时间</th><th><span className="sr-only">操作</span></th></tr></thead>
          <tbody>{filtered.map(resource => <tr key={resource.id} className={selectedId === resource.id ? 'selected' : ''}>
            <td><button className="resource-name" onClick={() => setSelectedId(resource.id)}><FileText size={24} strokeWidth={1.3} /><span><strong>{resource.definition.artifact?.filename || resource.definition.name}</strong><small>{resource.definition.description}</small></span></button></td>
            <td className="mono">{resource.definition.format?.toUpperCase() || resource.definition.kind}</td><td className="mono">{sizeLabel(resource.definition.artifact?.size_bytes)}</td><td>{timeLabel(resource.updated_at, true)}</td>
            <td><IconButton label={`查看 ${resource.definition.name}`} onClick={() => setSelectedId(resource.id)}><ArrowUpRight size={17} /></IconButton></td>
          </tr>)}</tbody></table>
        {!filtered.length && (loading ? <div className="loading-row"><Spinner />正在读取资源…</div> : <Empty title={search || format !== 'all' ? '没有找到匹配资源' : scope === 'mine' ? knowledge ? '还没有参考文档' : '还没有个人资源' : '暂无平台资源'}>
          {search || format !== 'all' ? <button className="text-button" onClick={() => { setSearch(''); setFormat('all'); }}>清除筛选</button> : scope === 'mine' ? '上传文件后，可以在这里预览和选用。' : '平台启用的资源会显示在这里。'}</Empty>)}
        <div className="table-footer"><span>当前显示 {filtered.length} 项 · 已加载 {resources.length} 项</span>{hasMore && <button className="button small-button" onClick={onMore} disabled={loading}>加载更多</button>}</div>
      </div>
      <div className="library-footnote"><Database size={17} /><span>资源修订与任务记录保留关联，选用资源会先进入任务草稿。</span></div>
    </section>
    {selected && <aside className="details-panel library-details"><div className="details-heading"><h2>{knowledge ? '文档详情' : '资源详情'}</h2><IconButton label="关闭资源详情" onClick={() => setSelectedId('')}><X size={19} /></IconButton></div>
      <span className={`badge ${selected.owner_id === '@system' ? 'cyan' : ''}`}>{selected.owner_id === '@system' ? '平台公共 · 只读' : '个人资源'}</span>
      <h3 className="file-title">{selected.definition.name}</h3>
      <dl className="metadata"><div><dt>类型</dt><dd>{selected.definition.kind === 'data' ? knowledge ? '知识文档' : '分析数据' : selected.definition.kind}</dd></div>
        <div><dt>格式</dt><dd>{selected.definition.format?.toUpperCase() || '—'}</dd></div><div><dt>大小</dt><dd>{sizeLabel(selected.definition.artifact?.size_bytes)}</dd></div>
        <div><dt>当前修订</dt><dd className="mono">r{selected.revision}</dd></div><div><dt>可见范围</dt><dd>{selected.owner_id === '@system' ? '平台公共' : '仅本人'}</dd></div></dl>
      <section className="detail-section"><h3>资源说明</h3><p>{selected.definition.description}</p></section>
      {selected.definition.purpose === 'knowledge' && <p className="small muted">知识资料由后端根据任务自动筛选，筛选后再确认，无需在这里预先指定。</p>}
      {selected.definition.kind === 'mcp_service' && <p className="small muted">在工具分类中选择由此服务提供的工具。</p>}
      <div className="detail-actions">{selected.owner_id === session?.user.id && selected.owner_id !== '@system' && <button className="button" onClick={() => setEditingResource(selected)}>编辑资源修订</button>}{selected.definition.purpose !== 'knowledge' && selected.definition.kind !== 'mcp_service' && <button className="button primary" onClick={() => onChoose(selected)}><ArrowUpRight size={17} />加入当前对话</button>}
        {selected.definition.kind === 'data' && <button className="button" onClick={openPreview} disabled={previewBusy}>{previewBusy ? <Spinner /> : <Eye size={17} />}{previewBusy ? '正在解析预览…' : '预览内容'}</button>}
        {selected.definition.artifact && <button className="button" onClick={getFile} disabled={downloadBusy}>{downloadBusy ? <Spinner /> : <Download size={17} />}下载原文件</button>}
        {selected.owner_id === session?.user.id && selected.owner_id !== '@system' && selected.enabled && <button className="button danger-button" onClick={() => { setRemoveTarget(selected); setRemoveError(''); }}><Trash2 size={17} />移除资源</button>}</div>
      <p className="small muted">加入草稿后，提交前可查看本次分析的完整资源范围。</p><div className="panel-footer"><LockKeyhole size={15} />{selected.owner_id === '@system' ? '平台维护' : '个人空间'}</div>
    </aside>}
    {editingResource && <ResourceEditor key={`${editingResource.id}:${editingResource.revision}`} resource={editingResource} onClose={() => setEditingResource(null)} onSaved={() => { onReload(); setSelectedId(''); notify('资源新修订已保存。'); }} />}
    {externalGrants && <Modal title="外部访问授权" onClose={() => { if (!externalBusy) setExternalGrants(null); }} wide><div className="modal-body">
      {!externalGrants.length && <p>当前没有有效的外部访问授权。</p>}
      {externalGrants.map(grant => <section key={grant.id} className="detail-section"><h3>{grant.use.candidate.name}</h3>
        <p className="small mono">{grant.use.candidate.url}</p><p className="small">{grant.task_id ? '仅本任务' : '可跨任务复用'} · {grant.use.operations.join('、')}</p>
        <button className="button danger-button" disabled={externalBusy} onClick={() => void revokeExternalGrant(grant.id)}>撤销授权</button></section>)}
    </div></Modal>}
    {preview && <Modal title={preview.title} onClose={() => setPreview(null)} wide><div className="modal-body">
      {preview.parsed && <p className="small muted">{preview.format === 'pdf' ? preview.ocrUsed ? '已使用本机 OCR，请对照原页核对识别文字。' : '已提取 PDF 文字，保留原始页码。' : '已按 JSON 记录解析，保留字段和来源路径。'}</p>}
      <pre className="file-preview">{preview.text}</pre>{preview.truncated && <p className="muted small">仅展示前 2,000 个字符，完整内容请下载原文件。</p>}</div></Modal>}
    {removeTarget && <Modal title="移除资源" onClose={() => { if (!removeBusy) setRemoveTarget(null); }}><div className="modal-body">
      <p>确认移除“{removeTarget.definition.artifact?.filename || removeTarget.definition.name}”（r{removeTarget.revision}）？</p>
      <p>移除后将停用这条资源登记，不再出现在可用资源列表中，并从本窗口尚未提交的任务草稿中取消选择。原文件、历史版本和任务记录保留。</p>
      <p className="small muted">同名的其他资源不会一起移除。已提交任务的资源引用不会自动替换。</p>
      {removeTarget.definition.kind === 'software' && <p className="small muted">软件资源仅移除登记，不卸载已安装的软件包。</p>}
      {removeTarget.definition.kind === 'mcp_service' && <p className="notice amber">停用 MCP 服务会同时停用该服务关联的工具。</p>}
      {removeError && <div className="notice danger" role="alert"><span>{removeError}</span><button className="text-button" disabled={removeBusy} onClick={() => { setRemoveTarget(null); onReload(); }}>刷新资源列表</button></div>}
      <div className="modal-actions"><button className="button" disabled={removeBusy} onClick={() => setRemoveTarget(null)}>取消</button>
        <button className="button danger-button" disabled={removeBusy} onClick={() => void removeResource()}>{removeBusy ? <Spinner /> : <Trash2 size={16} />}{removeBusy ? '正在移除…' : '确认移除资源'}</button></div>
    </div></Modal>}
  </div>;
}
