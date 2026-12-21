import type { components } from './generated/api';
type Spec = components['schemas']['EnvironmentSpec'];
type Policy = components['schemas']['SourcePolicy'];
export type ConfirmedEnvironment = { language: '' | 'python' | 'r'; version: string; packages: string };
type Catalog = { environment_mode?: string; source_policies?: Policy[]; default_policy_digest?: string };

export async function confirmedEnvironment(input: ConfirmedEnvironment | undefined, environment: unknown): Promise<Spec | undefined> {
  if (input === undefined || (input.language === '' && input.version.trim() === '' && input.packages.trim() === '')) return undefined;
  const catalog = environment as Catalog | null;
  if (catalog?.environment_mode !== 'environment-spec/v1' || !catalog.default_policy_digest) throw new Error('当前服务未启用正式环境约束。');
  if (input.language === '') throw new Error('请确认这些版本要求适用的 Python 或 R 语言。');
  const policies = catalog.source_policies ?? [];
  const eligible = policies.filter(p => (p.allowed_channels ?? []).some(c => input.language === 'r' ? ['CRAN', 'Bioconductor'].includes(c) : c === 'pypi'));
  const policy = eligible.length === 1 ? eligible[0] : eligible.length === 0 && policies.length === 1 ? policies[0] : undefined;
  if (policy === undefined) throw new Error('环境来源尚不能确定，请在方案确认时补充。');
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(JSON.stringify(input)));
  const source_digest = Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, '0')).join('');
  const origin = { kind: 'user' as const, reference: 'website-structured-environment-confirmation', source_digest };
  const version = input.version.trim();
  const requirements = input.packages.split(/\r?\n/).map(line => line.trim()).filter(line => line !== '').map(line => {
    const match = /^([A-Za-z][A-Za-z0-9_.-]*)(?:\s*==\s*([^\s=]+))?$/.exec(line);
    if (!match) throw new Error('软件包每行填写包名或 包名==版本，不填写安装命令。');
    return { ecosystem: input.language as 'python' | 'r', name: match[1], origin, strength: 'hard' as const,
      constraint: { terms: match[2] === undefined ? [] : [{ op: '==' as const, version: match[2] }] } };
  });
  return { source_policy: policy, default_policy_digest: catalog.default_policy_digest,
    runtimes: [{ language: input.language, origin, constraint: { terms: version === '' ? [] : [{ op: '==', version }] } }], requirements };
}
