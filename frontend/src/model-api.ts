export interface ModelConfiguration {
  configured: boolean;
  revision: number;
  provider: string;
  base_url: string;
  models: { main: string; auxiliary: string };
  checked_at: string | null;
  checks: Record<'main' | 'auxiliary', { ok: boolean; code: string }> | null;
}

export const modelMessages: Record<string, string> = {
  model_context_exceeded: '输入超过模型自身的上下文容量。请减少采用的资料后重新提交；原文没有被截断。',
  model_configuration_changed: '模型配置已在其他页面更新，请重新读取后再操作。',
  model_api_not_configured: '请先在账号设置中保存自己的模型 API。',
  model_credentials_unavailable: '已保存的密钥暂时无法读取，请检查服务配置或重新保存密钥。',
  model_client_unavailable: '模型客户端尚未就绪，请检查服务依赖。',
  model_configuration_unavailable: '当前环境没有账号模型配置服务。',
  api_key_rejected: '密钥未通过认证，请检查后替换。',
  model_balance_required: '服务商账户余额不足，请到服务商账户处理。',
  model_access_denied: '此密钥没有访问该模型的权限。',
  model_unavailable: '服务商未提供此模型，请核对模型配置。',
  model_rate_limited: '服务商限制了请求频率，请稍后重试。',
  model_timeout: '模型响应超时，请稍后检查连接。',
  model_connection_failed: '暂时无法连接模型服务，请检查本机网络。',
  model_provider_error: '模型服务未完成请求，请稍后重试。',
};
