"""Explicit operator-owned egress routing. No environment-proxy fallback."""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

OFFICIAL_R_HOSTS = {'cloud.r-project.org', 'cran.r-project.org', 'bioconductor.org',
                    'mghp.osn.xsede.org', 'bioconductor-packages.s3.amazonaws.com'}
DEFAULT_PACKAGE_HOSTS = {
    'pypi.org', 'files.pythonhosted.org', 'mirrors.tuna.tsinghua.edu.cn', 'pypi.tuna.tsinghua.edu.cn',
    'cloud.r-project.org', 'cran.r-project.org', 'bioconductor.org', 'bioconductor.posit.co',
    'bioconductor.riken.jp', 'mirrors.westlake.edu.cn', 'mghp.osn.xsede.org',
    'bioconductor-packages.s3.amazonaws.com',
}
CONDA_TOOL_HOSTS = {'github.com', 'release-assets.githubusercontent.com'}
DISCOVERY_HOSTS = {
    'eutils.ncbi.nlm.nih.gov', 'api.gdc.cancer.gov', 'registry.modelcontextprotocol.io',
    'www.bing.com', 'cn.bing.com',
}


def proxy_url(role):
    path = os.environ.get('BIOAGENT_EGRESS_CONFIG')
    if not path:
        return None  # Existing private/local development mode.
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    value = config['proxies'][role]  # Missing role fails closed.
    parsed = urlsplit(value)
    if parsed.scheme != 'http' or not parsed.hostname or not parsed.port or not parsed.username or not parsed.password:
        raise ValueError('Configure an authenticated internal egress proxy')
    return value


def client_options(role):
    value = proxy_url(role)
    return {'proxy': value} if value else {}


def model_clients():
    if not proxy_url('llm'):
        return {}
    from openai import DefaultHttpxClient, DefaultAsyncHttpxClient
    options = client_options('llm')
    return {'http_client': DefaultHttpxClient(**options, trust_env=False, timeout=None),
            'http_async_client': DefaultAsyncHttpxClient(**options, trust_env=False, timeout=None)}
