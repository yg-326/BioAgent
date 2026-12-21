"""Compile existing operator target settings into a single authenticated Squid policy.

No network access, image pulls, service restarts, or credential rotation.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
from urllib.parse import urlsplit


def render(root, values):
    root = Path(root)
    config = root / 'config' / 'egress'
    config.mkdir(mode=0o700, exist_ok=True)
    secret = root / 'secrets' / 'egress-auth.json'
    if secret.exists():
        passwords = json.loads(secret.read_text())
        missing_roles = {'discovery', 'mcp_dynamic'} - passwords.keys()
        if missing_roles:
            passwords.update({role: secrets.token_hex(32) for role in missing_roles})
            temporary = secret.with_name(f'.{secret.name}.{secrets.token_hex(8)}')
            try:
                descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
                    json.dump(passwords, stream)
                temporary.replace(secret)
            finally:
                temporary.unlink(missing_ok=True)
    else:
        passwords = {role: secrets.token_hex(32) for role in ('mcp', 'llm', 'packages', 'discovery', 'mcp_dynamic')}
        with secret.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(passwords))
        secret.chmod(0o600)
    # Share the actual PackageMaterials origin policy rather than another source list.
    from network_egress import CONDA_TOOL_HOSTS, DEFAULT_PACKAGE_HOSTS, DISCOVERY_HOSTS, OFFICIAL_R_HOSTS
    execution_path = values.get('BIOAGENT_EXECUTION_CONFIG')
    execution = json.loads(Path(execution_path).read_text()) if execution_path else {}
    policy = execution.get('environment_manager', {}).get('policy', {})
    packages = set(DEFAULT_PACKAGE_HOSTS)
    if policy.get('r_official_sources_only'):
        packages = OFFICIAL_R_HOSTS | {'pypi.org', 'files.pythonhosted.org', 'mirrors.tuna.tsinghua.edu.cn'}
    for key in ('python_repository', 'python_fallback_repositories', 'cran_repository',
                'cran_fallback_repositories', 'bioconductor_mirrors'):
        sources = policy.get(key, [])
        for source in ([sources] if isinstance(sources, str) else sources):
            packages.add(urlsplit(source).hostname)
    environment_file = root / 'config/environments.json'
    if environment_file.is_file():
        options = json.loads(environment_file.read_text()).get('environment_manager') or {}
        for source_policy in options.get('source_policies', []):
            packages.update(source_policy.get('allowed_hosts', []))
            if {'conda-forge', 'bioconda'} & set(source_policy.get('allowed_channels', [])):
                packages.update(CONDA_TOOL_HOSTS)
    domains = {
        'mcp': values.get('BIOAGENT_MCP_HOSTS', 'localhost,127.0.0.1,::1').split(','),
        'llm': values.get('BIOAGENT_EGRESS_LLM_HOSTS', 'api.deepseek.com').split(','),
        'packages': sorted(packages | set(filter(None,
            values.get('BIOAGENT_EGRESS_PACKAGE_HOSTS', '').split(',')))),
        'discovery': sorted(DISCOVERY_HOSTS | ({'api.search.brave.com'}
            if values.get('BIOAGENT_ENABLE_BRAVE_DISCOVERY') == '1' else set())),
    }
    ports = {}
    for role in domains:
        ports[role] = [int(v.strip()) for v in values.get(
            'BIOAGENT_EGRESS_' + role.upper() + '_PORTS', '443').split(',') if v.strip()]
        if not ports[role] or any(not 1 <= v <= 65535 for v in ports[role]):
            raise ValueError('Configure explicit TLS destination ports')
    lines = ['http_port 3128', 'visible_hostname bioagent-egress', 'pid_filename none',
             'cache deny all', 'cache_mem 8 MB', 'maximum_object_size 0 KB',
             'access_log stdio:/dev/stdout', 'cache_log /dev/stderr', 'cache_store_log none',
             'logfile_rotate 0', 'coredump_dir /tmp', 'forwarded_for delete',
             'via off', 'pinger_enable off', 'forward_max_tries 25', 'connect_retries 0', 'retry_on_error off',
             'happy_eyeballs_connect_timeout 50 milliseconds',
             'connect_timeout 30 seconds', 'request_timeout 60 seconds',
             'auth_param basic program /usr/lib/squid/basic_ncsa_auth /etc/bioagent-egress/passwords',
             'auth_param basic realm bioagent-egress', 'auth_param basic credentialsttl 1 minute',
             'acl CONNECT method CONNECT', 'acl TLS_ports port ' + ' '.join(
                 str(v) for v in sorted({80, *{port for role in ports.values() for port in role}})),
             # Allow globally routable addresses only, including mapped IPv6 exclusions.
             # Squid normalizes ::/96 and ::ffff:0:0/96 to all IPv4; including
             # them here would deny every legitimate IPv4 target. Mapped private
             # addresses are checked by the corresponding IPv4 deny entries.
             'acl forbidden dst 0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 127.0.0.0/8 169.254.0.0/16 172.16.0.0/12 192.0.0.0/24 192.0.2.0/24 192.168.0.0/16 198.18.0.0/15 198.51.100.0/24 203.0.113.0/24 224.0.0.0/3 64:ff9b::/96 64:ff9b:1::/48 100::/64 2001::/23 2001:db8::/32 2002::/16 3fff::/20 fc00::/7 fe80::/10 ff00::/8',
             'http_access deny !TLS_ports',
             'acl public_address dst 0.0.0.1-255.255.255.255 2000::/3',
             'http_access deny !public_address', 'http_access deny forbidden']
    dynamic_subnet = ipaddress.ip_network(values.get('BIOAGENT_PUBLIC_FETCH_DYNAMIC_SUBNET', '172.30.88.0/24'))
    legacy_subnet = ipaddress.ip_network(values.get('BIOAGENT_PUBLIC_FETCH_SUBNET','172.30.87.0/24'))
    if dynamic_subnet.version != 4 or not dynamic_subnet.is_private or dynamic_subnet.overlaps(legacy_subnet):
        raise ValueError('Configure distinct private public-fetch subnets')
    lease_root = root / 'execution' / 'public-egress'
    lease_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    shutil.copyfile(Path(__file__).with_name('egress') / 'public-acl.sh', config / 'public-acl.sh')
    lines.extend([
        'external_acl_type public_attempt ttl=0 negative_ttl=0 %SRC %>rd /bin/sh /etc/bioagent-egress/public-acl.sh',
        'acl public_dynamic_src src ' + str(dynamic_subnet),
        'acl public_dynamic_tls port 443',
        'acl public_dynamic_grant external public_attempt',
        'http_access allow public_dynamic_src CONNECT public_dynamic_tls public_dynamic_grant',
        'http_access deny public_dynamic_src',
    ])
    # Public CodeAct has no platform proxy passwords. Only a dedicated,
    # isolated source network gets this read-download destination policy.
    # HTTPS CONNECT does NOT expose paths, verbs, or payloads to Squid.
    from public_fetch import PublicFetchPolicy
    public_options = execution.get('public_fetch_policies', [])
    if environment_file.is_file() and not public_options:
        public_options = json.loads(environment_file.read_text()).get('public_fetch_policies', [])
    for index, raw in enumerate(public_options):
        policy = PublicFetchPolicy.model_validate(raw)
        if policy.dynamic:
            continue
        if (ipaddress.ip_network(policy.subnet) != ipaddress.ip_network(values.get('BIOAGENT_PUBLIC_FETCH_SUBNET','172.30.87.0/24'))
                or policy.network != values.get('BIOAGENT_PUBLIC_FETCH_NETWORK','bioagent-public-fetch')
                or urlsplit(policy.proxy_url).hostname != values.get('BIOAGENT_PUBLIC_FETCH_PROXY_IP','172.30.87.2')):
            raise ValueError('Public fetch policy differs from the deployed dedicated subnet')
        lines += [f'acl public_data_{index}_src src {policy.subnet}',
            f'acl public_data_{index}_hosts dstdomain -n '+ ' '.join(policy.allowed_hosts),
            f'acl public_data_{index}_methods method GET HEAD CONNECT',
            f'acl public_data_{index}_ports port 80 443',
            f'http_access allow public_data_{index}_src public_data_{index}_hosts public_data_{index}_methods public_data_{index}_ports']
    lines.append('http_access deny !CONNECT')
    lines.extend(['acl dynamic_mcp_user proxy_auth mcp_dynamic',
                  'acl dynamic_mcp_port port 443',
                  'http_access allow dynamic_mcp_user dynamic_mcp_port'])
    networks = values.get('BIOAGENT_MCP_NETWORKS', '127.0.0.0/8,::1/128').split(',')
    networks = [str(ipaddress.ip_network(v.strip())) for v in networks if v.strip()]
    if not networks:
        raise ValueError('Configure MCP address ranges')
    lines.append('acl mcp_addresses dst ' + ' '.join(networks))
    for role, hosts in domains.items():
        approved = []
        for host in hosts:
            host = host.strip().lower()
            if not host:
                continue
            try:
                address = ipaddress.ip_address(host)
            except ValueError:
                if not re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?', host):
                    raise ValueError('Use exact target hostnames without wildcards')
                if host != 'localhost':
                    approved.append(host)
            else:
                if address.is_global:
                    approved.append(str(address))
        lines.append(f'acl {role}_user proxy_auth {role}')
        lines.append(f'acl {role}_ports port ' + ' '.join(map(str, ports[role])))
        if approved:
            lines.append(f'acl {role}_hosts dstdomain -n ' + ' '.join(sorted(set(approved))))
            suffix = ' mcp_addresses' if role == 'mcp' else ''
            lines.append(f'http_access allow {role}_user {role}_hosts {role}_ports{suffix}')
    lines.append('http_access deny all')
    (config / 'squid.conf').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    # Squid's NCSA helper uses crypt()/APR1, not Apache's {SHA} format.
    # Use the mature OpenSSL implementation; credentials never enter argv/logs.
    hashes = {}
    for role, password in passwords.items():
        result = subprocess.run([values.get('BIOAGENT_OPENSSL', 'openssl'), 'passwd', '-6', '-stdin'],
            input=password + '\n', text=True, capture_output=True, check=True)
        encoded = result.stdout.strip()
        if not encoded.startswith('$6$') or '\n' in encoded:
            raise ValueError('OpenSSL did not produce a SHA512-crypt password record')
        hashes[role] = encoded
    (config / 'passwords').write_text(''.join(role + ':' + encoded + '\n'
        for role, encoded in hashes.items()), encoding='ascii')
    for name, roles in [('api', ('mcp', 'llm', 'packages', 'discovery', 'mcp_dynamic')),
                        ('worker', ('mcp', 'packages', 'mcp_dynamic'))]:
        path = root / 'secrets' / f'egress-{name}.json'
        path.write_text(json.dumps({'proxies': {role:
            f'http://{role}:{passwords[role]}@egress:3128' for role in roles}}), encoding='utf-8')
        path.chmod(0o600)
    uid, gid = int(values.get('BIOAGENT_UID', 10001)), int(values.get('BIOAGENT_GID', 10001))
    for path in [config, *config.iterdir(), lease_root, root / 'secrets/egress-api.json', root / 'secrets/egress-worker.json']:
        if path.is_file():
            path.chmod(0o600)
        if os.name == 'posix':
            os.chown(path, uid, gid)
    return {'ok': True, 'policy_rendered': True, 'services_restarted': False}


if __name__ == '__main__':
    from deploy.cloud_admin import read_environment
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', required=True)
    args = parser.parse_args()
    values = read_environment(args.env_file)
    print(json.dumps(render(values['BIOAGENT_DATA_ROOT'], values)))
