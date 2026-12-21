"""A restricted transport for the existing MCP HTTP client."""
import asyncio
import ipaddress
import socket
import ssl
import os

import httpcore2
import httpx2

from resources import InvalidResource


class MCPNetworkPolicy:
    def __init__(self, hosts, networks=('127.0.0.0/8', '::1/128'), *, public_only=False):
        self.hosts = hosts
        self.networks = tuple(ipaddress.ip_network(value) for value in networks)
        self.public_only = public_only

    def check_host(self, host):
        if host.lower() not in self.hosts:
            raise InvalidResource('MCP connection host is outside the operator policy')

    async def addresses(self, host, port):
        self.check_host(host)
        records = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
        addresses = sorted({ipaddress.ip_address(record[4][0]) for record in records}, key=lambda value: value.version)
        if not addresses or any(not ((address.is_global and not address.is_multicast) if self.public_only else any(
                address in network for network in self.networks if address.version == network.version))
                for address in addresses):
            raise InvalidResource('MCP DNS target is outside the operator network policy')
        return [str(address) for address in addresses]


class _NetworkBackend(httpcore2.AsyncNetworkBackend):
    def __init__(self, policy, host, port, *, internal_only=False):
        self.policy, self.host, self.port = policy, host, port
        self.internal_only = internal_only
        self.backend = httpcore2.AnyIOBackend()

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        if (host.lower(), port) != (self.host.lower(), self.port):
            raise InvalidResource('MCP transport attempted a different approved endpoint')
        addresses = await self.policy.addresses(host, port)
        if self.internal_only and any(ipaddress.ip_address(address).is_global for address in addresses):
            raise InvalidResource('Direct MCP access is restricted to approved internal addresses')
        last_error = None
        for address in addresses:
            try:
                stream = await self.backend.connect_tcp(address, port, timeout=timeout,
                    local_address=local_address, socket_options=socket_options)
            except httpcore2.ConnectError as error:
                last_error = error
                continue
            peer = stream.get_extra_info('server_addr')
            if not peer or str(ipaddress.ip_address(peer[0])) != address or peer[1] != port:
                await stream.aclose()
                raise InvalidResource('MCP actual peer differs from its verified DNS target')
            return stream
        raise last_error

    async def connect_unix_socket(self, *args, **kwargs):
        raise InvalidResource('MCP HTTP transport cannot use a local socket')

    async def sleep(self, seconds):
        await asyncio.sleep(seconds)


class _HTTPTransport(httpx2.AsyncHTTPTransport):
    def __init__(self, policy, endpoint):
        self.endpoint = httpx2.URL(endpoint)
        host = self.endpoint.host
        port = self.endpoint.port or (443 if self.endpoint.scheme == 'https' else 80)
        # Use the installed HTTPX adapter with the public httpcore network-backend hook.
        backend = _NetworkBackend(policy, host, port)
        self._pool = httpcore2.AsyncConnectionPool(ssl_context=ssl.create_default_context(),
            max_connections=8, max_keepalive_connections=0, http2=False, retries=0,
            network_backend=backend)
        self.policy = policy
        from network_egress import proxy_url
        proxy = proxy_url('mcp_dynamic' if policy.public_only else 'mcp')
        internal = {v.strip().lower() for v in os.environ.get(
            'BIOAGENT_MCP_INTERNAL_HOSTS', 'localhost,127.0.0.1,::1').split(',') if v.strip()}
        self.proxied = bool(proxy and (policy.public_only or host.lower() not in internal))
        backend.internal_only = bool(proxy and not self.proxied)
        if self.proxied:
            if self.endpoint.scheme != 'https':
                raise InvalidResource('External MCP egress requires HTTPS')
            # Proxy is operator configured; verify its DNS and actual peer independently.
            # Squid enforces the final public destination and MCP address ACL.
            address = httpx2.URL(proxy)
            self._pool = httpcore2.AsyncHTTPProxy(
                proxy_url=str(address.copy_with(username=None, password=None)),
                proxy_auth=(address.username, address.password),
                ssl_context=ssl.create_default_context(), max_connections=8,
                max_keepalive_connections=0, retries=0,
                network_backend=_NetworkBackend(MCPNetworkPolicy({address.host},
                    os.environ.get('BIOAGENT_EGRESS_PROXY_NETWORKS', '172.30.86.0/24').split(',')),
                    address.host, address.port or 80))

    async def handle_async_request(self, request):
        if (request.url.scheme, request.url.host, request.url.port) != (
                self.endpoint.scheme, self.endpoint.host, self.endpoint.port):
            raise InvalidResource('MCP request changed its authorized origin')
        if self.policy.public_only and (request.url.path, request.url.query) != (self.endpoint.path, self.endpoint.query):
            raise InvalidResource('MCP request changed its authorized endpoint path')
        if self.proxied:
            await self.policy.addresses(self.endpoint.host, self.endpoint.port or 443)
        return await super().handle_async_request(request)


def client_factory(policy, endpoint):
    def create(**kwargs):
        kwargs.pop('follow_redirects', None)
        return httpx2.AsyncClient(**kwargs, follow_redirects=False, trust_env=False,
            transport=_HTTPTransport(policy, endpoint))
    return create
