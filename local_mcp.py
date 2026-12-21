"""On-demand, loopback-only MCP service for inexpensive local integration checks.

The context owns its listener and server task. Importing this module or building
the service starts nothing. These small tools neither access files nor the
network, and their results are character statistics rather than medical advice.
"""

from __future__ import annotations

import asyncio
import socket
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated, Any

import uvicorn
from fastmcp import FastMCP
from pydantic import Field

LOCAL_MCP_TOOL_NAMES = ("local_echo", "local_sequence_stats")


def create_local_mcp() -> FastMCP:
    """Build the harmless example service; discover its schemas over MCP as usual."""
    service = FastMCP("BioAgent local checks", list_page_size=1)
    annotations = {"readOnlyHint": True, "destructiveHint": False,
                   "idempotentHint": True, "openWorldHint": False}

    @service.tool(annotations=annotations)
    async def local_echo(
        text: Annotated[str, Field(max_length=2000, description="Short text to return unchanged")],
    ) -> dict[str, str]:
        """Echo short text locally, without reading files or contacting external services."""
        return {"text": text}

    @service.tool(annotations=annotations)
    async def local_sequence_stats(
        sequence: Annotated[str, Field(min_length=1, max_length=10000,
            description="Short ASCII-letter sequence; whitespace is ignored")],
    ) -> dict[str, Any]:
        """Count letters in a short sequence locally; do not infer biological or medical meaning."""
        normalized = "".join(sequence.split())
        if not normalized or not normalized.isascii() or not normalized.isalpha():
            raise ValueError("Provide ASCII letters with optional whitespace")
        normalized = normalized.upper()
        return {"length": len(normalized), "counts": dict(sorted(Counter(normalized).items()))}

    return service


class _EmbeddedServer(uvicorn.Server):
    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        # The surrounding application owns Ctrl+C, including on Windows.
        yield


@asynccontextmanager
async def start_local_mcp(
    *, startup_timeout: float = 5, shutdown_timeout: float = 5, service: FastMCP | None = None,
) -> AsyncIterator[str]:
    """Yield a real Streamable HTTP URL and close it when the context exits.

    Bind IPv4 loopback port 0 directly, preserving the allocated socket until
    Uvicorn takes ownership. No fixed port, subprocess, daemon, or external MCP
    server configuration is required. Use a nested Client/MCPManager context so
    clients close before this service is stopped.
    """
    if startup_timeout <= 0 or shutdown_timeout <= 0:
        raise ValueError("Server startup/shutdown timeouts must be positive")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    runner = None
    server = None
    try:
        listener.bind(("127.0.0.1", 0))
        endpoint = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        app = (service if service is not None else create_local_mcp()).http_app(path="/mcp", transport="streamable-http",
            stateless_http=True, json_response=True)
        server = _EmbeddedServer(uvicorn.Config(app, host="127.0.0.1", log_level="error",
            access_log=False, lifespan="on", limit_concurrency=8, backlog=16,
            timeout_graceful_shutdown=shutdown_timeout))
        runner = asyncio.create_task(server.serve(sockets=[listener]), name="bioagent-local-mcp")
        async with asyncio.timeout(startup_timeout):
            while not server.started:
                if runner.done():
                    await runner
                    raise RuntimeError("Local MCP server exited before accepting requests")
                await asyncio.sleep(0.01)
        yield endpoint
    finally:
        try:
            if server is not None:
                server.should_exit = True
            if runner is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(runner), shutdown_timeout)
                except TimeoutError:
                    server.force_exit = True
                    runner.cancel()
                    await asyncio.gather(runner, return_exceptions=True)
                finally:
                    # Also close listeners if startup failed or shutdown was cancelled.
                    for listening_server in getattr(server, "servers", ()):
                        listening_server.close()
                        await listening_server.wait_closed()
        finally:
            listener.close()
