# Read in layers: McpConnection handles one process's JSON-RPC exchange; McpManager merges configuration and routes tools.
# An increasing request id associates each Future; the stdout reader resolves the corresponding waiter.
# The manager adapts tool schemas; read or connection failures do not stop other configurations from loading.

"""MCP client module.

Connect to stdio-based MCP servers, discover tools, and forward agent tool calls to the corresponding server.

Implementation:
- Exchange JSON-RPC over standard input/output without depending on the MCP SDK.
- Run each server in its own subprocess.
- Wrap tool names as mcp__serverName__toolName to avoid local-tool collisions.

Configuration sources:
- Global: ~/.noema/settings.json
- Project: .noema/settings.json
- Claude Code convention: .mcp.json

Example configuration:
{
    "mcpServers": {
        "name": {
            "command": "...",
            "args": [...],
            "env": {...}
        }
    }
}"""

from __future__ import annotations

import asyncio
import shutil
import sys
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .ui import print_error, print_info


# Single MCP connection: one McpConnection per MCP server subprocess.


def _resolve_command(command: str, args: list[str]) -> tuple[str, list[str]]:
    """Make `npx`-style commands work on Windows.

    `create_subprocess_exec` does not consult PATHEXT, so `npx` (really `npx.cmd`) is not
    found on Windows. Resolve the real path and run batch files through `cmd /c`.
    """
    if sys.platform != "win32":
        return command, list(args)
    resolved = shutil.which(command) or command
    if resolved.lower().endswith((".cmd", ".bat")):
        return "cmd", ["/c", resolved, *args]
    return resolved, list(args)


class McpConnection:
    """Manage one MCP server subprocess and its JSON-RPC communication."""

    # Store launch parameters and communication state; defer process creation until connect.
    def __init__(self, server_name: str, command: str, args: list[str] | None = None,
                 env: dict[str, str] | None = None):
        # Configured MCP server name, used for tool-name prefixes and routing.
        self.server_name = server_name
        # Command to launch the MCP server, such as node, python, or an executable path.
        self.command = command
        # Arguments for the launch command.
        self.args = args or []
        # Extra environment variables, merged with the current process environment at connection time.
        self.env = env or {}
        # MCP server subprocess, absent until connection succeeds.
        self._process: asyncio.subprocess.Process | None = None
        # Increasing JSON-RPC request id used to match requests and responses.
        self._next_id = 1
        # Requests awaiting responses, mapping JSON-RPC ids to Futures.
        self._pending: dict[int, asyncio.Future] = {}
        # Background stdout reader, which continuously receives MCP server responses.
        self._reader_task: asyncio.Task | None = None

    async def connect(self) -> None:
        """Launch the MCP server subprocess and start reading stdout in the background."""
        # Subprocess environment = current environment + configured extra variables.
        merged_env = {**os.environ, **self.env}
        # Launch the MCP server using stdio:
        # - stdin: the client writes JSON-RPC requests to the server.
        # - stdout: the server sends JSON-RPC responses to the client.
        # - stderr: keep a separate error pipe instead of inheriting the current terminal output.
        command, args = _resolve_command(self.command, self.args)
        self._process = await asyncio.create_subprocess_exec(
            command, *args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=merged_env,
        )
        # Read stdout continuously in the background without blocking connect() and subsequent initialization.
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        """Continuously read newline-delimited JSON-RPC responses from MCP server stdout."""
        assert self._process and self._process.stdout
        while True:
            # MCP stdio generally carries one JSON-RPC message per line.
            line = await self._process.stdout.readline()
            if not line:
                # An empty read indicates stdout has closed, usually because the subprocess exited.
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                # Ignore invalid JSON so one malformed output line does not break the connection.
                continue

            # JSON-RPC responses include an id; notifications generally do not.
            msg_id = msg.get("id")
            if msg_id is not None and msg_id in self._pending:
                fut = self._pending.pop(msg_id)
                if "error" in msg:
                    # When the server returns a JSON-RPC error, fail the waiting Future.
                    e = msg["error"]
                    fut.set_exception(
                        RuntimeError(f"MCP error {e.get('code')}: {e.get('message')}")
                    )
                else:
                    # For normal responses, return only the result to the caller.
                    fut.set_result(msg.get("result"))

    async def _send_request(self, method: str, params: dict | None = None) -> Any:
        """Send a JSON-RPC request and wait for the response with the matching id."""
        assert self._process and self._process.stdin
        # Allocate a unique request id so the reader can locate its Future.
        req_id = self._next_id
        self._next_id += 1

        # JSON-RPC 2.0 request format:
        # {
        #   "jsonrpc": "2.0",
        #   "id": 1,
        #   "method": "...",
        #   "params": {...}
        # }
        msg = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        # Use newlines as stdio message boundaries.
        self._process.stdin.write((msg + "\n").encode())
        await self._process.stdin.drain()

        # Register a Future in _pending; _read_loop resolves it when a matching response arrives.
        loop = asyncio.get_event_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[req_id] = fut
        # This low-level wait has no timeout; the manager applies wait_for only around handshake and tool discovery.
        return await fut

    def _send_notification(self, method: str, params: dict | None = None) -> None:
        """Send a JSON-RPC notification without an id or a response wait."""
        if not self._process or not self._process.stdin:
            return
        msg = json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}})
        self._process.stdin.write((msg + "\n").encode())

    async def initialize(self) -> None:
        """Perform the MCP initialization handshake."""
        # initialize is the first connection step, negotiating protocol version and client information.
        await self._send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "noema", "version": "1.0.0"},
        })
        # After initialization succeeds, send the initialized notification required by MCP.
        self._send_notification("notifications/initialized")

    async def list_tools(self) -> list[dict]:
        """Query this MCP server's available tools."""
        result = await self._send_request("tools/list")
        if not result or not isinstance(result.get("tools"), list):
            return []
        # Preserve MCP inputSchema and add serverName so the upper layer can prefix tool names and route calls.
        return [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "inputSchema": t.get("inputSchema"),
                "serverName": self.server_name,
            }
            for t in result["tools"]
        ]

    async def call_tool(self, name: str, args: dict) -> str:
        """Call a tool on this MCP server and return its result as a string."""
        result = await self._send_request("tools/call", {"name": name, "arguments": args})
        if isinstance(result, dict) and isinstance(result.get("content"), list):
            # MCP tool results are usually lists of content blocks; this agent consumes only text blocks.
            return "\n".join(
                c["text"] for c in result["content"] if c.get("type") == "text"
            )
        # For nonstandard content, fall back to a JSON string to avoid losing data.
        return json.dumps(result)

    async def aclose(self) -> None:
        """Close the server and release its pipes while the event loop is still running.

        Leaving the subprocess transport to garbage collection after the loop has closed makes
        Windows (Proactor loop) print "unclosed transport ... I/O operation on closed pipe".
        """
        proc, reader = self._process, self._reader_task
        self.close()
        if reader is not None:
            try:
                await reader
            except BaseException:
                pass
        if proc is None:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except BaseException:
            pass
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            transport.close()

    def close(self) -> None:
        """Close the MCP server subprocess and fail outstanding requests."""
        if self._reader_task:
            # Stop the background stdout reader.
            self._reader_task.cancel()
            self._reader_task = None
        if self._process:
            try:
                # Kill the subprocess so external MCP servers do not remain running.
                self._process.kill()
            except ProcessLookupError:
                # Ignore this exception if the subprocess has already exited when kill is called.
                pass
            self._process = None
        # Once disconnected, outstanding requests cannot complete; fail them explicitly.
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(RuntimeError(f"MCP server '{self.server_name}' closed"))
        self._pending.clear()


# MCP manager: coordinate multiple server connections and tool routing.


class McpManager:
    """Manage all MCP server connections.

    Usage:
    1. Call load_and_connect() to read configuration, connect servers, and discover tools.
    2. Call get_tool_definitions() to expose MCP tools to the model.
    3. Route mcp__server__tool calls to the corresponding server with call_tool()."""

    # Initialize process connections, the tool cache, and a one-time initialization flag.
    def __init__(self):
        # Connected MCP servers, mapping server names to connection objects.
        self._connections: dict[str, McpConnection] = {}
        # Tool definitions discovered across MCP servers, kept close to the original MCP format.
        self._tools: list[dict] = []
        # Prevent duplicate connections; load_and_connect() should perform initialization only once.
        self._connected = False

    async def load_and_connect(self) -> None:
        """Read configuration, connect all configured MCP servers, and discover their tools."""
        if self._connected:
            return
        self._connected = True

        # Merge global, project, and .mcp.json configuration; later entries override servers with the same name.
        configs = self._load_configs()
        if not configs:
            return

        # Limit each server's initialization and tool discovery to 15 seconds so bad configuration cannot stall startup.
        timeout = 15.0

        for name, cfg in configs.items():
            # Create an independent connection from the server configuration.
            conn = McpConnection(
                name,
                cfg["command"],
                cfg.get("args"),
                cfg.get("env"),
            )
            try:
                # Connect the subprocess, perform the MCP handshake, then discover tools.
                await conn.connect()
                await asyncio.wait_for(conn.initialize(), timeout=timeout)
                server_tools = await asyncio.wait_for(conn.list_tools(), timeout=timeout)
                # Register a connection only after initialization and discovery both succeed.
                self._connections[name] = conn
                self._tools.extend(server_tools)
                print_info(f"MCP connected: {name} ({len(server_tools)} tools)")
            except Exception as e:
                # One server's failure does not affect others; close failed connections to clean up subprocesses.
                print_error(f"MCP failed to connect: {name}: {e}")
                conn.close()

    def get_tool_definitions(self) -> list[dict]:
        """Return Agent/Anthropic-compatible tool definitions with MCP name prefixes."""
        return [
            {
                # Prefix format: mcp__serverName__toolName.
                # Avoid collisions with built-in tools and allow call_tool() to recover the routing information.
                "name": f"mcp__{t['serverName']}__{t['name']}",
                "description": t.get("description") or f"MCP tool {t['name']} from {t['serverName']}",
                # Anthropic uses input_schema; original MCP tools generally use inputSchema.
                "input_schema": t.get("inputSchema") or {"type": "object", "properties": {}},
            }
            for t in self._tools
        ]

    def is_mcp_tool(self, name: str) -> bool:
        """Check whether a tool name identifies an MCP tool."""
        return name.startswith("mcp__")

    async def call_tool(self, prefixed_name: str, args: dict) -> str:
        """Route a prefixed tool call to the correct MCP server."""
        # Tool names follow mcp__serverName__toolName.
        parts = prefixed_name.split("__")
        if len(parts) < 3:
            raise ValueError(f"Invalid MCP tool name: {prefixed_name}")
        server_name = parts[1]
        # Tool names may contain "__", so rejoin segments after the server prefix.
        tool_name = "__".join(parts[2:])  # tool name might contain __
        conn = self._connections.get(server_name)
        if not conn:
            raise RuntimeError(f"MCP server '{server_name}' not connected")
        return await conn.call_tool(tool_name, args)

    async def disconnect_all(self) -> None:
        """Disconnect all MCP servers and clear the tool cache."""
        for conn in self._connections.values():
            await conn.aclose()
        self._connections.clear()
        self._tools.clear()
        self._connected = False

    # Configuration loading.

    def _load_configs(self) -> dict[str, dict]:
        """Load and merge MCP server configuration by precedence."""
        merged: dict[str, dict] = {}

        # 1. Global configuration: ~/.noema/settings.json.
        # Later configuration overrides servers with the same name; this is separate from deny-first tool permission rules.
        global_path = Path.home() / ".noema" / "settings.json"
        self._merge_config_file(global_path, merged)

        # 2. Current project configuration: <cwd>/.noema/settings.json.
        project_path = Path.cwd() / ".noema" / "settings.json"
        self._merge_config_file(project_path, merged)

        # 3. Claude Code convention: <cwd>/.mcp.json.
        mcp_json_path = Path.cwd() / ".mcp.json"
        self._merge_config_file(mcp_json_path, merged)

        return merged

    def _merge_config_file(self, path: Path, target: dict[str, dict]) -> None:
        """Merge mcpServers from one configuration file into target."""
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            # Support two formats:
            # 1. {"mcpServers": {"name": {...}}}
            # 2. {"name": {...}}
            servers = raw.get("mcpServers", raw)
            for name, config in servers.items():
                # Accept only objects with a command field; ignore invalid configurations.
                if isinstance(config, dict) and "command" in config:
                    target[name] = config
        except Exception:
            # Skip malformed files so one bad configuration does not prevent agent startup.
            pass
