"""Pure-stdlib JSON-RPC 2.0 stdio MCP (Model Context Protocol) client for `nk`.

Reads `~/.nk/mcp.json` (format: `{"mcpServers": {"name": {"command": "...", "args": [...], "env": {...}}}}`),
connects lazily via stdio, discovers tools with `tools/list`, exposes them in OpenAI tool-calling
format (`mcp__<server>__<tool>`), and routes `tools/call` transparently.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

from .config import NK_HOME

MCP_CONFIG_PATH = NK_HOME / "mcp.json"


class McpServerConnection:
    """Single stdio JSON-RPC 2.0 MCP server process."""

    def __init__(self, name: str, command: str, args: list[str] | None = None, env: dict[str, str] | None = None) -> None:
        self.name = name
        self.command = command
        self.args = args or []
        self.env = env or {}
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._req_id = 0
        self.tools: list[dict[str, Any]] = []

    def start(self) -> None:
        merged_env = os.environ.copy()
        merged_env.update(self.env)
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=merged_env,
        )
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "nulkast-nk", "version": "1.1.0"},
            },
        )
        self._notify("notifications/initialized", {})
        resp = self._rpc("tools/list", {})
        self.tools = resp.get("tools", []) if isinstance(resp, dict) else []

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        msg = json.dumps({"jsonrpc": "2.0", "method": method, "params": params})
        self._proc.stdin.write(msg + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError(f"MCP server '{self.name}' is not running")
            self._req_id += 1
            rid = self._req_id
            req = json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            self._proc.stdin.write(req + "\n")
            self._proc.stdin.flush()
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"MCP server '{self.name}' closed stdout unexpectedly")
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("id") == rid:
                    if "error" in obj:
                        raise RuntimeError(f"MCP error ({self.name}): {obj['error']}")
                    return obj.get("result") or {}

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments})
        content = res.get("content") if isinstance(res, dict) else None
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(json.dumps(item))
            return "\n".join(parts)
        return json.dumps(res)

    def close(self) -> None:
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


class McpManager:
    """Manages all configured MCP servers from `~/.nk/mcp.json`."""

    def __init__(self, config_path: Path = MCP_CONFIG_PATH) -> None:
        self.config_path = config_path
        self.servers: dict[str, McpServerConnection] = {}
        self._tool_map: dict[str, tuple[str, str]] = {}  # exposed_name -> (server_name, raw_tool_name)

    def load_and_connect(self) -> list[str]:
        """Connect to all servers listed in `mcp.json`. Returns status messages."""
        if not self.config_path.exists():
            return []
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as e:
            return [f"mcp.json parse error: {e}"]
        specs = data.get("mcpServers") or data.get("servers") or {}
        notes: list[str] = []
        for name, spec in specs.items():
            cmd = spec.get("command")
            if not cmd:
                continue
            conn = McpServerConnection(
                name=name,
                command=str(cmd),
                args=[str(a) for a in (spec.get("args") or [])],
                env={str(k): str(v) for k, v in (spec.get("env") or {}).items()},
            )
            try:
                conn.start()
                self.servers[name] = conn
                for t in conn.tools:
                    tname = t.get("name", "")
                    if tname:
                        exposed = f"mcp__{name}__{tname}"
                        self._tool_map[exposed] = (name, tname)
                notes.append(f"{name}: {len(conn.tools)} tools")
            except Exception as e:
                conn.close()
                notes.append(f"{name}: failed ({e})")
        return notes

    def openai_tools(self) -> list[dict[str, Any]]:
        """Export discovered MCP tools in OpenAI function-calling schema."""
        out: list[dict[str, Any]] = []
        for sname, conn in self.servers.items():
            for t in conn.tools:
                tname = t.get("name", "")
                if not tname:
                    continue
                out.append(
                    {
                        "type": "function",
                        "function": {
                            "name": f"mcp__{sname}__{tname}",
                            "description": f"[MCP:{sname}] {t.get('description', '')}".strip(),
                            "parameters": t.get("inputSchema")
                            or {"type": "object", "properties": {}},
                        },
                    }
                )
        return out

    def handles_tool(self, name: str) -> bool:
        return name in self._tool_map

    def execute(self, exposed_name: str, args: dict[str, Any]) -> str:
        if exposed_name not in self._tool_map:
            return f"Error: unknown MCP tool '{exposed_name}'"
        sname, raw = self._tool_map[exposed_name]
        try:
            return self.servers[sname].call_tool(raw, args)
        except Exception as e:
            return f"Error calling MCP tool {exposed_name}: {e}"

    def close_all(self) -> None:
        for conn in self.servers.values():
            conn.close()
        self.servers.clear()
        self._tool_map.clear()
