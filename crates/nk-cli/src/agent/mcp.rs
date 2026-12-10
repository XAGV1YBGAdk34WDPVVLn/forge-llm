//! Lightweight stdio JSON-RPC 2.0 MCP (Model Context Protocol) client reading `~/.nk/mcp.json`.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use super::config::nk_home_dir;

#[derive(Debug)]
struct McpConn {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Drop for McpConn {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl McpConn {
    fn spawn(cmd: &str, args: &[String], env: &BTreeMap<String, String>) -> Result<Self, String> {
        let mut c = Command::new(cmd);
        c.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (k, v) in env {
            c.env(k, v);
        }
        let mut child = c.spawn().map_err(|e| format!("failed to spawn MCP `{cmd}`: {e}"))?;
        let stdin = child.stdin.take().ok_or("MCP child missing stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("MCP child missing stdout")?);
        let mut conn = Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        };
        let _ = conn.request(
            "initialize",
            serde_json::json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "nk-rust-cli", "version": "1.1"}
            }),
        )?;
        Ok(conn)
    }

    fn request(&mut self, method: &str, params: serde_json::Value) -> Result<serde_json::Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let line = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
        writeln!(self.stdin, "{line}").map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())?;

        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err(format!("MCP server closed stdout on `{method}`"));
        }
        let val: serde_json::Value = serde_json::from_str(&resp_line).map_err(|e| e.to_string())?;
        if let Some(err) = val.get("error") {
            return Err(format!("MCP error: {err}"));
        }
        Ok(val.get("result").cloned().unwrap_or(serde_json::Value::Null))
    }
}

#[derive(Debug, Default)]
pub struct McpManager {
    servers: BTreeMap<String, McpConn>,
    tool_map: BTreeMap<String, (String, String)>, // prefixed_name -> (server, raw_tool_name)
    schemas: Vec<serde_json::Value>,
}

impl McpManager {
    pub fn load_default() -> Self {
        let path = nk_home_dir().join("mcp.json");
        Self::load_from(&path)
    }

    pub fn load_from(path: &Path) -> Self {
        let mut mgr = Self::default();
        let Ok(raw) = std::fs::read_to_string(path) else {
            return mgr;
        };
        let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return mgr;
        };
        let Some(servers) = doc.get("mcpServers").and_then(|v| v.as_object()) else {
            return mgr;
        };
        for (name, cfg) in servers {
            let Some(cmd) = cfg.get("command").and_then(|v| v.as_str()) else {
                continue;
            };
            let args: Vec<String> = cfg
                .get("args")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            let mut env = BTreeMap::new();
            if let Some(eobj) = cfg.get("env").and_then(|v| v.as_object()) {
                for (k, v) in eobj {
                    if let Some(vs) = v.as_str() {
                        env.insert(k.clone(), vs.to_string());
                    }
                }
            }
            if let Ok(mut conn) = McpConn::spawn(cmd, &args, &env) {
                if let Ok(res) = conn.request("tools/list", serde_json::json!({}))
                    && let Some(tools) = res.get("tools").and_then(|t| t.as_array())
                {
                    for t in tools {
                        let Some(raw_name) = t.get("name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let prefixed = format!("mcp_{name}_{raw_name}");
                        let desc = t.get("description").and_then(|v| v.as_str()).unwrap_or("");
                        let params = t
                            .get("inputSchema")
                            .cloned()
                            .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
                        mgr.tool_map.insert(prefixed.clone(), (name.clone(), raw_name.to_string()));
                        mgr.schemas.push(serde_json::json!({
                            "type": "function",
                            "function": {
                                "name": prefixed,
                                "description": format!("[MCP:{name}] {desc}"),
                                "parameters": params
                            }
                        }));
                    }
                }
                mgr.servers.insert(name.clone(), conn);
            }
        }
        mgr
    }

    pub fn tool_schemas(&self) -> &[serde_json::Value] {
        &self.schemas
    }

    pub fn server_names(&self) -> Vec<String> {
        self.servers.keys().cloned().collect()
    }

    pub fn has_tool(&self, name: &str) -> bool {
        self.tool_map.contains_key(name)
    }

    pub fn call_tool(&mut self, prefixed: &str, args: &serde_json::Value) -> Result<String, String> {
        let (srv, raw_name) = self
            .tool_map
            .get(prefixed)
            .cloned()
            .ok_or_else(|| format!("unknown MCP tool: {prefixed}"))?;
        let conn = self
            .servers
            .get_mut(&srv)
            .ok_or_else(|| format!("MCP server `{srv}` disconnected"))?;
        let res = conn.request(
            "tools/call",
            serde_json::json!({ "name": raw_name, "arguments": args }),
        )?;
        Ok(serde_json::to_string_pretty(&res).unwrap_or_else(|_| res.to_string()))
    }
}
