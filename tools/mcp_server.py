#!/usr/bin/env python3
"""Standalone MCP JSON-RPC 2.0 stdio server wrapping backend typed tools.

Supports:
  - initialize
  - tools/list
  - tools/call (enforces RBAC and blocks direct execution of HITL-gated write tools)

Usage:
  python tools/mcp_server.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure backend/app is importable when executed from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db import init_db, session_scope  # noqa: E402
from app.mcp_tools import (  # noqa: E402
    TOOL_REGISTRY,
    ToolApprovalRequiredError,
    ToolContext,
    ToolSecurityError,
    invoke_tool,
)
from app.seed import seed_database  # noqa: E402


async def handle_jsonrpc(request: Dict[str, Any]) -> Dict[str, Any]:
    req_id = request.get("id")
    method = request.get("method", "")
    params = request.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "permission-aware-ops-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }

    if method == "tools/list":
        tools_payload = [
            {
                "name": t.name,
                "description": (
                    f"[{t.access_mode.upper()} | risk={t.risk_level} | "
                    f"hitl={'required' if t.requires_hitl else 'no'} | "
                    f"roles={','.join(t.allowed_roles)}] {t.description}"
                ),
                "inputSchema": t.input_schema.model_json_schema(),
            }
            for t in TOOL_REGISTRY.values()
        ]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools_payload}}

    if method == "tools/call":
        name = str(params.get("name", ""))
        arguments = params.get("arguments") or {}
        meta = params.get("_meta") or {}
        role = str(meta.get("role", "employee")).lower()
        username = str(meta.get("username", "mcp-client"))
        department = str(meta.get("department", "general"))
        hitl_approved = bool(meta.get("hitl_approved", False))
        approval_id = meta.get("approval_id")

        async with session_scope() as db:
            ctx = ToolContext(
                db=db,
                username=username,
                role=role,
                department=department,
                request_id=f"mcp_{req_id}",
                hitl_approved=hitl_approved and bool(approval_id),
                approval_id=approval_id,
            )
            try:
                result = await invoke_tool(name, arguments, ctx)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, default=str)}],
                        "isError": False,
                    },
                }
            except (ToolSecurityError, ToolApprovalRequiredError, ValueError) as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


async def main() -> None:
    await init_db()
    async with session_scope() as db:
        await seed_database(db)

    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: protocol, sys.stdin)

    while True:
        line = await reader.readline()
        if not line:
            break
        raw = line.decode("utf-8").strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Invalid JSON: {exc}"},
            }
        else:
            resp = await handle_jsonrpc(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(main())
