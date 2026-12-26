"""FastAPI entrypoint for permission-aware-ops-agent."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent import OpsAgentRuntime
from app.auth import (
    create_access_token,
    get_accessible_scopes,
    get_current_user,
    role_can_access,
    verify_password,
)
from app.config import get_settings
from app.db import (
    append_audit_log,
    check_db_health,
    close_redis,
    get_db,
    get_redis,
    init_db,
    init_redis,
    publish_hitl_notification,
    session_scope,
    verify_audit_chain,
)
from app.mcp_tools import (
    TOOL_REGISTRY,
    ToolApprovalRequiredError,
    ToolContext,
    ToolSecurityError,
    can_approve_tool,
    invoke_tool,
    list_tools_for_role,
)
from app.models import ApprovalRequest, AuditLog, Document, Ticket, User, new_id, utcnow
from app.schemas import (
    AgentQueryRequest,
    AgentQueryResponse,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalItem,
    AuditLogItem,
    AuditVerifyResponse,
    HealthResponse,
    LoginRequest,
    TokenResponse,
    ToolInfo,
    UserProfile,
)
from app.seed import DEMO_USERS, seed_database

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------- Prometheus Metrics ----------
HTTP_REQUESTS = Counter(
    "ops_agent_http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "ops_agent_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)
AGENT_QUERIES = Counter(
    "ops_agent_queries_total",
    "Agent queries grouped by role and outcome status",
    ["role", "status"],
)
SECURITY_EVENTS = Counter(
    "ops_agent_security_events_total",
    "Security guardrail events (RBAC denials, prompt injections)",
    ["flag"],
)
HITL_DECISIONS = Counter(
    "ops_agent_hitl_decisions_total",
    "HITL approval decisions",
    ["decision", "tool_name"],
)

# ---------- Rate Limiting (slowapi with Redis storage when installed) ----------
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler  # type: ignore
    from slowapi.errors import RateLimitExceeded  # type: ignore
    from slowapi.util import get_remote_address  # type: ignore

    _limiter_storage = settings.redis_url if settings.redis_url.startswith("redis://") else "memory://"
    try:
        limiter = Limiter(
            key_func=get_remote_address,
            default_limits=[settings.rate_limit_default],
            storage_uri=_limiter_storage,
            swallow_errors=True,
        )
    except Exception:
        limiter = Limiter(
            key_func=get_remote_address,
            default_limits=[settings.rate_limit_default],
            storage_uri="memory://",
        )
    HAS_SLOWAPI = True
except ImportError:  # pragma: no cover
    limiter = None
    RateLimitExceeded = None
    _rate_limit_exceeded_handler = None
    HAS_SLOWAPI = False


def _apply_limit(rate: str):
    def decorator(fn):
        if HAS_SLOWAPI and limiter is not None:
            return limiter.limit(rate)(fn)
        return fn

    return decorator


# ---------- Lifespan ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await init_redis()
    if settings.auto_seed:
        async with session_scope() as db:
            await seed_database(db)
    logger.info(
        "Started %s (mode=%s, db=%s)",
        settings.app_name,
        "live_llm" if settings.live_llm_enabled else "demo",
        "postgres" if settings.is_postgres else "sqlite",
    )
    yield
    await close_redis()


app = FastAPI(
    title="permission-aware-ops-agent",
    description=(
        "FDE Enterprise Multi-Agent Operations System featuring Pre-Retrieval RBAC (pgvector), "
        "Typed MCP Tool Server, HITL Approval Gates, and Hash-Chained Immutable Audit Logging."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if HAS_SLOWAPI and limiter is not None:
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)


@app.middleware("http")
async def request_context_and_security_headers(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or new_id("req_")
    request.state.request_id = request_id
    started = time.perf_counter()
    response: Response = await call_next(request)
    elapsed = time.perf_counter() - started

    route_path = request.scope.get("route").path if request.scope.get("route") else request.url.path
    HTTP_REQUESTS.labels(request.method, route_path, str(response.status_code)).inc()
    HTTP_LATENCY.labels(request.method, route_path).observe(elapsed)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


STATIC_DIR = Path(__file__).resolve().parent / "static"


def _to_user_profile(user: User) -> UserProfile:
    return UserProfile(
        id=user.id,
        username=user.username,
        full_name=user.full_name,
        email=user.email,
        role=user.role,  # type: ignore[arg-type]
        department=user.department,
        accessible_scopes=get_accessible_scopes(user.role),
    )


def _to_approval_item(row: ApprovalRequest) -> ApprovalItem:
    return ApprovalItem(
        id=row.id,
        thread_id=row.thread_id,
        request_id=row.request_id,
        requester_username=row.requester_username,
        requester_role=row.requester_role,
        requester_department=row.requester_department,
        original_query=row.original_query,
        agent_route=row.agent_route,
        tool_name=row.tool_name,
        tool_args=row.tool_args or {},
        risk_level=row.risk_level,
        approver_roles=list(row.approver_roles or []),
        rationale=row.rationale,
        status=row.status,
        reviewer_username=row.reviewer_username,
        reviewer_role=row.reviewer_role,
        reviewer_note=row.reviewer_note,
        execution_result=row.execution_result,
        created_at=row.created_at,
        decided_at=row.decided_at,
    )


# ---------- UI & System Endpoints ----------

@app.get("/", include_in_schema=False)
async def serve_demo_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Demo UI not found.")
    return FileResponse(index_path)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check(db: AsyncSession = Depends(get_db)):
    db_info = await check_db_health(db)
    redis_client = get_redis()
    redis_ok = False
    if redis_client is not None:
        try:
            redis_ok = bool(await redis_client.ping())
        except Exception:
            redis_ok = False

    docs_count = int((await db.execute(select(func.count(Document.id)))).scalar() or 0)
    pending_count = int(
        (
            await db.execute(
                select(func.count(ApprovalRequest.id)).where(ApprovalRequest.status == "pending")
            )
        ).scalar()
        or 0
    )
    overall = "healthy" if db_info.get("status") == "ok" else "degraded"
    return HealthResponse(
        status=overall,
        service=settings.app_name,
        version="1.0.0",
        mode="live_llm" if settings.live_llm_enabled else "demo",
        database=db_info,
        redis={"status": "ok" if redis_ok else "fallback_in_memory", "connected": redis_ok},
        documents_count=docs_count,
        pending_approvals=pending_count,
    )


@app.get("/metrics", include_in_schema=False)
async def metrics_endpoint():
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


# ---------- Authentication ----------

@app.get("/api/auth/demo-users", tags=["auth"])
async def get_demo_users():
    """Return seeded demo accounts for the interactive FDE role switcher."""
    return {
        "demo_mode": settings.demo_mode,
        "users": [
            {
                "username": u["username"],
                "full_name": u["full_name"],
                "role": u["role"],
                "department": u["department"],
                "password": u["password"] if settings.demo_mode else "********",
                "accessible_scopes": get_accessible_scopes(u["role"]),
            }
            for u in DEMO_USERS
        ],
    }


@app.post("/api/auth/login", response_model=TokenResponse, tags=["auth"])
@_apply_limit("20/minute")
async def login(
    request: Request,
    payload: LoginRequest,
    db: AsyncSession = Depends(get_db),
):
    request_id = getattr(request.state, "request_id", new_id("req_"))
    user = (
        await db.execute(select(User).where(User.username == payload.username.strip()))
    ).scalar_one_or_none()

    if user is None or not user.is_active or not verify_password(payload.password, user.password_hash):
        await append_audit_log(
            db,
            request_id=request_id,
            actor_id="anonymous",
            actor_username=payload.username.strip(),
            actor_role="unknown",
            action="auth.login_failed",
            resource="auth",
            decision="deny",
            details={"reason": "invalid_credentials"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    token, expires_in = create_access_token(user)
    await append_audit_log(
        db,
        request_id=request_id,
        actor_id=user.id,
        actor_username=user.username,
        actor_role=user.role,
        action="auth.login",
        resource="auth",
        decision="allow",
        details={"department": user.department},
    )
    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=_to_user_profile(user),
    )


@app.get("/api/auth/me", response_model=UserProfile, tags=["auth"])
async def auth_me(current_user: User = Depends(get_current_user)):
    return _to_user_profile(current_user)


# ---------- Agent Execution ----------

@app.post("/api/agent/query", response_model=AgentQueryResponse, tags=["agent"])
@_apply_limit(settings.rate_limit_agent)
async def agent_query(
    request: Request,
    payload: AgentQueryRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    request_id = getattr(request.state, "request_id", new_id("req_"))
    runtime = OpsAgentRuntime(db=db, user=current_user)
    result = await runtime.run(
        query=payload.query,
        request_id=request_id,
        top_k=payload.top_k,
        thread_id=payload.thread_id,
        include_deprecated=payload.include_deprecated,
    )
    AGENT_QUERIES.labels(current_user.role, result.status).inc()
    for flag in result.security_flags:
        SECURITY_EVENTS.labels(flag).inc()
    return result


# ---------- RBAC-Protected Resource Views ----------

@app.get("/api/documents", tags=["resources"])
async def list_authorized_documents(
    include_deprecated: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Document)
    if not include_deprecated:
        stmt = stmt.where(Document.status == "active")
    rows = (await db.execute(stmt.order_by(Document.id.asc()))).scalars().all()
    visible = [
        {
            "id": d.id,
            "title": d.title,
            "department": d.department,
            "classification": d.classification,
            "version": d.version,
            "status": d.status,
            "superseded_by": d.superseded_by,
            "effective_date": d.effective_date,
            "allowed_roles": list(d.allowed_roles),
            "source_uri": d.source_uri,
        }
        for d in rows
        if role_can_access(current_user.role, d.allowed_roles)
    ]
    return {
        "role_enforced": current_user.role,
        "total_visible": len(visible),
        "documents": visible,
    }


@app.get("/api/tickets", tags=["resources"])
async def list_authorized_tickets(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rows = (await db.execute(select(Ticket).order_by(Ticket.created_at.desc()))).scalars().all()
    visible = [
        {
            "id": t.id,
            "title": t.title,
            "description": t.description,
            "department": t.department,
            "priority": t.priority,
            "status": t.status,
            "owner_username": t.owner_username,
            "resolution_note": t.resolution_note,
            "created_at": t.created_at.isoformat(),
        }
        for t in rows
        if role_can_access(current_user.role, t.allowed_roles) or t.owner_username == current_user.username
    ]
    return {"role_enforced": current_user.role, "count": len(visible), "tickets": visible}


@app.get("/api/tools", response_model=List[ToolInfo], tags=["mcp"])
async def list_mcp_tools(current_user: User = Depends(get_current_user)):
    return list_tools_for_role(current_user.role)


# ---------- Human-in-the-Loop (HITL) Approval Queue ----------

@app.get("/api/approvals", response_model=List[ApprovalItem], tags=["hitl"])
async def list_approvals(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(ApprovalRequest).order_by(ApprovalRequest.created_at.desc())
    if status_filter:
        stmt = stmt.where(ApprovalRequest.status == status_filter.lower().strip())
    rows = (await db.execute(stmt.limit(100))).scalars().all()

    # Approvers see requests they can review; requesters always see their own requests.
    visible = [
        _to_approval_item(r)
        for r in rows
        if current_user.role == "admin"
        or r.requester_username == current_user.username
        or role_can_access(current_user.role, list(r.approver_roles or []))
    ]
    return visible


@app.post("/api/approvals/{approval_id}/decision", response_model=ApprovalDecisionResponse, tags=["hitl"])
async def decide_approval(
    approval_id: str,
    payload: ApprovalDecisionRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    request_id = getattr(request.state, "request_id", new_id("req_"))
    approval = (
        await db.execute(select(ApprovalRequest).where(ApprovalRequest.id == approval_id))
    ).scalar_one_or_none()
    if approval is None:
        raise HTTPException(status_code=404, detail=f"Approval request '{approval_id}' not found.")

    if approval.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Approval '{approval_id}' is already '{approval.status}'.",
        )

    if not can_approve_tool(current_user.role, list(approval.approver_roles or [])):
        await append_audit_log(
            db,
            request_id=request_id,
            actor_id=current_user.id,
            actor_username=current_user.username,
            actor_role=current_user.role,
            action="hitl.decision_denied",
            resource=f"approval:{approval.id}",
            decision="deny",
            details={
                "tool_name": approval.tool_name,
                "required_approvers": list(approval.approver_roles or []),
            },
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Role '{current_user.role}' cannot approve '{approval.tool_name}'. "
                f"Required approver roles: {approval.approver_roles}."
            ),
        )

    approval.reviewer_username = current_user.username
    approval.reviewer_role = current_user.role
    approval.reviewer_note = payload.note
    approval.decided_at = utcnow()

    if payload.decision == "reject":
        approval.status = "rejected"
        approval.execution_result = {"executed": False, "reason": payload.note or "Rejected by reviewer"}
        await db.commit()
        await db.refresh(approval)

        audit_entry = await append_audit_log(
            db,
            request_id=request_id,
            actor_id=current_user.id,
            actor_username=current_user.username,
            actor_role=current_user.role,
            action="hitl.rejected",
            resource=f"tool:{approval.tool_name}",
            decision="rejected",
            details={
                "approval_id": approval.id,
                "requester": approval.requester_username,
                "note": payload.note,
            },
        )
        HITL_DECISIONS.labels("reject", approval.tool_name).inc()
        await publish_hitl_notification(
            {"event": "approval_rejected", "approval_id": approval.id, "reviewer": current_user.username}
        )
        return ApprovalDecisionResponse(
            approval=_to_approval_item(approval),
            message=f"Rejected '{approval.tool_name}' ({approval.id}). No write action executed.",
            audit_entry_hash=audit_entry.entry_hash,
        )

    # Approve and execute the MCP write tool under verified HITL authorization.
    tool_def = TOOL_REGISTRY.get(approval.tool_name)
    if tool_def is None:
        raise HTTPException(status_code=400, detail=f"Tool '{approval.tool_name}' no longer registered.")

    exec_role = current_user.role if current_user.role == "admin" else approval.requester_role
    ctx = ToolContext(
        db=db,
        username=approval.requester_username,
        role=exec_role,
        department=approval.requester_department,
        request_id=request_id,
        hitl_approved=True,
        approval_id=approval.id,
    )
    try:
        exec_result = await invoke_tool(approval.tool_name, approval.tool_args or {}, ctx)
    except (ToolSecurityError, ToolApprovalRequiredError, ValueError) as exc:
        approval.status = "failed"
        approval.execution_result = {"executed": False, "error": str(exc)}
        await db.commit()
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    approval.status = "approved"
    approval.execution_result = {"executed": True, "output": exec_result}
    await db.commit()
    await db.refresh(approval)

    audit_entry = await append_audit_log(
        db,
        request_id=request_id,
        actor_id=current_user.id,
        actor_username=current_user.username,
        actor_role=current_user.role,
        action="hitl.approved",
        resource=f"tool:{approval.tool_name}",
        decision="approved",
        details={
            "approval_id": approval.id,
            "requester": approval.requester_username,
            "note": payload.note,
            "execution_result": exec_result,
        },
    )
    HITL_DECISIONS.labels("approve", approval.tool_name).inc()
    await publish_hitl_notification(
        {
            "event": "approval_approved",
            "approval_id": approval.id,
            "tool_name": approval.tool_name,
            "reviewer": current_user.username,
        }
    )
    return ApprovalDecisionResponse(
        approval=_to_approval_item(approval),
        message=f"Approved and executed '{approval.tool_name}' ({approval.id}).",
        audit_entry_hash=audit_entry.entry_hash,
    )


# ---------- Immutable Audit Log Endpoints ----------

@app.get("/api/audit", response_model=List[AuditLogItem], tags=["audit"])
async def list_audit_logs(
    limit: int = Query(default=40, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(AuditLog).order_by(AuditLog.id.desc())
    # Enforce audit confidentiality: only admin sees all actors; others see own actions only.
    if current_user.role != "admin":
        stmt = stmt.where(AuditLog.actor_username == current_user.username)
    rows = (await db.execute(stmt.limit(limit))).scalars().all()
    return [
        AuditLogItem(
            id=r.id,
            timestamp=r.timestamp,
            request_id=r.request_id,
            actor_username=r.actor_username,
            actor_role=r.actor_role,
            action=r.action,
            resource=r.resource,
            decision=r.decision,
            details=r.details or {},
            prev_hash=r.prev_hash,
            entry_hash=r.entry_hash,
            latency_ms=r.latency_ms,
        )
        for r in rows
    ]


@app.get("/api/audit/verify", response_model=AuditVerifyResponse, tags=["audit"])
async def verify_audit_endpoint(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    report = await verify_audit_chain(db)
    return AuditVerifyResponse(**report)
