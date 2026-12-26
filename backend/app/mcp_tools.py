"""Typed MCP-style read/write tool registry with RBAC enforcement and HITL gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Type

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import role_can_access
from app.models import Ticket, new_id, utcnow
from app.schemas import ToolInfo

AccessMode = Literal["read", "write"]


class ToolSecurityError(PermissionError):
    """Raised when a role attempts to execute an unauthorized MCP tool."""


class ToolApprovalRequiredError(PermissionError):
    """Raised when a write tool is invoked directly without HITL approval."""


# ---------- Input Schemas ----------

class ListTicketsInput(BaseModel):
    status: Optional[str] = Field(default=None, description="Filter by open, in_progress, or resolved.")
    department: Optional[str] = Field(default=None, description="Optional department filter (it, hr, finance, engineering).")


class GetTicketInput(BaseModel):
    ticket_id: str = Field(..., min_length=3, max_length=64, description="Exact ticket ID (e.g. TKT-1001).")


class GetServiceStatusInput(BaseModel):
    service_name: Optional[str] = Field(default=None, description="Service identifier (e.g. payments-api, auth-sso).")


class GetBudgetSummaryInput(BaseModel):
    quarter: str = Field(default="Q4-2026", description="Fiscal quarter identifier.")


class GetHeadcountSummaryInput(BaseModel):
    department: Optional[str] = Field(default=None, description="Optional department filter.")


class CreateTicketInput(BaseModel):
    title: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=5, max_length=2000)
    department: Literal["it", "hr", "finance", "engineering"] = "it"
    priority: Literal["low", "medium", "high", "critical"] = "medium"


class UpdateTicketStatusInput(BaseModel):
    ticket_id: str = Field(..., min_length=3, max_length=64)
    status: Literal["open", "in_progress", "resolved", "closed"]
    resolution_note: str = Field(default="", max_length=1000)


class IssueRefundInput(BaseModel):
    invoice_id: str = Field(..., min_length=3, max_length=64)
    amount_usd: float = Field(..., gt=0.0, le=100_000.0)
    reason: str = Field(..., min_length=5, max_length=500)


class GrantTempAccessInput(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    resource: str = Field(..., min_length=2, max_length=128)
    duration_hours: int = Field(..., ge=1, le=4, description="Break-glass SOP caps access at 4 hours.")
    reason: str = Field(..., min_length=5, max_length=500)


class TriggerRollbackInput(BaseModel):
    service_name: str = Field(..., min_length=2, max_length=100)
    target_version: str = Field(..., min_length=2, max_length=64)
    reason: str = Field(..., min_length=5, max_length=500)


@dataclass(frozen=True)
class ToolContext:
    db: AsyncSession
    username: str
    role: str
    department: str
    request_id: str
    hitl_approved: bool = False
    approval_id: Optional[str] = None


HandlerFn = Callable[[BaseModel, ToolContext], Awaitable[Dict[str, Any]]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    access_mode: AccessMode
    allowed_roles: List[str]
    approver_roles: List[str]
    risk_level: Literal["low", "medium", "high", "critical"]
    requires_hitl: bool
    input_schema: Type[BaseModel]
    handler: HandlerFn


# ---------- Read Tool Handlers ----------

async def _list_tickets(args: ListTicketsInput, ctx: ToolContext) -> Dict[str, Any]:
    stmt = select(Ticket)
    if args.status:
        stmt = stmt.where(Ticket.status == args.status.lower().strip())
    if args.department:
        stmt = stmt.where(Ticket.department == args.department.lower().strip())
    rows = (await ctx.db.execute(stmt.order_by(Ticket.created_at.desc()))).scalars().all()
    # Defense-in-depth RBAC filter on ticket rows.
    visible = [
        {
            "id": t.id,
            "title": t.title,
            "department": t.department,
            "priority": t.priority,
            "status": t.status,
            "owner_username": t.owner_username,
            "description": t.description,
        }
        for t in rows
        if role_can_access(ctx.role, t.allowed_roles) or t.owner_username == ctx.username
    ]
    return {"count": len(visible), "tickets": visible, "role_enforced": ctx.role}


async def _get_ticket(args: GetTicketInput, ctx: ToolContext) -> Dict[str, Any]:
    ticket = (
        await ctx.db.execute(select(Ticket).where(Ticket.id == args.ticket_id.upper().strip()))
    ).scalar_one_or_none()
    if ticket is None:
        return {"found": False, "ticket_id": args.ticket_id}
    if not (role_can_access(ctx.role, ticket.allowed_roles) or ticket.owner_username == ctx.username):
        raise ToolSecurityError(
            f"Role '{ctx.role}' is not authorized to access ticket '{ticket.id}' ({ticket.department})."
        )
    return {
        "found": True,
        "ticket": {
            "id": ticket.id,
            "title": ticket.title,
            "description": ticket.description,
            "department": ticket.department,
            "priority": ticket.priority,
            "status": ticket.status,
            "owner_username": ticket.owner_username,
            "resolution_note": ticket.resolution_note,
        },
    }


async def _get_service_status(args: GetServiceStatusInput, ctx: ToolContext) -> Dict[str, Any]:
    catalog = {
        "payments-api": {"status": "healthy", "version": "v2.15.2", "p99_latency_ms": 142, "region": "us-east-1"},
        "auth-sso": {"status": "healthy", "version": "v3.4.0", "p99_latency_ms": 38, "region": "multi-region"},
        "ops-agent-api": {"status": "healthy", "version": "v1.0.0", "p99_latency_ms": 64, "region": "us-east-1"},
        "billing-worker": {"status": "degraded", "version": "v1.9.4", "p99_latency_ms": 980, "region": "us-east-1"},
    }
    if args.service_name:
        key = args.service_name.lower().strip()
        if key not in catalog:
            return {"found": False, "service": key, "available_services": sorted(catalog.keys())}
        info = dict(catalog[key])
        # Hide internal infrastructure details for non-engineering/non-admin roles.
        if ctx.role not in {"engineering", "admin"}:
            info.pop("p99_latency_ms", None)
        return {"found": True, "service": key, **info}
    services = {}
    for name, data in catalog.items():
        row = dict(data)
        if ctx.role not in {"engineering", "admin"}:
            row.pop("p99_latency_ms", None)
        services[name] = row
    return {"services": services}


async def _get_budget_summary(args: GetBudgetSummaryInput, ctx: ToolContext) -> Dict[str, Any]:
    return {
        "quarter": args.quarter,
        "projected_arr_usd": 34_800_000,
        "cash_reserve_usd": 19_200_000,
        "monthly_net_burn_usd": 870_000,
        "runway_months": 22,
        "adjusted_ebitda_margin_pct": -6.4,
        "gross_margin_pct": 79.1,
        "source_doc": "DOC-FIN-002",
    }


async def _get_headcount_summary(args: GetHeadcountSummaryInput, ctx: ToolContext) -> Dict[str, Any]:
    headcount = {"engineering": 84, "sales": 41, "finance": 12, "hr": 9, "security": 11, "operations": 18}
    if args.department:
        dept = args.department.lower().strip()
        return {"department": dept, "active_headcount": headcount.get(dept, 0)}
    return {
        "total_headcount": sum(headcount.values()),
        "by_department": headcount,
        "active_pip_cases": 4,
        "source_doc": "DOC-HR-002",
    }


# ---------- Write Tool Handlers (HITL-gated) ----------

async def _create_ticket(args: CreateTicketInput, ctx: ToolContext) -> Dict[str, Any]:
    ticket_id = f"TKT-{new_id('')[:6].upper()}"
    allowed = ["admin"] if args.department in {"hr", "finance", "engineering"} else [
        "employee", "hr", "finance", "engineering", "admin"
    ]
    if args.department in {"hr", "finance", "engineering"}:
        allowed.append(args.department)
    ticket = Ticket(
        id=ticket_id,
        title=args.title,
        description=args.description,
        department=args.department,
        priority=args.priority,
        status="open",
        owner_username=ctx.username,
        allowed_roles=sorted(set(allowed)),
    )
    ctx.db.add(ticket)
    await ctx.db.commit()
    return {
        "ticket_id": ticket.id,
        "status": ticket.status,
        "department": ticket.department,
        "priority": ticket.priority,
        "title": ticket.title,
        "approval_id": ctx.approval_id,
    }


async def _update_ticket_status(args: UpdateTicketStatusInput, ctx: ToolContext) -> Dict[str, Any]:
    ticket = (
        await ctx.db.execute(select(Ticket).where(Ticket.id == args.ticket_id.upper().strip()))
    ).scalar_one_or_none()
    if ticket is None:
        return {"updated": False, "error": f"Ticket '{args.ticket_id}' not found."}
    if not (role_can_access(ctx.role, ticket.allowed_roles) or ticket.owner_username == ctx.username):
        raise ToolSecurityError(
            f"Role '{ctx.role}' cannot update ticket '{ticket.id}' ({ticket.department})."
        )
    old_status = ticket.status
    ticket.status = args.status
    if args.resolution_note:
        ticket.resolution_note = args.resolution_note
    ticket.updated_at = utcnow()
    await ctx.db.commit()
    return {
        "updated": True,
        "ticket_id": ticket.id,
        "previous_status": old_status,
        "new_status": ticket.status,
        "approval_id": ctx.approval_id,
    }


async def _issue_refund(args: IssueRefundInput, ctx: ToolContext) -> Dict[str, Any]:
    refund_ref = f"RFD-{new_id('')[:8].upper()}"
    return {
        "refund_reference": refund_ref,
        "invoice_id": args.invoice_id.upper(),
        "amount_usd": round(args.amount_usd, 2),
        "reason": args.reason,
        "status": "disbursed",
        "policy_ref": "DOC-FIN-003",
        "approval_id": ctx.approval_id,
        "executed_at": utcnow().isoformat(),
    }


async def _grant_temp_access(args: GrantTempAccessInput, ctx: ToolContext) -> Dict[str, Any]:
    grant_id = f"BRK-{new_id('')[:8].upper()}"
    return {
        "grant_id": grant_id,
        "username": args.username,
        "resource": args.resource,
        "duration_hours": args.duration_hours,
        "status": "active_time_bounded",
        "policy_ref": "DOC-ENG-003",
        "approval_id": ctx.approval_id,
        "granted_at": utcnow().isoformat(),
    }


async def _trigger_rollback(args: TriggerRollbackInput, ctx: ToolContext) -> Dict[str, Any]:
    deploy_id = f"RLB-{new_id('')[:8].upper()}"
    return {
        "rollback_id": deploy_id,
        "service_name": args.service_name,
        "target_version": args.target_version,
        "reason": args.reason,
        "status": "rolled_back",
        "policy_ref": "DOC-ENG-003",
        "approval_id": ctx.approval_id,
        "executed_at": utcnow().isoformat(),
    }


TOOL_REGISTRY: Dict[str, ToolDefinition] = {
    "list_tickets": ToolDefinition(
        name="list_tickets",
        description="List operational tickets visible to the authenticated user's role.",
        access_mode="read",
        allowed_roles=["employee", "hr", "finance", "engineering", "admin"],
        approver_roles=[],
        risk_level="low",
        requires_hitl=False,
        input_schema=ListTicketsInput,
        handler=_list_tickets,
    ),
    "get_ticket": ToolDefinition(
        name="get_ticket",
        description="Fetch a single ticket by ID with strict role/owner verification.",
        access_mode="read",
        allowed_roles=["employee", "hr", "finance", "engineering", "admin"],
        approver_roles=[],
        risk_level="low",
        requires_hitl=False,
        input_schema=GetTicketInput,
        handler=_get_ticket,
    ),
    "get_service_status": ToolDefinition(
        name="get_service_status",
        description="Retrieve health status for internal enterprise services.",
        access_mode="read",
        allowed_roles=["employee", "hr", "finance", "engineering", "admin"],
        approver_roles=[],
        risk_level="low",
        requires_hitl=False,
        input_schema=GetServiceStatusInput,
        handler=_get_service_status,
    ),
    "get_budget_summary": ToolDefinition(
        name="get_budget_summary",
        description="Read Q4 EBITDA, ARR, cash reserve, and runway metrics (Finance/Admin only).",
        access_mode="read",
        allowed_roles=["finance", "admin"],
        approver_roles=[],
        risk_level="medium",
        requires_hitl=False,
        input_schema=GetBudgetSummaryInput,
        handler=_get_budget_summary,
    ),
    "get_headcount_summary": ToolDefinition(
        name="get_headcount_summary",
        description="Read active headcount and PIP roster summary (HR/Admin only).",
        access_mode="read",
        allowed_roles=["hr", "admin"],
        approver_roles=[],
        risk_level="medium",
        requires_hitl=False,
        input_schema=GetHeadcountSummaryInput,
        handler=_get_headcount_summary,
    ),
    "create_ticket": ToolDefinition(
        name="create_ticket",
        description="Open a new IT/HR/Finance/Engineering ticket (HITL approval required).",
        access_mode="write",
        allowed_roles=["employee", "hr", "finance", "engineering", "admin"],
        approver_roles=["hr", "finance", "engineering", "admin"],
        risk_level="low",
        requires_hitl=True,
        input_schema=CreateTicketInput,
        handler=_create_ticket,
    ),
    "update_ticket_status": ToolDefinition(
        name="update_ticket_status",
        description="Transition a ticket status and record resolution notes (HITL approval required).",
        access_mode="write",
        allowed_roles=["hr", "finance", "engineering", "admin"],
        approver_roles=["hr", "finance", "engineering", "admin"],
        risk_level="medium",
        requires_hitl=True,
        input_schema=UpdateTicketStatusInput,
        handler=_update_ticket_status,
    ),
    "issue_refund": ToolDefinition(
        name="issue_refund",
        description="Issue a customer invoice refund (Finance/Admin request; HITL approval required).",
        access_mode="write",
        allowed_roles=["finance", "admin"],
        approver_roles=["finance", "admin"],
        risk_level="high",
        requires_hitl=True,
        input_schema=IssueRefundInput,
        handler=_issue_refund,
    ),
    "grant_temp_access": ToolDefinition(
        name="grant_temp_access",
        description="Grant <=4h break-glass production access (Engineering/Admin request; Admin HITL approval).",
        access_mode="write",
        allowed_roles=["engineering", "admin"],
        approver_roles=["admin"],
        risk_level="critical",
        requires_hitl=True,
        input_schema=GrantTempAccessInput,
        handler=_grant_temp_access,
    ),
    "trigger_rollback": ToolDefinition(
        name="trigger_rollback",
        description="Rollback a production service to a signed release tag (Engineering/Admin; Admin HITL approval).",
        access_mode="write",
        allowed_roles=["engineering", "admin"],
        approver_roles=["admin"],
        risk_level="high",
        requires_hitl=True,
        input_schema=TriggerRollbackInput,
        handler=_trigger_rollback,
    ),
}


def list_tools_for_role(role: str) -> List[ToolInfo]:
    """Return MCP tool definitions visible to the given role."""
    items: List[ToolInfo] = []
    for tool in TOOL_REGISTRY.values():
        items.append(
            ToolInfo(
                name=tool.name,
                description=tool.description,
                access_mode=tool.access_mode,
                allowed_roles=tool.allowed_roles,
                approver_roles=tool.approver_roles,
                risk_level=tool.risk_level,
                requires_hitl=tool.requires_hitl,
                input_schema=tool.input_schema.model_json_schema(),
            )
        )
    return items


def can_request_tool(role: str, tool_name: str) -> bool:
    tool = TOOL_REGISTRY.get(tool_name)
    if tool is None:
        return False
    return role_can_access(role, tool.allowed_roles)


def can_approve_tool(role: str, approver_roles: List[str]) -> bool:
    return role_can_access(role, approver_roles)


async def invoke_tool(
    tool_name: str,
    raw_args: Dict[str, Any],
    ctx: ToolContext,
) -> Dict[str, Any]:
    """Validate schema, enforce RBAC, enforce HITL gate, and execute an MCP tool."""
    tool = TOOL_REGISTRY.get(tool_name)
    if tool is None:
        raise ValueError(f"Unknown MCP tool '{tool_name}'.")

    if not role_can_access(ctx.role, tool.allowed_roles):
        raise ToolSecurityError(
            f"Role '{ctx.role}' is denied access to MCP tool '{tool.name}' "
            f"(allowed: {tool.allowed_roles})."
        )

    if tool.requires_hitl and not ctx.hitl_approved:
        raise ToolApprovalRequiredError(
            f"MCP write tool '{tool.name}' requires HITL approval before execution."
        )

    try:
        validated = tool.input_schema.model_validate(raw_args)
    except ValidationError as exc:
        raise ValueError(f"Invalid arguments for '{tool.name}': {exc}") from exc

    return await tool.handler(validated, ctx)
