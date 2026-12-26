"""Pydantic v2 request and response schemas for the API and agent runtime."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


RoleType = Literal["employee", "hr", "finance", "engineering", "admin"]


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class UserProfile(BaseModel):
    id: str
    username: str
    full_name: str
    email: str
    role: RoleType
    department: str
    accessible_scopes: List[str] = Field(default_factory=list)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserProfile


class AgentQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=4, ge=1, le=10)
    thread_id: Optional[str] = Field(default=None, max_length=64)
    include_deprecated: bool = Field(
        default=False,
        description="When True, retrieval may include deprecated docs tagged clearly as superseded.",
    )


class Citation(BaseModel):
    doc_id: str
    title: str
    department: str
    classification: str
    version: str
    status: str
    superseded_by: Optional[str] = None
    effective_date: str
    source_uri: str
    similarity: float
    excerpt: str


class ToolCallTrace(BaseModel):
    tool_name: str
    access_mode: Literal["read", "write"]
    status: Literal["executed", "paused_hitl", "denied"]
    risk_level: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class RetrievalProof(BaseModel):
    filter_mode: str
    role_enforced: str
    authorized_candidates: int
    filtered_out_count: int
    returned_count: int
    deprecated_excluded: int


class PendingApprovalSummary(BaseModel):
    approval_id: str
    thread_id: str
    tool_name: str
    tool_args: Dict[str, Any]
    risk_level: str
    approver_roles: List[str]
    rationale: str
    status: str


class AgentQueryResponse(BaseModel):
    request_id: str
    thread_id: str
    status: Literal["completed", "awaiting_approval", "refused", "abstained"]
    answer: str
    agent_route: str
    role_enforced: str
    mode: Literal["demo", "live_llm"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    citations: List[Citation] = Field(default_factory=list)
    tool_calls: List[ToolCallTrace] = Field(default_factory=list)
    retrieval_proof: RetrievalProof
    security_flags: List[str] = Field(default_factory=list)
    pending_approval: Optional[PendingApprovalSummary] = None
    latency_ms: float


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=1000)


class ApprovalItem(BaseModel):
    id: str
    thread_id: str
    request_id: str
    requester_username: str
    requester_role: str
    requester_department: str
    original_query: str
    agent_route: str
    tool_name: str
    tool_args: Dict[str, Any]
    risk_level: str
    approver_roles: List[str]
    rationale: str
    status: str
    reviewer_username: Optional[str] = None
    reviewer_role: Optional[str] = None
    reviewer_note: Optional[str] = None
    execution_result: Optional[Dict[str, Any]] = None
    created_at: datetime
    decided_at: Optional[datetime] = None


class ApprovalDecisionResponse(BaseModel):
    approval: ApprovalItem
    message: str
    audit_entry_hash: str


class AuditLogItem(BaseModel):
    id: int
    timestamp: datetime
    request_id: str
    actor_username: str
    actor_role: str
    action: str
    resource: str
    decision: str
    details: Dict[str, Any]
    prev_hash: str
    entry_hash: str
    latency_ms: Optional[float] = None


class AuditVerifyResponse(BaseModel):
    valid: bool
    total_entries: int
    head_hash: str
    broken_at_id: Optional[int] = None
    immutability_trigger_active: bool
    message: str


class ToolInfo(BaseModel):
    name: str
    description: str
    access_mode: Literal["read", "write"]
    allowed_roles: List[str]
    approver_roles: List[str]
    risk_level: str
    requires_hitl: bool
    input_schema: Dict[str, Any]


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    service: str
    version: str
    mode: Literal["demo", "live_llm"]
    database: Dict[str, Any]
    redis: Dict[str, Any]
    documents_count: int
    pending_approvals: int
