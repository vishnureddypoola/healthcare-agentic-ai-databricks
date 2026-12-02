"""Prior-Authorization MCP server (Databricks App).

The tool layer is where safety rules are ENFORCED, not just prompted:
- record_determination() rejects any decision other than APPROVED_AUTO / PENDING_CLINICAL_REVIEW from the agent.
- finalize_review() is the only path to a denial; it requires a named reviewer and a specific reason (CMS-0057-F).
- Every write also appends to the audit log.
The same functions are imported directly by notebooks for offline evaluation (FastMCP's decorator returns the function).
"""
import json
import os
import re
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem, StatementState
from mcp.server.fastmcp import FastMCP

CATALOG = os.getenv("CATALOG", "hc_agentic")
WAREHOUSE_ID = os.environ["DATABRICKS_WAREHOUSE_ID"]
POLICY_INDEX = f"{CATALOG}.prior_auth.policy_index"
AGENT_DECISIONS = {"APPROVED_AUTO", "PENDING_CLINICAL_REVIEW"}
REVIEWER_DECISIONS = {"APPROVED_REVIEWER", "DENIED_REVIEWER", "RFI_SENT"}
ID_RE = re.compile(r"^PA-\d{9}$")

w = WorkspaceClient()
mcp = FastMCP("hc-prior-auth", host="0.0.0.0", port=int(os.getenv("DATABRICKS_APP_PORT", "8000")), stateless_http=True)


def _sql(statement: str, params: dict | None = None) -> list[list]:
    resp = w.statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID, statement=statement, wait_timeout="30s",
        parameters=[StatementParameterListItem(name=k, value=None if v is None else str(v)) for k, v in (params or {}).items()])
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(1)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if resp.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(resp.status.error.message if resp.status.error else str(resp.status.state))
    return (resp.result.data_array or []) if resp.result else []


def _uc_json(fn: str, arg: str):
    rows = _sql(f"SELECT {CATALOG}.ai.{fn}(:a)", {"a": arg})
    return json.loads(rows[0][0]) if rows and rows[0][0] else None


def _audit(request_id: str, step: str, actor: str, detail: dict):
    _sql(f"INSERT INTO {CATALOG}.prior_auth.audit_log VALUES (:r, :s, :a, :d, current_timestamp())",
         {"r": request_id, "s": step, "a": actor, "d": json.dumps(detail, default=str)[:20000]})


def _check_id(request_id: str):
    if not ID_RE.match(request_id or ""):
        raise ValueError("request_id must look like PA-202600012")


@mcp.tool()
def get_pa_request(request_id: str) -> dict:
    """Get a prior authorization request: patient id, CPT/HCPCS code, ICD-10 codes, urgency, provider statement."""
    _check_id(request_id)
    return _uc_json("get_pa_request", request_id) or {"error": "not found"}


@mcp.tool()
def get_patient_clinical_context(patient_id: str) -> dict:
    """Minimum-necessary clinical context for a patient: conditions, latest labs, procedures and notes (last 365 days), with source ids."""
    if not re.match(r"^P\d{5}$", patient_id or ""):
        raise ValueError("patient_id must look like P00042")
    return _uc_json("get_patient_clinical_context", patient_id) or {"error": "not found"}


@mcp.tool()
def get_policy(cpt_code: str) -> dict:
    """Get the medical policy for a CPT/HCPCS code: criteria text, decision logic, conditional criteria, always_human_review flag."""
    return _uc_json("get_policy_for_cpt", cpt_code.strip().upper()) or {"error": f"no policy for {cpt_code}"}


@mcp.tool()
def search_policies(query: str, k: int = 3) -> list[dict]:
    """Semantic search over medical policies (use when no exact CPT policy exists, or to answer reviewer questions)."""
    r = w.vector_search_indexes.query_index(index_name=POLICY_INDEX, columns=["policy_id", "cpt_code", "service_name", "policy_text"],
                                            query_text=query, num_results=max(1, min(k, 5)))
    names = [c.name for c in r.manifest.columns]
    return [dict(zip(names, row)) for row in (r.result.data_array or [])]


@mcp.tool()
def record_determination(request_id: str, decision: str, criteria_json: str, rationale: str, letter_text: str,
                         model_endpoint: str, confidence: float, sla_due_ts: str,
                         policy_id: str = "", policy_version: str = "", mlflow_trace_id: str = "") -> dict:
    """Persist the AGENT's determination. Allowed decisions: APPROVED_AUTO or PENDING_CLINICAL_REVIEW. The agent can never deny."""
    _check_id(request_id)
    if decision not in AGENT_DECISIONS:
        _audit(request_id, "blocked_decision", "agent", {"attempted": decision})
        raise ValueError(f"Agent may only record {sorted(AGENT_DECISIONS)}; denials require a clinician via finalize_review")
    _sql(f"""INSERT INTO {CATALOG}.prior_auth.determination
             VALUES (:r, :d, 'agent', :c, :ra, :l, :m, CAST(:conf AS DOUBLE), CAST(:due AS TIMESTAMP), current_timestamp(),
                     :pid, :pver, :tid)""",
         {"r": request_id, "d": decision, "c": criteria_json, "ra": rationale, "l": letter_text, "m": model_endpoint,
          "conf": confidence, "due": sla_due_ts, "pid": policy_id, "pver": policy_version, "tid": mlflow_trace_id})
    _sql(f"UPDATE {CATALOG}.prior_auth.pa_request SET status = :d WHERE request_id = :r", {"d": decision, "r": request_id})
    _audit(request_id, "record_determination", "agent",
           {"decision": decision, "confidence": confidence, "policy": f"{policy_id} v{policy_version}", "trace": mlflow_trace_id})
    return {"ok": True, "request_id": request_id, "decision": decision}


@mcp.tool()
def escalate_to_reviewer(request_id: str, priority: str, reason: str, reviewer_brief: str, sla_due_ts: str) -> dict:
    """Put a request in the human review queue with a reason and a reviewer brief. priority: EXPEDITED or STANDARD."""
    _check_id(request_id)
    _sql(f"""INSERT INTO {CATALOG}.prior_auth.review_queue
             VALUES (:r, :p, :re, :b, 'OPEN', CAST(:due AS TIMESTAMP), NULL, NULL, NULL, NULL, current_timestamp(), NULL)""",
         {"r": request_id, "p": priority, "re": reason, "b": reviewer_brief, "due": sla_due_ts})
    _audit(request_id, "escalate_to_reviewer", "agent", {"priority": priority, "reason": reason})
    return {"ok": True, "queued": request_id}


@mcp.tool()
def log_agent_step(request_id: str, step: str, detail_json: str) -> dict:
    """Append an agent reasoning step to the audit log (inputs, outputs, verification results)."""
    _check_id(request_id)
    _audit(request_id, step, "agent", json.loads(detail_json) if detail_json.startswith("{") else {"detail": detail_json})
    return {"ok": True}


@mcp.tool()
def list_review_queue(status: str = "OPEN") -> list[dict]:
    """List review-queue items by status (OPEN or CLOSED), most urgent first."""
    rows = _sql(f"""SELECT request_id, priority, reason, reviewer_brief, status, CAST(sla_due_ts AS STRING), final_decision, reviewed_by
                    FROM {CATALOG}.prior_auth.review_queue WHERE status = :s
                    ORDER BY CASE priority WHEN 'EXPEDITED' THEN 0 ELSE 1 END, sla_due_ts""", {"s": status})
    keys = ["request_id", "priority", "reason", "reviewer_brief", "status", "sla_due_ts", "final_decision", "reviewed_by"]
    return [dict(zip(keys, r)) for r in rows]


@mcp.tool()
def finalize_review(request_id: str, reviewer: str, final_decision: str, final_reason: str) -> dict:
    """HUMAN reviewer decision. final_decision: APPROVED_REVIEWER, DENIED_REVIEWER or RFI_SENT (request for information).
    A denial requires a specific, non-generic reason."""
    _check_id(request_id)
    if final_decision not in REVIEWER_DECISIONS:
        raise ValueError(f"final_decision must be one of {sorted(REVIEWER_DECISIONS)}")
    if not reviewer or reviewer.lower().startswith("agent"):
        raise ValueError("A named human reviewer is required")
    if final_decision == "DENIED_REVIEWER" and len((final_reason or "").split()) < 8:
        raise ValueError("Denials need a specific reason (which criterion is unmet and what evidence is missing)")
    _sql(f"""UPDATE {CATALOG}.prior_auth.review_queue
             SET status='CLOSED', final_decision=:d, final_reason=:fr, reviewed_by=:u, reviewed_ts=current_timestamp()
             WHERE request_id = :r""", {"d": final_decision, "fr": final_reason, "u": reviewer, "r": request_id})
    _sql(f"""INSERT INTO {CATALOG}.prior_auth.determination
             VALUES (:r, :d, :u, NULL, :fr, NULL, NULL, 1.0, NULL, current_timestamp(), NULL, NULL, NULL)""",
         {"r": request_id, "d": final_decision, "u": reviewer, "fr": final_reason})
    _sql(f"UPDATE {CATALOG}.prior_auth.pa_request SET status = :d WHERE request_id = :r", {"d": final_decision, "r": request_id})
    _audit(request_id, "finalize_review", reviewer, {"decision": final_decision, "reason": final_reason})
    return {"ok": True}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
