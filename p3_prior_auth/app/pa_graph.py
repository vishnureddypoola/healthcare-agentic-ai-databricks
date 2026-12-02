"""Prior-authorization agent — LangGraph StateGraph.

intake -> gather_context -> retrieve_policy -> evaluate_criteria (LLM) -> verify_evidence (code)
       -> decide (code) -> draft (LLM) -> persist (MCP tools)

Where the LLM is used:   reading notes against criteria, drafting letters / reviewer briefs.
Where it is NOT used:    applying policy logic, deciding to approve, SLA dates, anything written to the system of record.

`call_tool(name, args) -> Any` is injected so the same graph runs against
  - the deployed MCP server (Streamlit app), or
  - the server's Python functions directly (offline evaluation notebook).
"""
import json
import re
from datetime import datetime, timedelta
from typing import Any, Callable, Literal, TypedDict

from databricks_langchain import ChatDatabricks
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

AUTO_APPROVE_MIN_CONFIDENCE = 0.80
LOGIC_TOKENS = re.compile(r"^(\s|\(|\)|and|or|not|C\d+|RF)+$")


class CriterionAssessment(BaseModel):
    criterion_id: str = Field(description="Criterion label from the policy, e.g. C1, C2, RF")
    status: Literal["MET", "NOT_MET", "INSUFFICIENT_EVIDENCE", "NOT_APPLICABLE"]
    evidence_quote: str = Field(description="VERBATIM quote copied from the clinical context that supports the status; empty if none")
    source_id: str = Field(description="source_id of the note/lab/condition the quote came from, or 'procedures'; empty if none")
    reasoning: str = Field(description="One sentence")


class CriteriaEvaluation(BaseModel):
    assessments: list[CriterionAssessment]
    overall_confidence: float = Field(ge=0, le=1)
    missing_information: list[str] = Field(description="Specific documents or facts that would resolve uncertain criteria")


class PAState(TypedDict, total=False):
    request_id: str
    request: dict
    context: dict
    policy: dict
    sla_due_ts: str
    evaluation: dict
    verified: list[dict]
    hallucinations: list[str]
    logic_satisfied: bool
    decision: str
    route_reasons: list[str]
    letter: str
    trace: list[dict]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip(" .'\"")


def _trace_id() -> str:
    """MLflow trace id of the current run (links the determination row to every LLM call and tool call)."""
    try:
        import mlflow
        return mlflow.get_active_trace_id() or ""
    except Exception:
        return ""


def safe_logic(expr: str, values: dict[str, bool]) -> bool:
    if not LOGIC_TOKENS.match(expr):
        raise ValueError(f"Unsafe policy logic: {expr}")
    return bool(eval(expr, {"__builtins__": {}}, values))  # noqa: S307 - tokens validated above


def build_graph(call_tool: Callable[[str, dict], Any], llm_endpoint: str):
    llm = ChatDatabricks(endpoint=llm_endpoint, temperature=0)
    evaluator = llm.with_structured_output(CriteriaEvaluation)

    def step(state: PAState, name: str, detail: dict) -> list[dict]:
        return (state.get("trace") or []) + [{"step": name, **detail}]

    def intake(state: PAState) -> PAState:
        req = call_tool("get_pa_request", {"request_id": state["request_id"]})
        hours = 72 if req.get("urgency") == "EXPEDITED" else 7 * 24
        due = datetime.fromisoformat(str(req["submitted_ts"]).replace("Z", "")[:19]) + timedelta(hours=hours)
        return {"request": req, "sla_due_ts": due.isoformat(sep=" "),
                "trace": step(state, "intake", {"cpt": req.get("cpt_code"), "urgency": req.get("urgency"), "sla_due": due.isoformat()})}

    def gather_context(state: PAState) -> PAState:
        ctx = call_tool("get_patient_clinical_context", {"patient_id": state["request"]["patient_id"]})
        return {"context": ctx, "trace": step(state, "gather_context", {
            "notes": len(ctx.get("notes") or []), "labs": len(ctx.get("latest_labs") or []), "procedures": len(ctx.get("procedures") or [])})}

    def retrieve_policy(state: PAState) -> PAState:
        pol = call_tool("get_policy", {"cpt_code": state["request"]["cpt_code"]})
        if "error" in pol:
            hits = call_tool("search_policies", {"query": f"medical necessity {state['request']['cpt_code']}", "k": 1})
            pol = {**hits[0], "decision_logic": None, "always_human_review": True, "conditional_criteria": []} if hits else {}
        return {"policy": pol, "trace": step(state, "retrieve_policy", {"policy_id": pol.get("policy_id"), "logic": pol.get("decision_logic")})}

    def evaluate_criteria(state: PAState) -> PAState:
        prompt = (
            "You are a utilization-management nurse reviewer. Assess EACH labelled criterion (C1, C2, ..., RF) in the policy "
            "against the clinical context. Rules: (1) MET only if the context explicitly documents it; copy the supporting text "
            "VERBATIM into evidence_quote. (2) If documentation is absent or vague, use INSUFFICIENT_EVIDENCE, not NOT_MET. "
            "(3) NOT_APPLICABLE only for conditional criteria that do not apply (e.g. HbA1c rule for a patient without diabetes). "
            "(4) Ignore the provider's opinion of necessity; assess documentation only.\n\n"
            f"POLICY:\n{state['policy'].get('policy_text')}\n\nCONDITIONAL CRITERIA: {state['policy'].get('conditional_criteria')}\n\n"
            f"REQUEST:\n{json.dumps(state['request'], default=str)}\n\nCLINICAL CONTEXT:\n{json.dumps(state['context'], default=str)}"
        )
        ev: CriteriaEvaluation = evaluator.invoke(prompt)
        return {"evaluation": ev.model_dump(), "trace": step(state, "evaluate_criteria", {"confidence": ev.overall_confidence})}

    def verify_evidence(state: PAState) -> PAState:
        """Anti-hallucination guardrail: a MET criterion must quote text that really exists in the context."""
        haystack = _norm(json.dumps(state["context"], default=str, ensure_ascii=False))
        conditional = set(state["policy"].get("conditional_criteria") or [])
        has_diabetes = any(str(c.get("icd10", "")).startswith("E11") for c in state["context"].get("conditions") or [])
        verified, bad = [], []
        for a in state["evaluation"]["assessments"]:
            a = dict(a)
            if a["status"] == "MET" and (len(_norm(a["evidence_quote"])) < 6 or _norm(a["evidence_quote"]) not in haystack):
                bad.append(a["criterion_id"])
                a["status"], a["reasoning"] = "INSUFFICIENT_EVIDENCE", "Quoted evidence not found in record (auto-downgraded)."
            if a["status"] == "NOT_APPLICABLE" and (a["criterion_id"] not in conditional or (a["criterion_id"] == "C5" and has_diabetes)):
                bad.append(a["criterion_id"])
                a["status"], a["reasoning"] = "INSUFFICIENT_EVIDENCE", "NOT_APPLICABLE not permitted for this criterion (auto-downgraded)."
            verified.append(a)
        return {"verified": verified, "hallucinations": bad,
                "trace": step(state, "verify_evidence", {"downgraded": bad})}

    def decide(state: PAState) -> PAState:
        pol, reasons = state["policy"], []
        values = {a["criterion_id"]: a["status"] in ("MET", "NOT_APPLICABLE") for a in state["verified"]}
        logic = pol.get("decision_logic")
        satisfied = False
        if logic:
            needed = set(re.findall(r"C\d+|RF", logic))
            satisfied = safe_logic(logic, {k: values.get(k, False) for k in needed})
        else:
            reasons.append("No machine-readable policy logic for this service")
        if not satisfied:
            unmet = [a["criterion_id"] for a in state["verified"] if a["status"] not in ("MET", "NOT_APPLICABLE")]
            reasons.append(f"Policy logic not satisfied; unresolved criteria: {', '.join(unmet) or 'n/a'}")
        if pol.get("always_human_review"):
            reasons.append("Policy requires clinician sign-off for this service (high-cost / high-risk)")
        if state["evaluation"]["overall_confidence"] < AUTO_APPROVE_MIN_CONFIDENCE:
            reasons.append(f"Model confidence {state['evaluation']['overall_confidence']:.2f} below {AUTO_APPROVE_MIN_CONFIDENCE}")
        if state.get("hallucinations"):
            reasons.append(f"Evidence verification failed for {state['hallucinations']}")
        decision = "APPROVED_AUTO" if not reasons else "PENDING_CLINICAL_REVIEW"
        return {"logic_satisfied": satisfied, "decision": decision, "route_reasons": reasons,
                "trace": step(state, "decide", {"decision": decision, "reasons": reasons})}

    def draft(state: PAState) -> PAState:
        crit = json.dumps(state["verified"])
        if state["decision"] == "APPROVED_AUTO":
            ask = ("Draft a concise prior authorization APPROVAL notice to the requesting provider. Include request id, service "
                   "(CPT), the policy id/version, each criterion met with the cited evidence, and that the authorization is valid "
                   "for 90 days. No PHI beyond patient id.")
        else:
            ask = ("Draft a REVIEWER BRIEF for a nurse/physician reviewer (not a letter to the provider). Sections: Summary; "
                   "Criteria table (criterion | status | evidence); Why escalated; Information to request from the provider "
                   "(specific documents). Do NOT recommend denial; the reviewer decides.")
        text = llm.invoke(f"{ask}\n\nRequest: {json.dumps(state['request'], default=str)}\nPolicy: {state['policy'].get('policy_id')} "
                          f"v{state['policy'].get('version')}\nCriteria assessment: {crit}\nEscalation reasons: {state['route_reasons']}\n"
                          f"Missing information noted: {state['evaluation'].get('missing_information')}").content
        return {"letter": text, "trace": step(state, "draft", {"chars": len(text)})}

    def persist(state: PAState) -> PAState:
        rid = state["request_id"]
        call_tool("log_agent_step", {"request_id": rid, "step": "graph_trace", "detail_json": json.dumps({"trace": state["trace"]}, default=str)})
        call_tool("record_determination", {
            "request_id": rid, "decision": state["decision"], "criteria_json": json.dumps(state["verified"]),
            "rationale": "; ".join(state["route_reasons"]) or "All policy criteria met with verified evidence",
            "letter_text": state["letter"], "model_endpoint": llm_endpoint,
            "confidence": float(state["evaluation"]["overall_confidence"]), "sla_due_ts": state["sla_due_ts"],
            "policy_id": str(state["policy"].get("policy_id") or ""), "policy_version": str(state["policy"].get("version") or ""),
            "mlflow_trace_id": _trace_id()})
        if state["decision"] == "PENDING_CLINICAL_REVIEW":
            call_tool("escalate_to_reviewer", {
                "request_id": rid, "priority": state["request"].get("urgency", "STANDARD"),
                "reason": "; ".join(state["route_reasons"]), "reviewer_brief": state["letter"], "sla_due_ts": state["sla_due_ts"]})
        return {"trace": step(state, "persist", {"ok": True})}

    g = StateGraph(PAState)
    for name, fn in [("intake", intake), ("gather_context", gather_context), ("retrieve_policy", retrieve_policy),
                     ("evaluate_criteria", evaluate_criteria), ("verify_evidence", verify_evidence), ("decide", decide),
                     ("draft", draft), ("persist", persist)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    for a, b in [("intake", "gather_context"), ("gather_context", "retrieve_policy"), ("retrieve_policy", "evaluate_criteria"),
                 ("evaluate_criteria", "verify_evidence"), ("verify_evidence", "decide"), ("decide", "draft"), ("draft", "persist")]:
        g.add_edge(a, b)
    g.add_edge("persist", END)
    return g.compile()
