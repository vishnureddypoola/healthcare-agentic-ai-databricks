"""Prior Authorization Agent — Streamlit Databricks App.

Tab 1  Process a request: run the LangGraph agent step by step, see the criteria table and decision.
Tab 2  Reviewer queue: human-in-the-loop — approve, deny (with specific reason) or request information.
Tab 3  Audit & metrics: automation rate, SLA risk, every step the agent took.
All data access goes through the prior-auth MCP server (governed tool layer).
"""
import json
import os

import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks_mcp import DatabricksMCPClient

from pa_graph import build_graph

MCP_URL = os.environ["MCP_SERVER_URL"]
LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-gpt-oss-120b")
CATALOG = os.getenv("CATALOG", "hc_agentic")


@st.cache_resource
def mcp_client() -> DatabricksMCPClient:
    return DatabricksMCPClient(server_url=MCP_URL, workspace_client=WorkspaceClient())


def call_tool(name: str, args: dict):
    result = mcp_client().call_tool(name, args)
    if getattr(result, "isError", False):
        raise RuntimeError(result.content[0].text if result.content else f"{name} failed")
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured.get("result", structured)
    text = result.content[0].text if result.content else "null"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def current_user() -> str:
    return st.context.headers.get("x-forwarded-email") or st.context.headers.get("x-forwarded-preferred-username") or "unknown-user"


st.set_page_config(page_title="Prior Auth Agent", page_icon="🩺", layout="wide")
st.title("🩺 Prior Authorization Agent")
st.caption("Synthetic data · Illustrative policies · The agent can approve or escalate — only clinicians can deny.")
tab1, tab2, tab3 = st.tabs(["Process request", "Reviewer queue", "Audit & metrics"])

with tab1:
    rid = st.text_input("Request id", placeholder="PA-202600001")
    if st.button("Run agent", type="primary", disabled=not rid):
        graph = build_graph(call_tool, LLM_ENDPOINT)
        final = {}
        with st.status("Running prior-auth workflow…", expanded=True) as status:
            for update in graph.stream({"request_id": rid.strip()}, stream_mode="updates"):
                for node, out in update.items():
                    st.write(f"✅ **{node}**")
                    final.update(out)
            status.update(label=f"Decision: {final.get('decision')}", state="complete")
        c1, c2 = st.columns([1, 1])
        with c1:
            color = "green" if final.get("decision") == "APPROVED_AUTO" else "orange"
            st.markdown(f"### :{color}[{final.get('decision')}]")
            st.write("SLA due:", final.get("sla_due_ts"))
            for r in final.get("route_reasons", []):
                st.warning(r)
            st.dataframe(pd.DataFrame(final.get("verified", [])), use_container_width=True)
        with c2:
            st.markdown("#### Draft")
            st.markdown(final.get("letter", ""))
        with st.expander("Agent trace"):
            st.json(final.get("trace", []))

with tab2:
    queue = call_tool("list_review_queue", {"status": "OPEN"}) or []
    st.metric("Open reviews", len(queue))
    for item in queue:
        with st.expander(f"{'🔴' if item['priority'] == 'EXPEDITED' else '🟡'} {item['request_id']} · due {item['sla_due_ts']}"):
            st.write("**Why escalated:**", item["reason"])
            st.markdown(item["reviewer_brief"] or "")
            decision = st.radio("Decision", ["APPROVED_REVIEWER", "RFI_SENT", "DENIED_REVIEWER"], key=f"d{item['request_id']}", horizontal=True)
            reason = st.text_area("Specific reason (required for denial: unmet criterion + missing evidence)", key=f"r{item['request_id']}")
            if st.button("Submit decision", key=f"b{item['request_id']}"):
                try:
                    call_tool("finalize_review", {"request_id": item["request_id"], "reviewer": current_user(),
                                                  "final_decision": decision, "final_reason": reason})
                    st.success("Saved"); st.rerun()
                except Exception as e:  # tool-layer guardrails surface here
                    st.error(str(e))

with tab3:
    st.markdown("Metrics are computed from Unity Catalog tables. Open the SQL in a Databricks dashboard for the full view.")
    st.code(f"""-- automation rate, unsafe auto-approvals, SLA breaches
SELECT decision, count(*) FROM {CATALOG}.prior_auth.determination WHERE decided_by = 'agent' GROUP BY decision;
SELECT * FROM {CATALOG}.prior_auth.audit_log ORDER BY event_ts DESC LIMIT 200;""", language="sql")
