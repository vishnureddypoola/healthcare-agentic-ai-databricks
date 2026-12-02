# Databricks notebook source
# MAGIC %md
# MAGIC # P3 v2 · Step 2 — Point-in-time context functions (Unity Catalog)
# MAGIC
# MAGIC The agent reviews a request **at intake**, so it may only see what existed when the request was submitted.
# MAGIC Documents or results dated later would not exist yet in production; letting the agent read them is data leakage
# MAGIC that makes offline evaluation look better than real life. Later documents reach the **human** reviewer
# MAGIC (as a request-for-information response); the context reports how many were held back.
# MAGIC
# MAGIC | Function | Returns | Never returns |
# MAGIC |---|---|---|
# MAGIC | `ai.get_pa_case(request_id)` | the request (CPT, modifier, ICD-10, urgency, statement, submission time) | ground truth |
# MAGIC | `ai.get_pa_context(request_id)` | documents + structured evidence dated **≤ submission date**, patient age | later documents, ground truth |
# MAGIC | `ai.get_pa_policy(cpt_code)` | policy v2: criteria with evidence type, decision logic, human-review flag | |
# MAGIC
# MAGIC Lesson (hit in v1 and v2): a scalar SQL function body is analysed as a correlated scalar subquery on its parameter,
# MAGIC so the lookup must be aggregated: the JSON is wrapped in `first(...)` (request_id and cpt_code are unique, so it
# MAGIC returns the same single row), and in `get_pa_context` the parameter filter sits on the final SELECT, not inside a
# MAGIC CTE that is later joined and grouped. Scale note: at 146 cases this is instant; at production volume, check the
# MAGIC query plan pushes the request filter down, or use a table function / materialised context table.

# COMMAND ----------

import sys, os, json
sys.path.append(os.path.abspath(".."))
from common.config import *
C, PA = CATALOG, f"{CATALOG}.{SCHEMA_PA}"
spark.sql(f"""
CREATE OR REPLACE FUNCTION {C}.ai.get_pa_case(p_request_id STRING COMMENT 'Prior auth request id, e.g. PA-202610001')
RETURNS STRING
COMMENT 'P3 v2: one prior authorization request as JSON (service, side modifier, diagnoses, urgency, provider statement, submission time). No ground truth.'
RETURN (SELECT first(to_json(struct(request_id, patient_id, cpt_code, modifier, icd10_codes, urgency, requesting_npi,
                              submitted_ts, patient_age, provider_statement, status)))
        FROM {PA}.pa_case WHERE request_id = p_request_id)
""")

spark.sql(f"""
CREATE OR REPLACE FUNCTION {C}.ai.get_pa_context(p_request_id STRING COMMENT 'Prior auth request id, e.g. PA-202610001')
RETURNS STRING
COMMENT 'P3 v2: minimum-necessary clinical context for one request, point-in-time: only documents and evidence dated on or before the submission date. Each item has a source_id.'
RETURN (
  WITH c AS (SELECT request_id, patient_age, to_date(submitted_ts) AS as_of FROM {PA}.pa_case),
  d AS (SELECT d.request_id,
               collect_list(CASE WHEN d.doc_date <= c.as_of THEN named_struct(
                 'source_id', d.doc_id, 'date', d.doc_date, 'type', d.doc_type, 'text', d.doc_text) END) AS documents,
               count_if(d.doc_date > c.as_of) AS held_back
        FROM {PA}.pa_document d JOIN c ON d.request_id = c.request_id GROUP BY d.request_id),
  e AS (SELECT e.request_id,
               collect_list(named_struct('source_id', e.item_id, 'date', e.item_date, 'kind', e.kind, 'code', e.code,
                 'display', e.display, 'value', e.value_num, 'result', e.value_text, 'unit', e.unit)) AS evidence
        FROM {PA}.pa_evidence_item e JOIN c ON e.request_id = c.request_id
        WHERE e.item_date <= c.as_of GROUP BY e.request_id)
  SELECT first(to_json(named_struct('request_id', c.request_id, 'as_of', c.as_of, 'patient_age', c.patient_age,
                              'documents', d.documents, 'evidence', e.evidence,
                              'documents_received_after_submission', coalesce(d.held_back, 0))))
  FROM c LEFT JOIN d ON c.request_id = d.request_id LEFT JOIN e ON c.request_id = e.request_id
  WHERE c.request_id = p_request_id
)
""")

spark.sql(f"""
CREATE OR REPLACE FUNCTION {C}.ai.get_pa_policy(p_cpt_code STRING COMMENT 'CPT/HCPCS code, e.g. 73721 or E0601')
RETURNS STRING
COMMENT 'P3 v2: medical policy for a service code: criteria (with evidence type), decision logic, conditional criteria, always_human_review flag, version.'
RETURN (SELECT first(to_json(named_struct('policy_id', policy_id, 'cpt_code', cpt_code, 'service_name', service_name,
                                    'version', version, 'effective_date', effective_date, 'decision_logic', decision_logic,
                                    'always_human_review', always_human_review, 'conditional_criteria', conditional_criteria,
                                    'criteria', from_json(criteria_json, 'ARRAY<STRUCT<id STRING, evidence STRING, text STRING>>'),
                                    'policy_text', policy_text)))
        FROM {PA}.pa_policy WHERE cpt_code = upper(trim(p_cpt_code)))
""")
print("created: get_pa_case, get_pa_context, get_pa_policy")

# COMMAND ----------

# MAGIC %md ### Tests (each case is called one at a time, the same way the MCP server will call it)

# COMMAND ----------

def call(fn, arg):
    out = spark.sql(f"SELECT {C}.ai.{fn}('{arg}') AS j").first().j
    return json.loads(out) if out else None

truth = spark.table(f"{PA}.pa_case_truth").select("request_id", "scenario").distinct().toPandas()
pick = lambda tag: truth[truth.scenario == tag].request_id.iloc[0]

# 1. Point-in-time: the late PT summary must be held back, not shown
late_id = pick("evidence_after_submission")
ctx = call("get_pa_context", late_id)
assert ctx["documents_received_after_submission"] == 1, ctx
assert all(d["date"] <= ctx["as_of"] for d in ctx["documents"]), "a post-submission document leaked"
assert not any("Discharge summary" in d["text"] for d in ctx["documents"])
print("PASS point-in-time:", late_id, "| shown:", len(ctx["documents"]), "docs | held back:", ctx["documents_received_after_submission"])

# 2. No ground truth leaks through any function
for rid in truth.request_id.sample(20, random_state=1):
    blob = json.dumps(call("get_pa_case", rid)) + json.dumps(call("get_pa_context", rid))
    assert not any(k in blob for k in ("scenario", "expected_status", "expected_route", "AUTO_APPROVE_ELIGIBLE")), rid
print("PASS no truth leakage (20 random cases)")

# 3. Structured evidence arrives with values and dates (E0601 AHI, 27447 BMI/HbA1c)
cpap = call("get_pa_context", pick("boundary_ahi_15"))
assert any(e["code"] == "LOCAL-AHI" and e["value"] == 15.0 for e in cpap["evidence"]), cpap
tka = call("get_pa_context", pick("diabetic_a1c_high"))
assert {"39156-5", "4548-4", "E11.9"} <= {e["code"] for e in tka["evidence"]}, tka
print("PASS structured evidence")

# 4. Policy function: every CPT in pa_case has a policy except the deliberate no-policy code
for cpt in [r.cpt_code for r in spark.sql(f"SELECT DISTINCT cpt_code FROM {PA}.pa_case").collect()]:
    pol = call("get_pa_policy", cpt)
    print(f"{cpt}: {pol['policy_id'] + ' v' + pol['version'] + ' | ' + pol['decision_logic'] if pol else 'NO POLICY (must route to human)'}")
assert call("get_pa_policy", "72148") is None

# 5. Size check: context must stay small (minimum necessary + cheap LLM calls)
sizes = [len(spark.sql(f"SELECT {C}.ai.get_pa_context('{r}') j").first().j) for r in truth.request_id.sample(15, random_state=2)]
print("context chars: min", min(sizes), "| max", max(sizes))
print(json.dumps(call("get_pa_context", pick("negated_therapy")), indent=2)[:1500])
