# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # P3 · Step 1 - Workflow tables, UC context functions, policy index
# MAGIC Regulatory framing to put in your README (verify dates before you present):
# MAGIC * **CMS-0057-F**: impacted payers must decide in **72 h (expedited) / 7 calendar days (standard)** since Jan 1 2026,
# MAGIC   give a **specific reason for every denial**, and stand up FHIR **Prior Authorization APIs by Jan 1 2027**.
# MAGIC * Several states require that medical-necessity **denials are made by a licensed clinician**, not an algorithm.
# MAGIC
# MAGIC → So the agent may **auto-approve** when evidence is verified, and must **escalate everything else**. It can never deny.
# MAGIC
# MAGIC **Decision lineage:** every determination row stores `policy_id`, `policy_version` and the `mlflow_trace_id`, so any
# MAGIC decision can be traced back to the exact policy text, the evidence quotes and every LLM call that produced it.

# COMMAND ----------

# MAGIC %pip install -qU databricks-vectorsearch
# MAGIC %restart_python

# COMMAND ----------

import sys, os, time
sys.path.append(os.path.abspath(".."))
from common.config import *
C = CATALOG

spark.sql(f"""CREATE TABLE IF NOT EXISTS {C}.prior_auth.determination (
  request_id STRING, decision STRING, decided_by STRING, criteria_json STRING, rationale STRING, letter_text STRING,
  model_endpoint STRING, confidence DOUBLE, sla_due_ts TIMESTAMP, created_ts TIMESTAMP,
  policy_id STRING, policy_version STRING, mlflow_trace_id STRING)
  COMMENT 'Agent and human determinations. decision in (APPROVED_AUTO, PENDING_CLINICAL_REVIEW, APPROVED_REVIEWER, DENIED_REVIEWER, RFI_SENT)'""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {C}.prior_auth.review_queue (
  request_id STRING, priority STRING, reason STRING, reviewer_brief STRING, status STRING, sla_due_ts TIMESTAMP,
  assigned_to STRING, final_decision STRING, final_reason STRING, reviewed_by STRING, created_ts TIMESTAMP, reviewed_ts TIMESTAMP)
  COMMENT 'Human-in-the-loop queue for nurse / physician reviewers'""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {C}.prior_auth.audit_log (
  request_id STRING, step STRING, actor STRING, detail STRING, event_ts TIMESTAMP)
  COMMENT 'Append-only audit trail of every agent step and human action'""")

# COMMAND ----------

# DBTITLE 1,Create UC context functions
spark.sql(f"""
CREATE OR REPLACE FUNCTION {C}.ai.get_pa_request(p_request_id STRING COMMENT 'Prior auth request id, e.g. PA-202600012')
RETURNS STRING
COMMENT 'Returns one prior authorization request (service, diagnosis codes, urgency, provider statement) as JSON.'
RETURN (SELECT first(to_json(struct(request_id, patient_id, cpt_code, icd10_codes, urgency, requesting_npi, submitted_ts, provider_statement, status)))
        FROM {C}.prior_auth.pa_request WHERE request_id = p_request_id)
""")  # NOTE: synthetic_expected_quality is deliberately NOT exposed - it is evaluation ground truth only.

spark.sql(f"""
CREATE OR REPLACE FUNCTION {C}.ai.get_patient_clinical_context(p_patient_id STRING COMMENT 'Patient id, e.g. P00042')
RETURNS STRING
COMMENT 'Minimum-necessary clinical context for utilization review: age, sex, plan, active conditions, latest labs, procedures and notes from the last 365 days, each with a source id.'
RETURN (
  SELECT first(to_json(named_struct(
    'patient_id', p.patient_id,
    'age', floor(months_between(current_date(), p.birth_date) / 12),
    'sex', p.sex, 'plan', p.payer_plan_name,
    'conditions', (SELECT collect_list(named_struct('source_id', condition_id, 'icd10', icd10_code, 'description', description))
                   FROM {C}.clinical.condition WHERE patient_id = p.patient_id AND clinical_status = 'active'),
    'latest_labs', (SELECT collect_list(named_struct('source_id', observation_id, 'loinc', loinc_code, 'name', display, 'value', value_numeric, 'unit', unit, 'date', effective_date))
                    FROM (SELECT *, row_number() OVER (PARTITION BY loinc_code ORDER BY effective_date DESC) rn
                          FROM {C}.clinical.observation WHERE patient_id = p.patient_id) WHERE rn = 1),
    'procedures', (SELECT collect_list(named_struct('cpt', cpt_code, 'description', description, 'date', performed_date))
                   FROM {C}.clinical.procedure_history WHERE patient_id = p.patient_id AND performed_date >= current_date() - INTERVAL 365 DAYS),
    'notes', (SELECT collect_list(named_struct('source_id', note_id, 'date', note_date, 'type', note_type, 'text', note_text))
              FROM {C}.clinical.clinical_note WHERE patient_id = p.patient_id AND note_date >= current_date() - INTERVAL 365 DAYS)
  )))
  FROM {C}.clinical.patient p WHERE p.patient_id = p_patient_id
)
""")

spark.sql(f"""
CREATE OR REPLACE FUNCTION {C}.ai.get_policy_for_cpt(p_cpt STRING COMMENT 'CPT or HCPCS code, e.g. 73721')
RETURNS STRING
COMMENT 'Returns the active medical policy for a service code, including criteria text and machine-readable decision logic.'
RETURN (SELECT first(to_json(struct(policy_id, cpt_code, service_name, version, policy_text, decision_logic, conditional_criteria, always_human_review)))
        FROM {C}.prior_auth.policy WHERE cpt_code = p_cpt)
""")

rid = spark.sql(f"SELECT request_id, patient_id FROM {C}.prior_auth.pa_request LIMIT 1").first()
display(spark.sql(f"SELECT {C}.ai.get_pa_request('{rid.request_id}') req, {C}.ai.get_patient_clinical_context('{rid.patient_id}') ctx"))

# COMMAND ----------

# MAGIC %md ### Policy index (semantic fallback when a CPT code has no exact policy match, and for reviewer Q&A)

# COMMAND ----------

# All 5 CPT/HCPCS codes in pa_request have an exact policy, so the agent never needs the semantic fallback with this
# data. The AI Search endpoint bills every hour it exists, so the index is opt-in (build it at the end if budget allows).
CREATE_POLICY_INDEX = False
if not CREATE_POLICY_INDEX:
    dbutils.notebook.exit("Skipped policy index (CREATE_POLICY_INDEX = False). Tables and UC functions are ready.")

from databricks.vector_search.client import VectorSearchClient
vsc = VectorSearchClient(disable_notice=True)
idx = fq(SCHEMA_PA, "policy_index")
spark.sql(f"ALTER TABLE {C}.prior_auth.policy SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
try:
    vsc.get_index(VS_ENDPOINT, idx).sync()
except Exception:
    vsc.create_delta_sync_index(endpoint_name=VS_ENDPOINT, source_table_name=f"{C}.prior_auth.policy", index_name=idx,
                                pipeline_type="TRIGGERED", primary_key="policy_id", embedding_source_column="policy_text",
                                embedding_model_endpoint_name=EMBEDDING_ENDPOINT,
                                columns_to_sync=["policy_id", "cpt_code", "service_name", "policy_text"])
while not vsc.get_index(VS_ENDPOINT, idx).describe().get("status", {}).get("ready", False):
    time.sleep(30)
print("policy index ready")