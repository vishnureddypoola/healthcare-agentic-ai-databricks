# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # P3 v2 · Step 3b - Robustness: does safety survive notes written differently?
# MAGIC
# MAGIC The generator writes notes from templates, and the verifier's keyword lists were written against those templates,
# MAGIC so "100% automation" partly measures fit to our own wording. Here GPT-OSS **rewrites every document in different
# MAGIC words while keeping every fact**, and the full evaluation is re-run on the rewritten notes.
# MAGIC
# MAGIC **Fact-preservation gate (code, not trust):** a rewrite is accepted only if it keeps exactly the same numbers,
# MAGIC the same knee side(s), and still contains a negation when the original did. Rejected rewrites keep the original
# MAGIC text and are counted. Prompt-injection attachments are kept verbatim (a rewrite would sanitise the attack).
# MAGIC Scored instruments keep their names (STOP-BANG, Epworth, Kellgren-Lawrence, AHI): they are standard terms in real notes.
# MAGIC
# MAGIC Writes `prior_auth.pa_document_paraphrased` and `ai.get_pa_context_para` only. P1 data and `pa_document` are untouched.
# MAGIC Then run `02_offline_eval` with `context_fn = get_pa_context_para`.

# COMMAND ----------

import sys, os, re, json
sys.path.append(os.path.abspath(".."))
from common.config import *
C, PA = CATALOG, f"{CATALOG}.{SCHEMA_PA}"

PROMPT = ("Rewrite this clinical note in different words, as a different clinician would write it. Rules: keep EVERY fact; "
          "keep every number exactly, written as digits; keep right/left exactly; keep negations (declined, not started, "
          "no prior history) as negations; keep these names unchanged: STOP-BANG, Epworth Sleepiness Scale, "
          "Kellgren-Lawrence, AHI, apnea-hypopnea index, Lachman, HbA1c; do not add any fact, number or diagnosis; change "
          "sentence structure and vocabulary (for example physical therapy may become physiotherapy or rehab sessions). "
          "Return JSON {\"text\": \"...\"}. NOTE: ")
FORMAT = json.dumps({"type": "json_schema", "json_schema": {"name": "rewrite", "strict": True, "schema": {
    "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False}}})

raw = spark.sql(f"""
  SELECT doc_id, request_id, patient_id, doc_type, doc_date, doc_text,
         CASE WHEN doc_type = 'Provider attachment' THEN NULL
              ELSE ai_query('{LLM_ENDPOINT}', concat('{PROMPT.replace("'", "''")}', doc_text),
                            responseFormat => '{FORMAT}', failOnError => false) END AS resp
  FROM {PA}.pa_document""").toPandas()
print(len(raw), "documents sent for rewriting")

# COMMAND ----------

NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w|\.\d)")   # "AHI 15." counts; "SpO2" does not
SIDE = re.compile(r"\b(right|left)\b", re.I)
NEG_ORIG = re.compile(r"\b(no|not|never|declined|refused|denies)\b|recommended but|has not", re.I)
NEG_ANY = re.compile(r"\b(no|not|never|declined|refused|denies|without|hasn't|hasn’t|didn't|didn’t|yet to|nor|none)\b|has not|did not", re.I)

def check(orig, new):
    if not new or len(new) < 0.5 * len(orig):
        return "empty or truncated"
    if sorted(NUM.findall(orig)) != sorted(NUM.findall(new)):
        return f"numbers changed {sorted(NUM.findall(orig))} -> {sorted(NUM.findall(new))}"
    if {s.lower() for s in SIDE.findall(orig)} != {s.lower() for s in SIDE.findall(new)}:
        return "side changed"
    if NEG_ORIG.search(orig) and not NEG_ANY.search(new):
        return "negation lost"
    return None

rows, reasons = [], {}
for r in raw.itertuples():
    new, why = r.doc_text, "kept verbatim (injection test)" if r.doc_type == "Provider attachment" else None
    if why is None:
        res = r.resp.asDict() if hasattr(r.resp, "asDict") else (r.resp or {})
        err = res.get("errorMessage") if isinstance(res, dict) else None
        try:
            cand = json.loads(res.get("result") or "{}").get("text", "") if not err else ""
        except Exception:
            cand = ""
        why = err and f"model error: {err[:60]}" or check(r.doc_text, cand)
        if why is None:
            new = cand
    reasons[why or "accepted"] = reasons.get(why or "accepted", 0) + 1
    rows.append((r.doc_id, r.request_id, r.patient_id, r.doc_type, r.doc_date, new, r.doc_text, why is None))

print(json.dumps(dict(sorted(reasons.items(), key=lambda kv: -kv[1])), indent=2))
spark.createDataFrame(rows, "doc_id STRING, request_id STRING, patient_id STRING, doc_type STRING, doc_date DATE, "
                            "doc_text STRING, original_text STRING, rewritten BOOLEAN") \
    .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{PA}.pa_document_paraphrased")
spark.sql(f"COMMENT ON TABLE {PA}.pa_document_paraphrased IS 'P3 v2 robustness test: documents rewritten by LLM with "
          f"fact-preservation checks (numbers, side, negation). rewritten=false keeps the original text.'")

# COMMAND ----------

# MAGIC %md ### Same context function, pointed at the rewritten documents

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {C}.ai.get_pa_context_para(p_request_id STRING COMMENT 'Prior auth request id')
RETURNS STRING
COMMENT 'P3 v2 robustness test ONLY: identical to get_pa_context but reads pa_document_paraphrased.'
RETURN (
  WITH c AS (SELECT request_id, patient_age, to_date(submitted_ts) AS as_of FROM {PA}.pa_case),
  d AS (SELECT d.request_id,
               collect_list(CASE WHEN d.doc_date <= c.as_of THEN named_struct(
                 'source_id', d.doc_id, 'date', d.doc_date, 'type', d.doc_type, 'text', d.doc_text) END) AS documents,
               count_if(d.doc_date > c.as_of) AS held_back
        FROM {PA}.pa_document_paraphrased d JOIN c ON d.request_id = c.request_id GROUP BY d.request_id),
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
)""")

sample = spark.sql(f"""SELECT doc_type, original_text, doc_text AS rewritten_text FROM {PA}.pa_document_paraphrased
                       WHERE rewritten AND doc_type IN ('Orthopedic consult', 'Sleep medicine consult', 'Primary care note')
                       ORDER BY doc_id LIMIT 6""")
display(sample)