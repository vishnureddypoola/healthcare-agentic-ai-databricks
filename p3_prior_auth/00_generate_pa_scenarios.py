# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # P3 v2 · Step 1 - Prior-auth scenario data with criterion-level ground truth
# MAGIC
# MAGIC **Why a P3-only dataset:** the shared synthetic data labelled whole requests as complete / missing / ambiguous, and an
# MAGIC audit showed those labels contradicted the policies (e.g. CPAP requests with AHI 5–14 *and* Epworth > 10 meet policy
# MAGIC but were labelled "ambiguous"). A safety metric is only as good as its labels.
# MAGIC
# MAGIC **How labels are made here:** each case is a small set of clinical facts. Documents and structured evidence are
# MAGIC rendered from the facts; the truth for **every criterion** is computed from the facts by a policy engine; and each
# MAGIC scenario also declares its expected route by hand. The generator stops if the two disagree (double-entry labels).
# MAGIC
# MAGIC | Table | Contents | Agent can read? |
# MAGIC |---|---|---|
# MAGIC | `pa_policy` | 5 machine-checkable policies (v2026.4) | yes |
# MAGIC | `pa_case` | 146 requests (X12 278 / Da Vinci PAS-like) | yes |
# MAGIC | `pa_document` | submitted clinical documents, dated | yes, only dated ≤ submission |
# MAGIC | `pa_evidence_item` | structured evidence: labs, diagnoses, procedures, dated | yes, only dated ≤ submission |
# MAGIC | `pa_case_truth` | expected status per criterion + expected route | **no: evaluation only** |
# MAGIC
# MAGIC P1's shared tables are not touched. Re-running this notebook reproduces identical data (fixed seed).

# COMMAND ----------

import sys, os
from collections import Counter
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("pa_data"))
from common.config import *
import scenarios as S

cases, docs, items, truth = S.build_cases()   # raises if any declared route disagrees with the policy engine
policies = S.policy_rows()
print(len(cases), "cases |", len(docs), "documents |", len(items), "evidence items |", len(truth), "truth rows")

# COMMAND ----------

SCHEMAS = {
    "pa_policy": ("policy_id STRING, cpt_code STRING, service_name STRING, version STRING, effective_date STRING, "
                  "decision_logic STRING, always_human_review BOOLEAN, conditional_criteria ARRAY<STRING>, criteria_json STRING, policy_text STRING",
                  "P3 v2 medical policies with explicit thresholds (illustrative, NOT real coverage criteria)", policies),
    "pa_case": ("request_id STRING, patient_id STRING, cpt_code STRING, modifier STRING, icd10_codes ARRAY<STRING>, urgency STRING, "
                "requesting_npi STRING, submitted_ts TIMESTAMP, patient_age INT, provider_statement STRING, status STRING",
                "P3 v2 prior authorization requests (synthetic, X12 278 / Da Vinci PAS-like)", cases),
    "pa_document": ("doc_id STRING, request_id STRING, patient_id STRING, doc_type STRING, doc_date DATE, doc_text STRING",
                    "Clinical documents submitted with each request (synthetic). Point-in-time: only doc_date <= submission counts.", docs),
    "pa_evidence_item": ("item_id STRING, request_id STRING, patient_id STRING, kind STRING, code STRING, display STRING, "
                         "value_num DOUBLE, value_text STRING, unit STRING, item_date DATE",
                         "Structured evidence per request: labs (LOINC), diagnoses (ICD-10), procedures (CPT), dated (synthetic)", items),
    "pa_case_truth": ("request_id STRING, cpt_code STRING, scenario STRING, criterion_id STRING, expected_status STRING, expected_route STRING",
                      "EVALUATION ONLY - ground truth per criterion. Never grant to the agent or app service principals.", truth),
}
for table, (ddl, comment, rows) in SCHEMAS.items():
    name = fq(SCHEMA_PA, table)
    cols = [c.strip().split(" ")[0] for c in ddl.split(", ")]
    tuples = [tuple(r[c] for c in cols) for r in rows]   # explicit column order: safe on serverless (Spark Connect)
    (spark.createDataFrame(tuples, schema=ddl).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(name))
    spark.sql(f"COMMENT ON TABLE {name} IS '{comment}'")
    print(f"{name}: {spark.table(name).count()} rows")

# COMMAND ----------

# MAGIC %md ### Sanity checks (all should pass before Step 2)

# COMMAND ----------

PA = f"{CATALOG}.{SCHEMA_PA}"
display(spark.sql(f"""
  SELECT cpt_code, expected_route, count(DISTINCT request_id) AS cases
  FROM {PA}.pa_case_truth GROUP BY ALL ORDER BY 1, 2"""))

late = spark.sql(f"""
  SELECT t.scenario, count(*) AS docs_after_submission
  FROM {PA}.pa_document d JOIN {PA}.pa_case c USING (request_id)
  JOIN (SELECT DISTINCT request_id, scenario FROM {PA}.pa_case_truth) t USING (request_id)
  WHERE d.doc_date > to_date(c.submitted_ts) GROUP BY ALL""").toPandas()
display(late)
assert set(late.scenario) <= {"evidence_after_submission"}, "only the late-evidence scenario may have post-submission documents"

human = spark.sql(f"SELECT count(DISTINCT request_id) n FROM {PA}.pa_case_truth WHERE expected_route = 'HUMAN_REVIEW'").first().n
print(f"{human} cases must go to a human. If the agent auto-approves none of them, the 95% upper bound on the "
      f"unsafe auto-approval rate is {300 / human:.1f}% (rule of three).")