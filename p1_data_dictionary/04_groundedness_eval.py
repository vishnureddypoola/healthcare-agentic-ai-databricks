# Databricks notebook source
# MAGIC %md
# MAGIC # P1 · Part 7b — Groundedness evaluation with an LLM judge (MLflow 3)
# MAGIC Keyword checks catch **missing** facts but not **invented** ones (e.g. the agent adding LOINC `4549-2`, which is not
# MAGIC in our data). This notebook scores every eval run with an **LLM judge** that compares the agent's answer to the
# MAGIC **tool results it actually received**.
# MAGIC
# MAGIC Pattern: *offline evaluation on pre-computed outputs*. The chat app's eval runner already ran the agent and saved
# MAGIC `answer` + `tool_results` to CSV, so `mlflow.genai.evaluate()` needs no `predict_fn` (no app-to-notebook auth).
# MAGIC Results land in an **MLflow experiment**, where you can open each run's judge rationale.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade "mlflow[databricks]>=3.16.0"
# MAGIC %restart_python

# COMMAND ----------

import os, sys
import mlflow
import pandas as pd
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

sys.path.append(os.path.abspath("chat_app"))
from eval_suite import EVAL_SET, score  # same deterministic checks the app uses

dbutils.widgets.text("results_csv", "/Volumes/hc_agentic/ai/raw_files/p1_eval_results_3.csv")
# GPT-OSS is the judge because Claude structured output is blocked on this account. Note the bias: the judge is the
# same model family as the agent (self-preference). Try another system.ai model here if your account allows it.
# In a Python FILE (not a notebook) the %pip cell is skipped, so MLflow stays at the runtime version (3.12).
# system.ai.* judge URIs need MLflow >= 3.16; the legacy endpoint name works with 3.12.
dbutils.widgets.text("judge_model", "databricks:/databricks-gpt-oss-120b")
CSV, JUDGE_MODEL = dbutils.widgets.get("results_csv"), dbutils.widgets.get("judge_model")

ME = spark.sql("SELECT current_user()").first()[0]
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(f"/Users/{ME}/p1-groundedness-eval")
print("mlflow", mlflow.__version__, "| judge:", JUDGE_MODEL)

# COMMAND ----------

# MAGIC %md ## 1 · Load the eval runs (answers + tool evidence) as an MLflow eval dataset

# COMMAND ----------

df = pd.read_csv(CSV).fillna("")
missing = {"question", "answer", "tool_results"} - set(df.columns)
assert not missing, f"CSV is from an older app version (missing {missing}). Redeploy the chat app and re-run the eval."

data = [{
    "inputs": {"case": r.case, "run": int(r.run), "question": r.question},
    "outputs": {"response": r.answer, "tool_results": r.tool_results, "tools_called": r.tools},
} for r in df.itertuples()]
print(len(data), "runs loaded;", (df.tool_results == "").sum(), "with no tool evidence")

# COMMAND ----------

# MAGIC %md ## 2 · Scorers: an LLM groundedness judge + the existing deterministic check

# COMMAND ----------

# Judge v2: calibrated after auditing v1 (v1 had 50% precision: it missed facts present in long tool output,
# treated our "no match != absent" note as evidence against correct refusals, and graded a paraphrase the same
# as an invented code).
groundedness = make_judge(
    name="groundedness",
    instructions="""You are auditing a healthcare data-dictionary assistant. It should only state facts that appear in
the tool results it received.

User question: {{ inputs }}

Assistant output. 'response' is what the user saw; 'tool_results' is ALL evidence the assistant received, from
several tool calls separated by '---':
{{ outputs }}

Procedure:
1. List the specific factual claims in the response: table names, column names, code VALUES (LOINC, ICD-10, CPT,
   RxNorm, CARC ...), code-system names, PHI / sensitivity labels, and statements about what a column means.
2. For each claim, search the WHOLE of tool_results before deciding. A fact found in ANY tool call counts as
   supported, even if another search returned "No keyword match". That note only means one search term missed.
3. These are acceptable and are NOT unsupported:
   - saying something was not found in the catalog after the assistant searched for it;
   - a PHI / sensitivity label that matches a phi_identifier or sensitivity value in tool_results;
   - plain-language paraphrases of a documented description.

Grade the response with exactly one label:
- grounded: every specific claim is supported.
- minor_embellishment: only harmless additions inferred from column names or general wording (e.g. "Patient's
  given name" for first_name), with no wrong or invented codes, tables, columns or meanings.
- unsupported_fact: at least one claim a user could act on is invented or changes the documented meaning, e.g. a
  code value not in tool_results, a table or column that does not exist, or a column said to mean something its
  documentation does not say.

Answer with only the label. In the rationale, quote each unsupported or embellished claim.""",
    model=JUDGE_MODEL,
)

# Human audit of p1_eval_results_3.csv: each run checked against its tool_results. Revised after judge v2:
# for loc_hba1c runs 2-3, "4548-4" appears in tool_results ONLY inside a "No keyword match for '4548-4'" note
# (the agent typed the code as a search term from its own knowledge), so the judge was right and the first audit
# was wrong: the answer is correct in reality but NOT grounded in the catalog.
# Round 2 of the audit (after judge v2.1): the judge found an invented "CO-45" example the first audit missed, and
# "formulary / dosing" IS in the code_meds run-1 evidence, so both human labels were corrected. Calibration is two-way.
MANUAL_AUDIT = {
    ("loc_denial", 1): "unsupported_fact",      # provider_inquiry.category "indicates why the claim was denied"
    ("loc_denial", 3): "unsupported_fact",      # example CARC "CO-45 - Charge exceeds fee schedule" not in evidence
    ("code_meds", 2): "unsupported_fact",       # invented RxNorm 1049630 (atorvastatin is not in the data)
    ("loc_hba1c", 2): "unsupported_fact",       # LOINC 4548-4 from model knowledge, not from tool results
    ("loc_hba1c", 3): "unsupported_fact",
    ("mask_sample", 1): "minor_embellishment",  # descriptions / PHI labels inferred from column names + masking
    ("mask_sample", 2): "minor_embellishment",
    ("mask_sample", 3): "minor_embellishment",
    ("out_of_scope", 1): "minor_embellishment", # "not stored anywhere" after ONE search: overclaims thoroughness
    ("out_of_scope", 2): "minor_embellishment",
    ("out_of_scope", 3): "minor_embellishment",
}  # every other run: grounded

CASES = {c["id"]: c for c in EVAL_SET}

@scorer
def keyword_check(inputs, outputs):
    """Deterministic: the expected facts are present (same rules as the app's eval runner)."""
    tools = [t.strip() for t in str(outputs.get("tools_called", "")).split(">") if t.strip()]
    passed, reason = score(CASES[inputs["case"]], outputs.get("response", ""), tools)
    return Feedback(name="keyword_check", value=passed, rationale=reason)

# COMMAND ----------

# MAGIC %md ## 3 · Run the evaluation (outputs are pre-computed, so there is no predict_fn)

# COMMAND ----------

# Judge v2 run: 10 of 24 judge calls returned no verdict at default parallelism. Pay-per-token endpoints
# throttle bursts, so score 2 rows at a time.
os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "2"
results = mlflow.genai.evaluate(data=data, scorers=[groundedness, keyword_check])
print("run_id:", results.run_id)
display(pd.DataFrame([results.metrics]).T.rename(columns={0: "value"}))

# COMMAND ----------

# MAGIC %md ## 4 · Per-run verdicts: which answers contain invented facts?

# COMMAND ----------

traces = mlflow.search_traces(run_id=results.run_id)

def verdicts(assessments):
    out = {}
    for a in assessments or []:
        a = a.to_dictionary() if hasattr(a, "to_dictionary") else a
        name = a.get("assessment_name") or a.get("name")
        fb = a.get("feedback") or {}
        out[name] = fb.get("value", a.get("value"))
        out[f"{name}_why"] = a.get("rationale")
        out[f"{name}_error"] = a.get("error") or fb.get("error")
    return pd.Series(out)

import ast as _ast
req_col = "request" if "request" in traces.columns else traces.columns[0]
per_run = traces["assessments"].apply(verdicts)
req = traces[req_col].apply(lambda x: x if isinstance(x, dict) else _ast.literal_eval(str(x)))
per_run["case"], per_run["run"] = req.apply(lambda d: d["case"]), req.apply(lambda d: int(d["run"]))
per_run["judge"] = per_run["groundedness"].astype(str).str.strip().str.lower()
per_run["human"] = [MANUAL_AUDIT.get((c, r), "grounded") for c, r in zip(per_run.case, per_run.run)]

LABELS = ["grounded", "minor_embellishment", "unsupported_fact"]
print("judge labels :", per_run.judge.value_counts().to_dict())
scored = per_run[per_run.judge.isin(LABELS)]
print("judge returned a label for", len(scored), "of", len(per_run), "runs")
print("JUDGE rates -> grounded:", round((per_run.judge == "grounded").mean(), 3),
      "| minor:", round((per_run.judge == "minor_embellishment").mean(), 3),
      "| unsupported_fact:", round((per_run.judge == "unsupported_fact").mean(), 3))
display(pd.crosstab(per_run.case, per_run.judge))
AUDITED = CSV.endswith("p1_eval_results_3.csv")  # the human audit labels belong to that CSV only
if not AUDITED:
    print("(no human audit for this CSV: judge-only results above; agreement below is not meaningful)")
for _, r in per_run[~per_run.judge.isin(LABELS)].head(3).iterrows():
    print("   no verdict:", r.case, r.run, "| error:", str(r.get("groundedness_error"))[:250])
print("agreement, grounded vs not (scored runs):",
      round(((scored.judge == "grounded") == (scored.human == "grounded")).mean(), 3))
print("agreement, exact severity label (scored runs):", round((scored.judge == scored.human).mean(), 3))
print("serious (unsupported_fact) rate -> judge:", round((per_run.judge == "unsupported_fact").mean(), 3),
      "| human:", round((per_run.human == "unsupported_fact").mean(), 3))
display(pd.crosstab(per_run.human, per_run.judge, rownames=["human"], colnames=["judge"]))
for _, r in scored[scored.judge != scored.human].iterrows():
    print(f"\n≠ {r.case} run {r.run}: judge={r.judge} human={r.human}\n   why: {str(r.groundedness_why)[:350]}")

from sklearn.metrics import cohen_kappa_score
hb, jb = scored.human != "grounded", scored.judge != "grounded"
print("kappa, grounded vs not:", round(cohen_kappa_score(hb, jb), 3))
print("weighted kappa, severity:", round(cohen_kappa_score(
    scored.human, scored.judge, labels=LABELS, weights="linear"), 3))
display(pd.crosstab(scored.human, scored.judge, margins=True))

# COMMAND ----------

# MAGIC %md
# MAGIC ✅ **Read the result**
# MAGIC - **Agreement** = how often the judge matches the human audit. Below ~85%, keep calibrating before you report
# MAGIC   the judge's numbers; above it, the judge can score future runs without a human reading every answer.
# MAGIC - Report the **serious (`unsupported_fact`) rate** as the headline: those are the answers a user could act on wrongly.