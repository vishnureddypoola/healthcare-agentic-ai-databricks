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
dbutils.widgets.text("judge_model", "databricks:/system.ai.gpt-oss-120b")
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
    "inputs": {"case": r.case, "question": r.question},
    "outputs": {"response": r.answer, "tool_results": r.tool_results, "tools_called": r.tools},
} for r in df.itertuples()]
print(len(data), "runs loaded;", (df.tool_results == "").sum(), "with no tool evidence")

# COMMAND ----------

# MAGIC %md ## 2 · Scorers: an LLM groundedness judge + the existing deterministic check

# COMMAND ----------

groundedness = make_judge(
    name="groundedness",
    instructions="""You are auditing a healthcare data-dictionary assistant. It may ONLY state facts that appear in the
tool results it received; it must not add knowledge of its own.

User question: {{ inputs }}

Assistant output. 'response' is what the user saw; 'tool_results' is the evidence the assistant received:
{{ outputs }}

Check every SPECIFIC factual claim in the response: table names, column names, code values (LOINC, ICD-10, CPT,
CARC ...), code-system names, PHI / sensitivity classifications, and column descriptions.
- A claim is supported if it appears in, or follows directly from, tool_results.
- Formatting, generic wording, and statements that something was not found are fine.
- tool_results may be truncated at 12,000 characters; if a claim could be in the truncated part, do not count it.

Answer 'yes' if every specific claim is supported, or 'no' if any claim is not.
In the rationale, list each unsupported claim verbatim.""",
    model=JUDGE_MODEL,
)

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
    return pd.Series(out)

req_col = "request" if "request" in traces.columns else traces.columns[0]
per_run = pd.concat([traces[req_col].astype(str).str[:90].rename("request"),
                     traces["assessments"].apply(verdicts)], axis=1)
display(per_run)

# COMMAND ----------

# MAGIC %md
# MAGIC ✅ **Read the result**
# MAGIC - `groundedness/mean`: share of answers with **no** invented facts. Keyword accuracy says "the right facts are
# MAGIC   there"; groundedness says "nothing extra was made up". You need both.
# MAGIC - Open the experiment (left sidebar → **Experiments → p1-groundedness-eval**) → the run → **Traces** to read each
# MAGIC   judge rationale.
# MAGIC - **Audit the judge too** (same lesson as the keyword scorer): read 3–4 "no" verdicts and decide whether each is a
# MAGIC   real invention or a judge mistake before you report the number.