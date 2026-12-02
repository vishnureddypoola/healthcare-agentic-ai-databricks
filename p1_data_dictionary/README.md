# P1 · Clinical Data Dictionary Agent

**Problem.** Healthcare analysts lose hours finding the right table and column in undocumented FHIR / X12 schemas, and
nobody has a reliable inventory of which columns hold PHI.

**What I built.** An LLM drafts documentation for every column, a rule-vs-LLM cross-check flags PHI disagreements for a
human data steward, and approved docs are published to **Unity Catalog** as comments and governed tags. An **MCP server**
exposes the dictionary as tools, and a **chat agent** answers questions like *"Where is HbA1c stored and what code
identifies it?"* using only those governed tools. An **evaluation harness** measures accuracy, tool use and latency.

All data is **synthetic**. Built on Azure Databricks (serverless, Unity Catalog, Databricks Apps).

## Results

| | Result |
|---|---|
| Columns documented in Unity Catalog | **103 / 103 (100%)** |
| Auto-approved vs routed to steward | 63 (61%) / 40 (39%) |
| Steward changed the LLM output when routed | **33 of 40 (83%)** |
| Rule-based vs LLM PHI agreement | 67% (the gap is why a steward is in the loop) |
| Agent accuracy (8 questions × 3 runs, keyword checks) | 96% → **100%** after a tool fix |
| Answers containing an invented fact (LLM judge + human audit) | 21% → **4%** after giving the agent real code values |
| Median answer latency | 7.6 s |
| Steward effort reduction | **~85% (estimate**; assumptions in the [scorecard](evidence/P1_scorecard.md)) |

## Architecture

```mermaid
flowchart LR
    subgraph UC["Unity Catalog · hc_agentic"]
        T["13 synthetic tables<br/>clinical · claims · trials · prior_auth"]
        D[("ai.column_docs<br/>docs + review trail")]
    end

    T -->|information_schema + masked samples| P["01 Profile columns<br/>+ regex PHI guess"]
    P -->|ai_query · GPT-OSS 120B · strict JSON schema| G["02 LLM drafts docs<br/>description · PHI class · code system"]
    G --> D
    D -->|"confidence ≥ 0.85 and rule = LLM"| A["Auto-approve (61%)"]
    D -->|"disagreement or low confidence"| S["Human steward review (39%)"]
    A --> PUB["03 Publish<br/>column COMMENTs + phi / sensitivity / code_system tags"]
    S --> PUB
    PUB --> T

    subgraph Apps["Databricks Apps"]
        M["mcp-hc-dictionary<br/>MCP server · 7 read-only tools<br/>PHI masked server-side"]
        C["hc-dictionary-chat<br/>Streamlit + LangGraph agent<br/>+ eval runner"]
    end

    U(["Analyst"]) --> C
    C -->|MCP over HTTPS| M
    M -->|parameterised SQL via warehouse| UC
```

**Design principles**
- **The LLM drafts; a human approves; code publishes.** The model never writes to Unity Catalog directly.
- **Identifier ≠ sensitivity.** A HIPAA Safe Harbor identifier (name, MRN, date) is tracked separately from "sensitive
  health information" (a lab value), so analysts aren't blocked unnecessarily.
- **The agent sees only curated tools**, never raw SQL. Every query is parameterised, and `get_sample_rows` masks every
  identifier-tagged column before data leaves the server.
- **Least privilege.** The MCP app's service principal has read-only access; the chat app can only call the MCP app.

## Screenshots

| | |
|---|---|
| ![Chat agent answer with tool calls](evidence/chat_answer.png) | ![Masked profiling samples](evidence/masked_sample.png) |
| *Agent answers from governed tools (tool calls shown)* | *PHI is masked before any sample value reaches the LLM; clinical codes stay readable* |
| ![Comments in Unity Catalog](evidence/uc_tags.png) | ![PHI tags](evidence/phi_tags.png) |
| *LLM-drafted, steward-approved table and column descriptions in Unity Catalog* | *Governed tags: HIPAA identifier type kept separate from sensitivity (e.g. `ethnicity` = not an identifier, but PHI-sensitive)* |
| ![Eval round 1](evidence/eval_round1.png) | |
| *Eval round 1 (71%): before auditing the scorer. 6 of 7 failures were scorer bugs; final round 100%* | |

## What the evaluation taught me

- **Audit the grader before trusting the score.** In round 1, 6 of 7 failures were scorer bugs: the model writes
  non-breaking hyphens (`ICD‑10`), and the masking check was too strict.
- **Real failure mode: early stopping.** When keyword search returned nothing for "HbA1c" (the docs say "hemoglobin A1c"),
  the agent concluded the data didn't exist. I fixed the **tool**, not the prompt: an empty search now says *"no match ≠
  absent, try a synonym or list_tables."* That raised accuracy from 96% to 100%, with a trade-off: some questions now use
  more tool calls.
- **Correct is not the same as grounded.** An MLflow 3 LLM judge, which compares each answer with the tool results the
  agent actually saw, found that **21%** of answers contained an invented fact. Mostly these were example codes from
  model memory (LOINC 4548-4, RxNorm 1049630, CARC CO-45), and none of them was visible to the 96% keyword score.
- **Calibrate the judge, too.** Judge v1 had 50% precision. After rubric fixes and throttling: Cohen's κ 0.75 against
  my audit (88–92% raw agreement across two judge runs, so the judge itself has variance). It caught 3 mistakes in *my*
  audit. Severity κ is only 0.47, so the rubric's minor-vs-unsupported boundary still needs work. Calibration is two-way.
- **Fix the evidence, not the prompt.** A new `get_code_values` tool returns the real codes in a column, so the agent
  cites the catalog instead of its memory: invented facts fell from **21% to 4%**. The remaining case is an "e.g."
  example the agent volunteers without calling the tool, and that's the next fix.

The full numbers, assumptions and engineering lessons are in the [results scorecard](evidence/P1_scorecard.md).

## Run it

1. Run `common/00_setup_catalog` and `common/01_generate_synthetic_data`.
2. `01_extract_uc_metadata` → `02_generate_column_docs` → steward review → `03_review_and_publish`.
3. Deploy `mcp_server/` as the app `mcp-hc-dictionary`, with a SQL-warehouse resource keyed `sql-warehouse`; grant its
   service principal `USE CATALOG`, `USE SCHEMA`, `SELECT` on `hc_agentic`.
4. Deploy `chat_app/` as the app `hc-dictionary-chat`, and give its service principal **Can Use** on the MCP app.
5. Start the MCP server first and stop it last.

**Stack:** Unity Catalog · `ai_query` · GPT-OSS 120B (via Unity AI Gateway) · MCP (FastMCP, streamable HTTP) ·
LangChain/LangGraph · Streamlit · Databricks Apps · Genie