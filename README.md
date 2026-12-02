# Healthcare Agentic AI on Databricks: 4 production-pattern projects

Built by **Vishnuvardhan Reddy Poola** on Azure Databricks (serverless, Unity Catalog, Databricks Apps, MCP, LangGraph, MLflow 3).
**All data is synthetic. Policies are illustrative, not real coverage criteria.**

> **Principle used in every project:** LLMs read and write language. Code makes decisions. Unity Catalog governs
> everything. Humans own the irreversible actions.

## Projects

| # | Project | Business problem | Status | Headline result |
|---|---|---|---|---|
| 1 | [**Clinical Data Dictionary Agent**](p1_data_dictionary/README.md) | Undocumented FHIR / claims schemas; nobody has catalogued the PHI | ✅ Complete | 103/103 columns documented with a human steward in the loop · invented facts in agent answers cut **21% → 4%** |
| 2 | **Patient ↔ Trial Matcher** | Trials miss enrollment because eligibility is free text | Planned | — |
| 3 | **Prior-Authorization Agent** | CMS-0057-F decision deadlines (72 h / 7 days) and specific denial reasons | 🚧 In progress | — |
| 4 | **Provider-Inquiry Triage** | Mis-routed appeals miss deadlines | Planned | — |

## P1 at a glance

An LLM drafts documentation for every column; a rule-vs-LLM PHI cross-check routes disagreements to a human steward;
approved docs are published to Unity Catalog as comments and governed tags. An MCP server (Databricks App) exposes the
dictionary as read-only tools with identifiers masked server-side, and a LangGraph chat agent answers through them.

| Result | Value |
|---|---|
| Columns documented in Unity Catalog | 103 / 103 |
| Steward changed the LLM output when routed | 33 of 40 (83%) |
| Agent keyword accuracy | 96% → 100% after a tool fix |
| Answers with an invented fact (MLflow LLM judge; Cohen's κ 0.75 vs a human audit, 88–92% agreement across runs) | 21% → 4% |
| Steward effort reduction | ~85% (estimate; [assumptions](p1_data_dictionary/evidence/P1_scorecard.md)) |

Full write-up, architecture diagram, screenshots and lessons: [p1_data_dictionary/README.md](p1_data_dictionary/README.md)

## What each project demonstrates

| # | Databricks capabilities |
|---|---|
| 1 | `information_schema` profiling, `ai_query` with a strict JSON schema, column tags, custom MCP server on Apps, Streamlit + LangGraph chat agent, MLflow 3 LLM-judge evaluation |
| 2 | LLM criteria extraction, AI Search (vector) indexes, UC Functions, LangGraph, extraction eval and fairness check |
| 3 | MCP server + Streamlit app + LangGraph, evidence-verification guardrail, policy logic in code, human reviewer queue, audit log, decision lineage |
| 4 | Retrieval over resolved history, rules + LLM routing, MLflow 3 evaluation with release gates, labeling sessions, Model Serving |

## Repo layout

```
common/             config.py · 00_setup_catalog · 01_generate_synthetic_data   (run first)
p1_data_dictionary/ 01_extract · 02_generate_docs · 03_review_publish · 04_groundedness_eval · mcp_server/ · chat_app/ · evidence/
p2_trial_matcher/   01_parse_trials · 02_profiles_indexes · 03_uc_functions · agent.py · 04_test_eval_deploy
p3_prior_auth/      01_setup · 02_offline_evaluation · mcp_server/ · app/ (app.py + pa_graph.py)
p4_claims_triage/   01_prepare · agent.py · 02_evaluate · 03_log_register_deploy · 04_human_review_monitoring
databricks.yml      Declarative Automation Bundle (jobs + apps)
```

## Run it

1. Azure Databricks **Premium** workspace with Unity Catalog and serverless enabled.
2. Workspace → **Git folder** → clone this repo.
3. Edit `common/config.py`: model names available in your workspace (check AI Gateway → Models) and your SQL warehouse id.
4. Run `common/00_setup_catalog`, then `common/01_generate_synthetic_data`.
5. Follow each project's README in order.

**Model note:** foundation models are served through Unity AI Gateway. GPT-OSS 120B is the default because strict JSON
schema output and tool calling worked reliably with it on this account.

## Cost hygiene

Stop Apps when you pause (start the MCP server first, stop it last). Create an AI Search endpoint only for the session
that needs it and delete it afterwards; it bills every hour it exists.