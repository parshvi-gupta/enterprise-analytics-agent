# Enterprise Analytics Agent

**A portfolio-ready analytics copilot with deterministic analytics and optional bring-your-own-provider AI.** Visitors can use the app without credentials or connect their own provider API key for natural-language interpretation of computed evidence.

## AI provider options (BYOK)

- OpenAI
- Anthropic Claude
- Google Gemini
- No AI (deterministic free demo)

Keys are entered in a password field, used for the current request, and are not intentionally persisted by this app. They are not written to files or logs. Provider API usage may incur costs. Consumer subscriptions (ChatGPT, Claude, Gemini apps) generally do not include API credits; users need provider API access and billing configured.

**Privacy behavior:** the provider receives the user's question and bounded deterministic specialist evidence only. The raw uploaded CSV is not intentionally sent to the AI provider. Users should avoid uploading sensitive data to a public demo.

## Architecture

    Question + CSV
         |
         +--> Deterministic Python specialists --> Evidence
         |                                           |
         |                                           +--> No-AI report
         |                                           +--> Optional provider interpretation
         |                                                   +--> Metadata-only trace + token usage
         |
         +--> SQL Lab --> SQLGlot validation --> In-memory DuckDB --> Bounded result table
         |
         +--> Evaluation harness --> Routing + evidence invariants --> JSON scorecard

## Features

- CSV upload and dataset profiling
- Deterministic routing to fixed specialist analytics
- Grouped metrics and monthly trends
- IQR anomaly scan
- **DuckDB SQL Lab:** one read-only SELECT statement over the registered dataset
- SQL parser validation, table allowlist, external-access disablement, and bounded result rows
- **Deterministic evaluation harness:** benchmark questions, specialist routing precision/recall/F1, exact route match, and evidence reconciliation
- Evidence and execution trace
- **Provider telemetry:** trace ID, request status, latency, provider/model, response ID when returned, and token usage
- Token usage is provider-reported where available; otherwise a clearly labelled ~4-characters/token estimate is used
- Optional cost estimate using user-configured input/output rates; no hard-coded pricing or invoice claim
- Optional BYO provider key: OpenAI, Claude, Gemini
- API key input is session-only; no app storage
- No arbitrary Python or shell execution

## Read-only SQL Lab

The SQL Lab registers the uploaded dataframe as a temporary DuckDB table named `dataset`. Example:

    SELECT region, SUM(revenue) AS total_revenue
    FROM dataset
    GROUP BY region
    ORDER BY total_revenue DESC;

Safety boundaries in this release:

- Only one parsed SELECT statement is accepted; DDL, DML, COPY, and PRAGMA are rejected.
- The query must reference the registered `dataset` table exactly once. Other tables, schemas, catalogs, and table-valued functions are rejected.
- JOINs and recursive CTEs are disabled in this first release to keep the query surface bounded.
- DuckDB runs in memory with external access disabled, one execution thread, and a 256 MB memory limit.
- Results are fetched with a 500-row default cap (the library function permits up to 5,000 rows).
- Query text and SQL syntax-tree size are capped. This is a guarded portfolio/demo feature, not a substitute for a production database security boundary.

## Evaluation harness

Run the deterministic evaluation against the repository's sample sales dataset:

    python -m src.evaluation

The harness creates benchmark questions based on available fields and checks:

- Exact specialist routing for profile, grouped metric, monthly trend, and anomaly cases
- Specialist precision, recall, and F1 across expected vs. actual routed roles
- Profile row/column/missing-value counts against the source dataframe
- Grouped metric totals reconcile to the source metric sum
- Monthly trend totals reconcile to source rows with parseable dates
- IQR anomaly evidence includes valid bounds and a result list

It prints a JSON scorecard and exits non-zero if any benchmark case fails. The harness is intentionally deterministic and does not call an LLM or require API credentials.

**Evaluation limitations:** this version measures routing and deterministic evidence invariants, not natural-language answer quality, semantic faithfulness of provider-generated prose, SQL query generation, latency under load, or token/cost accounting. The default benchmark adapts to available columns, so it is a lightweight regression suite rather than a broad domain benchmark.

## Provider tracing and cost telemetry

The AI Copilot's BYO-provider request path returns a metadata-only trace alongside the answer. It records:

- Trace ID, provider/model, request status, elapsed milliseconds, and response ID when returned
- A short event timeline (request started, response received/completed, or request failed)
- Input/output token counts and a source label: provider-reported, character estimate, or mixed
- Optional estimated USD cost if both configured token rates are present

For optional cost estimation, set your own current rates per million tokens:

    AI_INPUT_USD_PER_1M_TOKENS=...
    AI_OUTPUT_USD_PER_1M_TOKENS=...

These rates are user-configured assumptions, not a built-in provider price list or billing statement. If either rate is missing or invalid, the app shows token usage and does not calculate cost. Token fallback uses a rough character-count heuristic (~4 characters per token), not a model tokenizer, and is explicitly labelled as estimated.

**Privacy:** trace metadata is returned to the Streamlit request/session for display; this implementation does not persist traces to disk or a telemetry service. It intentionally excludes API keys, prompt text, findings/raw evidence, and raw provider exception messages. This is lightweight observability for a portfolio demo, not production-grade distributed tracing, retention, or audit storage.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Safety and scope

- Specialist roles are fixed; no arbitrary agent spawning.
- Analytics are computed in Python before AI interpretation.
- AI receives the question and limited evidence, not the raw CSV.
- The SQL Lab is a separate, validated read-only path; SQL is not generated or executed automatically by the LLM.
- Uploaded data is processed in-session; this is a portfolio demo, not a production security guarantee.
- This is exploratory decision support, not automated decision-making.

## Tests

    python -m pytest -q

Tests cover deterministic analytics, agent routing, SQL safety boundaries, evaluation invariants, provider usage normalization, configurable cost estimation, metadata-only traces, and safe failure telemetry. The CI workflow runs the same test suite on Python 3.11.

## Roadmap

- [x] Safe read-only DuckDB SQL analytics
- [x] Evaluation harness with deterministic expected-answer and evidence checks
- [x] Tracing and provider token usage / configurable cost telemetry (metadata-only, session display)
- [ ] LangGraph checkpointing and resumable runs
- [ ] Exportable reports and demo polish

## License

MIT
