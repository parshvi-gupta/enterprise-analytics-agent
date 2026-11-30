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
         |
         +--> SQL Lab --> SQLGlot validation --> In-memory DuckDB --> Bounded result table

## Features

- CSV upload and dataset profiling
- Deterministic routing to fixed specialist analytics
- Grouped metrics and monthly trends
- IQR anomaly scan
- **DuckDB SQL Lab:** one read-only SELECT statement over the registered dataset
- SQL parser validation, table allowlist, external-access disablement, and bounded result rows
- Evidence and execution trace
- Optional BYO provider key: OpenAI, Claude, Gemini
- API key input is session-only; no app storage
- No arbitrary Python or shell execution

## Read-only SQL Lab

The SQL Lab registers the uploaded dataframe as a temporary DuckDB table named \`dataset\`. Example:

    SELECT region, SUM(revenue) AS total_revenue
    FROM dataset
    GROUP BY region
    ORDER BY total_revenue DESC;

Safety boundaries in this release:

- Only one parsed SELECT statement is accepted; DDL, DML, COPY, and PRAGMA are rejected.
- The query must reference the registered \`dataset\` table exactly once. Other tables, schemas, catalogs, and table-valued functions are rejected.
- JOINs and recursive CTEs are disabled in this first release to keep the query surface bounded.
- DuckDB runs in memory with external access disabled, one execution thread, and a 256 MB memory limit.
- Results are fetched with a 500-row default cap (the library function permits up to 5,000 rows).
- Query text and SQL syntax-tree size are capped. This is a guarded portfolio/demo feature, not a substitute for a production database security boundary.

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

Tests cover deterministic analytics, agent routing, and SQL safety boundaries. The CI workflow runs the same test suite on Python 3.11.

## Roadmap

- [x] Safe read-only DuckDB SQL analytics
- [ ] Evaluation harness with deterministic expected-answer cases
- [ ] LangGraph checkpointing and resumable runs
- [ ] Tracing and provider cost telemetry
- [ ] Exportable reports and demo polish

## License

MIT
