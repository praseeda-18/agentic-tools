# Scalable tool-using agent (PayPal scenario)

A chat agent over 115 real PayPal API operations (+2 composite tools). The model never sees the whole
catalog: a small fixed set of tools plus only the schemas retrieved for the request.
Design rationale: `docs/design.pdf`.

## Run

    python -m venv .venv && source .venv/bin/activate      # Python 3.10+
    pip install -r requirements.txt
    python -m toolagent.cli --offline --demo   # no keys: scripted stand-in model, mock PayPal
    pytest -q
    export ANTHROPIC_API_KEY=...; python -m toolagent.cli    # real model, mock PayPal
    python -m toolagent.cli --sandbox                        # real model, PayPal sandbox
    bash scripts/fetch_scale_specs.sh && python -m evals.run_retrieval   # up to ~2,000 tools
    python -m evals.run_agent                                # end-to-end tool choice

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to trace runs.
Environment variables are read from the shell (`.env.example` lists them).

## What has been verified
Tested: the graph, approval flow, gateway, retrieval, composites and loaders, using the mock backend
and the scripted model. **Not tested:** the Anthropic adapter against the live API, the PayPal
sandbox backend, and LangSmith tracing (no credentials or network access for them when written).

`ScriptedLLM` follows fixed rules for the demo requests. It exercises the system, not model quality.

## Layout
    toolagent/registry.py     OpenAPI and Postman -> tool specs
    toolagent/retrieval.py    BM25 + trigram hybrid, rank fusion, optional embedder
    toolagent/graph.py        LangGraph: retrieve -> model -> approve -> execute
    toolagent/gateway.py      validation, permissions, idempotency, retries, truncation
    toolagent/internal.py     search_tools, knowledge_search (RAG), system_search
    toolagent/composites.py   multi-call operations done in code
    toolagent/state.py        request log, idempotency ledger, result store (SQLite)
    data/paypal/              PayPal's OpenAPI specs (Apache-2.0, see LICENSE there)
    kb/                       sample documents for RAG (the refund policy is fictional)

To add a service, load its spec and pass the tools to `App(extra_tools=...)`; the HTTP backend
would also need that service's base URL and authentication.

## Known limits
In-memory checkpointer (use the Postgres saver in production), single process, lexical retrieval
unless an embedder is supplied, and no authentication layer (the `allowed` hook is the RBAC seam).
