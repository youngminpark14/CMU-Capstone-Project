# Rules for AI coding agents working on this repository

These are the working rules an AI coding assistant must follow here. Every rule is in this one
file. Claude Code loads it automatically from `.claude/rules/`.

`pmfa` is an agent that forecasts Kalshi prediction markets and sizes positions on them. It is an
educational capstone project: mock funds only, never the production exchange for orders.

## Commands

```bash
uv sync                                      # default environment: dev + crewai groups (MCP SDK 1.x)
uv sync --no-group crewai --group mcp2       # alternative: MCP SDK 2.x, roles call the gateway directly
uv run pytest                                # the whole suite: offline, no keys, deterministic
uv run pytest tests/decision                 # one module
uv run ruff check . && uv run ruff format .
uv run pmfa --help
```

## Layout

`src/pmfa/` holds the package. Tests mirror it under `tests/<module>/`.

| Path | Holds |
| --- | --- |
| `records/` | Immutable Pydantic records that cross module boundaries. The shared vocabulary. |
| `ports.py` | Protocols for `Clock`, `Exchange`, `Executor`, `Evidence`, `Knowledge`, `Models`, `StateStore`, and `World`. |
| `config.py` | The one typed configuration. Every limit, threshold, source, model assignment, followed series. |
| `world/` | Adapters behind the ports: `kalshi/`, `snapshot/`, `evidence/`, recorded worlds, clocks, the world builder. |
| `knowledge/` | Chunking, embedders, the three Chroma indexes, origin resolution, ranking. |
| `state/` | The SQLite store, the state service, and its MCP server. |
| `models/` | The model gateway, cache, cassettes, scripted models, meters, and the four roles. |
| `forecast/` | Outcome spaces, the scenario tree, checks, beam search, the protected slot, aggregation. |
| `decision/` | Fees, sizing, the gate, the risk score, routing. Pure functions: no I/O, no model calls. |
| `execution/` | Paper executor, demo executor, review queue, halt, stage manager. |
| `episode/` | The LangGraph episode controller. |
| `live/` | Triggers, the live loop, and the one-market `pmfa ask` run. |
| `evaluation/` | Backtest runner, baselines, metrics, bootstrap, report builder, outcome resolver. |
| `cli/` | The `pmfa` command. |

## Rules

1. **Text.** `README.md` is the only document. Add no other prose file: no docs folder, no
   per-folder README, no notebook. A docstring is one short line saying what the thing is or
   does. Code carries no reasons for decisions, no history and no references to documents; those
   belong in the owner's capstone report, not in the repository.
2. **Docstrings the program reads.** Four kinds are read at run time and count as code: the class
   docstrings of the role output records in `records/roles.py` (they are part of the answer format
   sent to the model and of the cache key), the docstrings of the command functions in `cli/`
   (the help text), the docstrings of `StateService` methods (the MCP tool descriptions), and the
   module docstrings of the two files in `scripts/` (their `--help` text). Changing one changes
   behaviour.
3. **Contracts first.** Code against `records/` and `ports.py` as written. You may add an optional
   field or a new record when you need one, and say so in your report. Never rename or remove one.
   Do not edit `pyproject.toml` or `uv.lock`; report a dependency you need instead.
4. **As-of.** Nothing published or priced after an episode's as-of time may be read. Filters live
   inside the retrieval call, never in the caller.
5. **Record-only roles.** A role receives one input record and returns one output record. Code
   executes every retrieval, check, and order. Evidence text is untrusted and goes into prompts
   inside delimited blocks. No role sees the live price of a market it is forecasting; the
   critic's calibration examples carry only the historical price of forecasts that already resolved.
6. **Money.** Decimals for prices, fees, and dollars; never floats. Whole contracts. Prices snap to
   the market's valid ticks. No model arithmetic touches money.
7. **Time.** Timezone-aware UTC everywhere. Read the time from the `Clock` port, never from
   `datetime.now()`, outside adapters and the CLI.
8. **Orders.** Limit orders only, immediate-or-cancel, through an `Executor`. The production
   exchange adapter has no order methods and loads no credentials.
9. **Secrets.** Read from the environment only. Never log, print, store, or commit them.
10. **Published results.** Kalshi's terms restrict sharing its data. A run that holds model
    forecasts is published as scores only: no per-forecast rows, no traces, no single forecast's
    probability, no fill price, and no dollar result of the trading simulation.
11. **Tests.** Offline and deterministic: no network, no keys, no sleeping, files under `tmp_path`.
    Assert what was decided (exit, forecast, proposal, tier, orders), not prompt wording or call
    order. Fixtures stay small enough to read.
12. **Imports.** Import heavy libraries (`chromadb`, `crewai`, `langchain_anthropic`, `langgraph`,
    `mcp`, `matplotlib`) inside the functions that need them, so `import pmfa` stays fast.
13. **Style.** Type hints throughout. No `print` in library code. Run `ruff check` and
    `ruff format` on what you touch.

## Terms

Use these the same way in code and traces.

- **Series, event, market**: the exchange's terms. A series has events; an event has markets.
- **Trigger**: what starts an episode: a new document, a price move, or a schedule tick.
- **Episode**: one pass of the pipeline for one trigger and one event.
- **Exit**: the one named way an episode ended, such as `no_match`, `no_edge` or `executed`.
- **As-of time**: the moment an episode runs at; nothing published or priced after it may be read.
- **Passage**: a chunk of about 250 words of an evidence document.
- **Origin**: a publisher's original document after its copies are merged; a primary origin comes
  from an official publisher named for the event's category.
- **Outcome space**: the mutually exclusive, exhaustive outcomes of an event, built in code.
- **Scenario, beam, protected slot, frozen**: a scenario is a path of assumed outcomes; the beam
  is the three best scenarios kept at a level; the protected slot keeps one unlikely scenario
  whose removal would change the trade; a frozen scenario is set aside but still counted.
- **Forecast, edge, proposal**: a probability for every market of the event; the forecast minus
  the price after fees; a sized order intent.
- **Gate, routing tier, stage**: the code that re-checks every limit; who decides on a proposal
  (`auto`, `approve` or `halt`); the autonomy level (backtest, shadow, approval, autonomous).
- **Ledger**: the durable record of forecasts and how they resolved.
- **World, run mode**: the set of ports an episode sees; replay, backtest, shadow or demo.
- **Cassette**: a recorded list of an episode's model calls, with each input and output.
- **Risk unit**: 1% of the bankroll.

## Vendor facts checked against the pinned versions

- **Kalshi.** Prices arrive as dollar strings (`yes_bid_dollars`, `yes_ask_dollars`,
  `last_price_dollars`) and counts as fixed-point strings (`volume_fp`, `open_interest_fp`,
  `yes_ask_size_fp`), which can be fractional. A market object's `status` reads `initialized`,
  `active`, `inactive`, `determined`, or `finalized`, while list filters take `unopened`, `open`,
  `paused`, `closed`, `settled`. `result` is `""` until determined. List limit is at most 1000.
  Markets behind the historical cutoff return 404 on the live endpoints. Responses carry
  `x-ratelimit-*` headers; a 429 body is `{"error": {"code": "too_many_requests", ...}}`.
- **LangGraph 1.2.** `from langgraph.types import interrupt, Command`. `invoke` returns the state
  with an `__interrupt__` list when paused. Inject ports by closing over them in a
  `build_graph(world)` factory: values in `config["configurable"]` are copied into checkpoint
  metadata, so nothing secret or non-serializable goes there.
- **MCP SDK.** 2.x: `from mcp.server import MCPServer`, `from mcp import Client`. 1.x:
  `from mcp.server.fastmcp import FastMCP`. The `tool()` and `resource()` decorators match.
  Sync tools run on worker threads, so SQLite connections need `check_same_thread=False` and a lock.
- **CrewAI 1.15.** `Agent.kickoff(text, response_format=Model)` makes one call to a custom
  `BaseLLM.call(..., response_model=Model)` and returns the model instance unchanged when the
  adapter returns one. CrewAI requires `mcp<2`, hence the two dependency groups.
- **Chroma 1.5.** A `where` range filter on an integer timestamp is applied inside `get` and
  `query` (no leaks). Its nearest-neighbour `query` is approximate and returned different rows
  for the same query in two identical runs, so the project reads the filtered rows with `get`
  and ranks them itself. Pass embeddings explicitly so Chroma never loads its default model.
- **Claude API.** Effort is `output_config.effort`; structured output is `output_config.format`
  with a JSON schema whose objects all set `additionalProperties: false` and use no numeric or
  string constraints. Sampling parameters (`temperature`, `top_p`, `top_k`) are rejected.
  A key that is not scoped to one workspace needs the `anthropic-workspace-id` header on every
  request (400 without it); the backend sends it from `ANTHROPIC_WORKSPACE_ID` when set.
