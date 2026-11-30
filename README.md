# pmfa: a prediction-market forecasting agent

[![CI](https://github.com/youngminpark14/CMU-Capstone-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/youngminpark14/CMU-Capstone-Project/actions/workflows/ci.yml)

pmfa forecasts Kalshi prediction markets on U.S. economic releases (Federal Reserve rate decisions
and monthly inflation), sizes a small position, checks it against limits written in code, and
asks a person before any order goes to an exchange. It is a capstone project: mock funds only, no
way to place an order on Kalshi's production exchange, and not trading advice.

## How it works

A trigger (a new official release, a price move, or a scheduled check) starts one episode:

1. **Match** the trigger to the market event it bears on.
2. **Research**: retrieve evidence published before that moment, and nothing after it.
3. **Forecast**: a Generator and an independent Critic search a tree of scenarios and give a
   probability for every market of the event.
4. **Size**: compare the forecast with the price after fees and size a small order.
5. **Gate**: check the order against nineteen rules in code (caps, loss stops, liquidity).
6. **Route**: in `pmfa ask` and in demo mode a person approves, resizes or rejects the proposal;
   a backtest and shadow mode fill it on paper and mark it as one that needed approval.
7. **Execute and record**: one limit order, filled at once or cancelled, and every step saved so
   the episode can be replayed.

Most episodes end early with no trade. Four Claude model roles (Monitor, Researcher, Generator,
Critic) only read and judge: each takes one record and returns one, has no tools, and never sees
the live price of the market it forecasts. Code does every retrieval, check and order.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/youngminpark14/CMU-Capstone-Project.git
cd CMU-Capstone-Project
uv sync
```

## Run the demo

**Offline, with no key.** Replay a sample episode:

```bash
uv run pmfa replay fed-minutes-hawkish
```

It prints the trace, the forecast, the proposal, every gate check, the reviewer's decision, the
simulated order and how the episode ended. `uv run pmfa replay --list` names the five samples in
`examples/episodes/`. Four use real documents and real quotes and one uses an invented story; in
all five the model answers were written by hand in advance, so they show how the pipeline works,
not how well it forecasts.

**Live, with a Claude API key.** Run one episode on Kalshi's hourly Bitcoin market:

```bash
export ANTHROPIC_API_KEY="your-key"
uv run pmfa ask KXBTCD
```

It reads live prices and sources, answers YES or NO with a probability, and asks you to approve,
reject or resize its proposal. Any fill is simulated on paper; nothing is sent to an exchange. A
run takes under a minute and costs about three cents. What it read and what it answered are
saved under `runs/ask/`. Run it between :02 and :50 past the hour, because each market closes on
the hour. A key that is not scoped to one workspace also needs `ANTHROPIC_WORKSPACE_ID`.

**Any Kalshi market, one command.** Give `pmfa predict` a series, event or market ticker from
Kalshi and it prints the agent's forecast and nothing else: no questions, no trade.

```bash
uv run pmfa predict KXAAAGASD            # US gas price tomorrow
uv run pmfa predict KXHIGHLAX-26DEC01    # Los Angeles high on December 1
uv run pmfa predict KXNEXTNATOSECGEN     # any other topic
```

A series ticker takes its next event that is still trading; an event ticker, its market nearest
even odds. `pmfa ask` takes the same tickers and asks you to approve, reject or resize the
proposal.

A series that is not in `pmfa.toml` is set up for that run from Kalshi's own description of it:
numbered ranges become a ladder and anything else a list of outcomes; the pages Kalshi settles it
from are read each run as its primary sources; and news searches for the event and the series
become its feeds (`sources.news_search_url`). A weather market whose rules name a Weather Service
station also reads that station's forecast and observations. Nothing is written to the
configuration. A site that refuses automated requests is skipped, and an event closing more than
an hour away runs the full scenario tree.

## Other commands

| Command | What it does |
| --- | --- |
| `uv run pmfa predict 'TICKER'` | Runs a prediction on a new market
| `uv run pytest` | Runs the tests: offline, no keys. |
| `uv run pmfa data build` | Rebuilds the frozen data a backtest reads; no key. |
| `uv run pmfa backtest --dry-run` | Prints a backtest's plan and estimated cost; calls no model. |
| `uv run pmfa backtest` | Runs the backtest; its model systems need a key. |
| `uv run pmfa shadow` | One pass on live prices; trades only on paper. Needs a key. |
| `uv run pmfa demo` | Orders on Kalshi's demo exchange, each waiting for your approval. Needs a key and demo credentials. |
| `uv run pmfa halt` | Stops all trading until you resume. |
| `uv run pmfa --help` | Lists every command. |

`.env.example` lists every environment variable. Nothing reads a `.env` file: export what you use.

## Result

Scores on seven settled events (104 markets, 312 forecasts). Brier score, lower is better:

| System | Brier score |
| --- | --- |
| Market price | 0.0345 |
| One model call, no evidence | 0.0843 |
| One model call with passages ranked by similarity | 0.0597 |
| One model call with passages ranked by recency and origin | 0.0671 |
| Full pipeline | 0.0662 |

No system forecast better than the market's own price, and seven events are too few to separate
skill from luck. The pipeline answered 249 of the 312 forecasts; the rest count at the market's
price. The market row is published in full in
[evaluation/runs/2026-11-26-market-baseline/report.md](evaluation/runs/2026-11-26-market-baseline/report.md).
The model rows come from a paid run on 2026-11-28; its per-forecast results are not in this
repository, because Kalshi's terms restrict sharing its data.

## Layout

```text
src/pmfa/            the package
  episode/           one episode's steps, as a LangGraph graph
  models/            the model gateway, cache, and the four roles
  knowledge/         document indexes and retrieval as of a time
  forecast/          the scenario tree and its search
  decision/          fees, sizing, the gate, routing
  execution/         paper and demo executors, review queue, halt, stages
  world/             Kalshi, evidence sources, recorded and live worlds
  state/             the SQLite store and its MCP server
  live/              triggers, the live loop, and `pmfa ask`
  evaluation/        backtest, baselines, metrics, report
  records/           the records passed between modules
  cli/               the pmfa command
tests/               mirrors src/pmfa/
examples/episodes/   five sample episodes that replay offline
evaluation/runs/     the published backtest run
scripts/             builds the sample episodes; rehearses a backtest with fixed answers
```

## Notes

- **Educational use.** A course project on mock funds; not trading or investment advice, and not
  affiliated with Kalshi, the Federal Reserve or the Bureau of Labor Statistics.
- **Data.** Evidence text is from the Federal Reserve and the Bureau of Labor Statistics, in the
  public domain. The exchange data here is not cleared for reuse: Kalshi's
  [Developer Agreement](https://kalshi.com/developer-agreement) restricts storing and sharing data
  from its API, and no authorization has been asked for or given.
- **Built with AI assistance.** The capstone project for Carnegie Mellon University's Agentic AI
  Program: Building Autonomous Systems for Real-World Applications. It was built with
  [Claude Code](https://claude.com/claude-code), Anthropic's AI coding assistant, which wrote the
  code and tests under the author's direction. The rules that assistant follows in this
  repository are in `.claude/rules/agent-rules.md`.
- **License.** MIT ([LICENSE](LICENSE)), for the code, not for Kalshi's market data.
