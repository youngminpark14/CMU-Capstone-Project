# Evaluation: method and results

The evaluation asks one question: does the agent forecast these markets better than the market price
does, and does the architecture (retrieval, the scenario tree search, separate roles) add anything
over a single prompt? This page describes how the backtest answers it, what the runs made so far
measured, and how to repeat them. In short: no system forecast better than the market's price.
Terms are defined in the [glossary](glossary.md); the pipeline is drawn in
[architecture.md](architecture.md); scoring decisions are recorded in
[decision 0030](decisions/0030-scoring-choices.md) and the data and fill choices in
[decision 0028](decisions/0028-backtest-data-and-fills.md).

The code is in [src/pmfa/evaluation/](../src/pmfa/evaluation/) and the backtest world in
[world/backtest.py](../src/pmfa/world/backtest.py).

## Where the project stands

| Area | State |
| --- | --- |
| Pipeline and tests | Built end to end. The offline suite of more than 1,500 tests runs with no keys and no network in about two and a half minutes on one machine. Four tests are skipped by default: the three [opt-in smoke tests](#opt-in-smoke-tests), and a test that needs a locally cached embedding model. |
| Episode scenarios | All sixteen scenarios from the specification pass in [tests/episodes/test_scenarios.py](../tests/episodes/test_scenarios.py). |
| Offline replay | Five sample episodes replay with one command and match their committed outputs. |
| Real data | The exchange snapshot (7 settled events, 104 markets) and the evidence corpus (45 Federal Reserve and 10 BLS documents) were built from the live public sources on 2026-11-25. The counts are in the published [manifest](../evaluation/runs/2026-11-26-market-baseline/manifest.json). The whole backtest has been rehearsed on this data with fixed-rule role answers in place of a model ([scripts/rehearse_backtest.py](../scripts/rehearse_backtest.py)), which checks the data and the pipeline around the models but not the model side (the gateway, the cache, the dollar caps): its forecasts mean nothing. The paid backtests read a rebuild of 2026-11-27 with the same snapshot content digest and 56 documents (46 Federal Reserve, 10 BLS): one more Federal Reserve speech. |
| Measured | Four paid backtests and a one-point pilot (2026-11-27 and 2026-11-28) scored the market, three one-call baselines and the full pipeline, and ran the pipeline's trading simulation. No system forecast better than the market's price, and the full pipeline scored worse than the market (see [Results](#results)). The market's own score is published in full as the baseline. The other measured figures here, such as fill coverage, price staleness and build time, describe the data and the harness, not forecasting. |
| Still not done | No evaluation on a sample large enough to separate skill from luck: the runs cover 7 settled events. No evaluation with evidence beyond the Federal Reserve and the BLS. No order on Kalshi's demo exchange. |
| Sample episodes | Hand-made fixtures: the inputs are real, but every model record is fixed text written in advance with an AI coding assistant, not the output of the pipeline's roles. They show the pipeline working, not forecasting skill, and each one says so. |
| Shadow mode | Exercised against recorded worlds in [tests/live/](../tests/live/). Four live runs of `pmfa ask KXBTCD`, three on 2026-11-28 and one on 2026-11-29 ([decision 0047](decisions/0047-ask-one-market.md)), are the only shadow-mode episodes run with a live model: one episode each on Kalshi's hourly Bitcoin market, paper fills only, 4 model calls and 38 to 55 seconds each, $0.1182 for the four. They ended `rejected_by_human` twice (a proposal rejected in advance), `stale_price` (approved, but the offer at the limit was gone) and `no_edge`, and placed no paper order. They are a demonstration, not an evaluation. |
| Demo executor | Built from Kalshi's documentation and tested against recorded and constructed responses. A read-only check against a live Kalshi demo account passed on 2026-11-27: signed requests, the balance and market data. No order has been placed on the demo exchange yet, and the exchange-side protections have not been exercised ([guardrails](guardrails.md#what-is-not-guaranteed)). |
| Fees | The fee formula and rounding are tested on hand-computed cases and one worked example from Kalshi's fee-rounding documentation. The fee schedule PDF's own worked examples are not in the tests: the PDF sits behind a browser check. |

Beating the market price was the hypothesis the evaluation tested. On this sample no system did.

### Opt-in smoke tests

Three tests call live services and are skipped unless `PMFA_SMOKE=1` is set:

```bash
PMFA_SMOKE=1 uv run pytest -m smoke
```

- one read of a series from Kalshi production (public data, no key);
- a read-only check of the demo exchange: the balance and one market, no order. It needs
  `KALSHI_DEMO_KEY_ID` and `KALSHI_DEMO_PRIVATE_KEY` or `KALSHI_DEMO_PRIVATE_KEY_PATH`;
- one model call through the gateway on the cheapest configured model. It needs
  `ANTHROPIC_API_KEY`.

A test whose keys are missing is skipped. CI never sets `PMFA_SMOKE`.

## Method

### The frozen data

A backtest reads no live market data or evidence; its only network calls are the model calls. It reads two local files, both rebuilt by one command and
both ignored by git:

- **The exchange snapshot** ([world/snapshot/](../src/pmfa/world/snapshot/)): for each enabled
  followed series (`KXFEDDECISION` and `KXCPIYOY` by default), every event closing between the window
  start and the build time, with its markets, rules, results, and one-minute and hourly candles. The
  builder reads both Kalshi's live and historical endpoints, because settled markets move behind a
  cutoff that advances, and throttles itself to 2 requests per second.
- **The evidence corpus** ([world/evidence/corpus.py](../src/pmfa/world/evidence/corpus.py)):
  Federal Reserve statements, minutes and speeches and BLS CPI and Employment Situation releases
  published in the window, each with its source, URL and publish time, plus the release calendar.
  BLS pages may refuse automated clients. When a release is not fetched, save it from a browser
  into `data/manual/` as `bls-cpi-YYYY-MM.html` (the reference month, for example
  `bls-cpi-2026-10.html` for the October CPI) and run `pmfa data build` again. The steps are in the
  docstring of [bls.py](../src/pmfa/world/evidence/bls.py).

```bash
uv run pmfa data build
```

This step reads public Kalshi market data and Federal Reserve and BLS pages and needs no key.
`pmfa data status` prints both manifests. The build on 2026-11-25 produced 7 events, 104 markets,
753,670 one-minute and 87,171 hourly candles, and 55 documents (45 from federalreserve.gov, 10 from
bls.gov). The paid backtests read a rebuild made on 2026-11-27: its snapshot has the same content
digest, and its corpus holds 56 documents (46 from federalreserve.gov, 10 from bls.gov), one more
Federal Reserve speech. The snapshot build is resumable: a range already stored is skipped, so a
second run continues where the first stopped.

A snapshot has two hashes. Its content digest (`content_sha256` in
[store.py](../src/pmfa/world/snapshot/store.py)) is a SHA-256 over its data rows alone: series,
events, markets, candles and coverage, keyed by ticker in a fixed order, so it does not depend on
insertion order, internal row ids or the file's layout. The file hash is the SHA-256 of the file's
bytes. It differs on every rebuild, because the file also holds the build manifest and its page
layout depends on the build. `pmfa data build` prints the content digest (`snapshot: content SHA-256
...`) and records it in the snapshot manifest as `content_sha256`. A build clears the recorded
digest before it changes any row, so a build that stops part way leaves none. So does a build made
before the digest existed, such as the one the market baseline read: its snapshot manifest's
`content_sha256` is null. A run then computes the digest from the rows. To check that a rebuild
holds the data a published run read, compare the digest the build prints with the run manifest's
`snapshot_content_sha256`, which the report prints first on its Data line. The snapshot holds every
event closing between the window start and the build time, so a rebuild made after another followed
event has closed holds that event too and gives a different digest.

`pmfa data build --end YYYY-MM-DD` ends the window, for the snapshot and the corpus, at the end of
that day instead of at the build time ([cli/data.py](../src/pmfa/cli/data.py)). It takes a day, so
it cannot end the window at a run's exact build time. For the market baseline it would end at
2026-11-25 23:59:59 UTC, after the snapshot's window end (20:10:48) and well after the corpus's
(09:12:38; `window_end` in each manifest), so a corpus rebuilt that way may hold documents published
in those hours. The snapshot's digest would differ only if an event closed in them. A rebuild with
`--end` has not been tried, so whether it gives the published digest is not known. A published run
names its corpus by one digest of the per-document content hashes (`corpus_hashes_digest`, computed
by `hashes_digest` in [manifest.py](../src/pmfa/evaluation/manifest.py)), which the report prints as
the corpus texts digest on the same Data line. `pmfa data status` prints the per-document hashes but
not that digest, so to compare a rebuilt corpus, compute `hashes_digest` over them.

A from-scratch rebuild on 2026-11-25 took 1,532 seconds (about 25 minutes), 1,408 of them for the
snapshot at 2 requests per second. It reproduced every table of the snapshot (2 series, 7 events,
104 markets, 840,841 candles, 208 coverage rows). Both snapshot files give the content digest
`15d471e2b2b6700e7bb137355c241c65df1d67ff0cca68fd2355464682992638`, while their file hashes differ
(`a9c3334d...` for the data the market baseline read, `a5155b3f...` for the rebuild).

### The window and the knowledge-cutoff guard

The window starts on 2026-07-01 (`evaluation.window_start`), the day after the June 2026 knowledge
cutoff listed for every default model. A model that may have read about an outcome would leak it, so
`run_backtest` first calls `assert_window_after_cutoffs`
([models/pricing.py](../src/pmfa/models/pricing.py)), which refuses to start the run, naming each
offending slot, if any assigned model's listed cutoff (`models.catalog`) falls on or after the window
start. The manifest records each slot's model, effort and listed cutoff.

The guard checks the assigned models, so a backtest also runs with the server-side refusal fallback
off, whatever `models.refusal_fallback` says (`backtest_config` in
[world/backtest.py](../src/pmfa/world/backtest.py)): with it on, a request that one model declines
would be answered by another model whose cutoff was not checked. A declined request is an unusable
answer instead.

### Two schedules

[schedule.py](../src/pmfa/evaluation/schedule.py) builds two deterministic lists from the snapshot
and the corpus:

| Schedule | What it is | Used for |
| --- | --- | --- |
| Scoring points | Every settled event closing in the window, at fixed horizons of 7, 3 and 1 days before close. A point before the window start or before the event opened is skipped, with the reason recorded. | The forecast metrics. Every system forecasts every listed market of the event as of the point. When the pipeline runs, the outcome resolver writes back, before each point's forecasts, every result the snapshot exchange shows as settled at the point's as-of time: the pipeline's paper account settles those markets, its stops read them, and its Critic is given up to five of the pipeline's earlier forecasts that resolved before the as-of time (counted in whole seconds), same category first. The market and the one-call baselines read no outcome. The pipeline's episodes size, gate and fill on one paper account, and its orders are not reported as trades. |
| Trading triggers | Every corpus document published in the window, in time order, as a new-document trigger at its publish time. | The trading simulation. The full pipeline runs on one continuous simulated clock, so holdings, the ledger and the bankroll carry forward. The outcome resolver settles what had settled before each episode starts (at its trigger's time, or later after a late start; see "Leakage controls"), and the rest at the end, once the last order's outcome has passed. |

The 2026-11-25 data gives 21 scoring points (7 events at 3 horizons) and 55 trading triggers; the
rebuild of 2026-11-27 that the paid runs read gives 21 and 56.

### Systems compared

| System | What it is | What comparing it isolates |
| --- | --- | --- |
| `market` | The market's price at the as-of time, from the latest candle at or before it: the YES mid when both sides are quoted, else the last trade clamped into the standing quote (a trade from weeks ago above a no-bid ask scores at the ask). No model. | The baseline. Brier skill is measured against it. |
| `prompt_only` | One call to the baseline slot (`claude-opus-5-5`, high effort, the strongest model in the pipeline) with the event's rules and markets and no passages. | Against `market`: what the model adds from the question alone. |
| `single_pass` | The same call with the passages retrieved as of the as-of time, ranked by similarity, recency and origin. | Against `prompt_only`: what retrieval adds. |
| `single_pass_similarity` | The same with similarity-only ranking. Not in the default `evaluation.systems`; request it with `--systems`. | Against `single_pass`: what recency- and origin-aware ranking adds. The two retrieve over the same queries, built in code, and differ only in ranking. |
| `pipeline` | A full episode from a schedule trigger: research, the scenario tree with Generator and Critic, aggregation. | Against `single_pass`: what the tree search and separated roles add. It also uses different models per role (see [pmfa.toml](../pmfa.toml)), so the comparison is of the two designs as configured, not of one factor alone. |

No system sees the market price. The pipeline's score uses its forecast before shrinkage toward the
market; shrinkage only enters sizing. A system that makes no forecast (a model error, or a pipeline
episode that ends before forecasting, such as `no_evidence`) abstains, with the reason in the
per-forecast table. In `pmfa backtest` nothing scripted stands in for a model: without an API key,
the systems that need one are recorded, when requested, as "not run: no API key" and produce no
rows. The rehearsal script below supplies fixed rules instead, and `pmfa report --publish` refuses
such a run.

### Metrics

[metrics.py](../src/pmfa/evaluation/metrics.py), [pnl.py](../src/pmfa/evaluation/pnl.py) and
[summary.py](../src/pmfa/evaluation/summary.py), grouped by
[run_metrics.py](../src/pmfa/evaluation/run_metrics.py):

- **Brier score**: the mean of (probability − outcome)², lower is better, per horizon and pooled.
- **Brier skill against the market**: 1 − system Brier ÷ market Brier on exactly the same rows.
  Above zero beats the market.
- Both are reported two ways: on the forecasts a system made ("answered"), and with every abstention
  scored as the market price, so a system cannot raise its skill by abstaining on hard questions.
- **Reliability**: a table over ten equal-width bins and the expected calibration error.
- **Simulated P&L after fees** of the trading pass, against not trading (which earns zero); the
  equity curve; maximum drawdown; P&L split by routing tier (auto, approve-tier fills tagged as
  would-be-auto, other approve-tier fills).
- **Where the error comes from**: each system's summed squared error split by forecast
  probability (below 0.10, 0.10 to 0.90, above 0.90), with the share of its largest event and of
  its three largest markets.
- **Episode tallies**: exits by reason, gate rejections by reason, routing tiers, and cost, model
  calls and latency per episode; for each pass, the first episode that ended `halted` and how many
  ended halted from then on.
- **Pruning audit**: how much posterior mass fell on scenarios the search had frozen, and how often
  the most likely path at resolution ran through a frozen one
  ([decision 0025](decisions/0025-pruning-audit.md)).
- **Fill pricing**: how many orders met a one-minute candle, the hourly fallback, or an empty book.
- **Where the market price came from**: how many prices were a mid and how many a last trade (and
  how many of those were clamped into the quote), with the quote's age (time since it last changed,
  which is not staleness: a standing quote is still the quote) and the last trade's age reported
  apart.
- **Left out of scoring**: calendar releases with no event in the snapshot, events the snapshot
  builder dropped (recorded in the snapshot manifest with the reason), events and points not
  scored, markets with no price at a point, and forecasts left out for want of a final result.

### Statistics

Every interval is a 95% percentile bootstrap that resamples whole events, not markets
([bootstrap.py](../src/pmfa/evaluation/bootstrap.py)): 2,000 resamples, seeded with
`evaluation.seed` (20261124), so the same rows give the same interval. Markets in one event resolve
on the same number (five per Fed meeting, twenty or more per CPI release), so resampling markets
would treat correlated rows as independent and overstate the sample. Reports show rows, markets and
events side by side. With fewer than two events there is nothing to resample between, and the bounds
are reported as not defined.

The intervals are wide because the window holds few events: 7 so far, four CPI events and three Fed
events. No KXCPIYOY event exists for the October 2026 CPI release (2026-11-10): the exchange lists
none, so that release has nothing to score. Each report lists such releases under "Left out of
scoring". Forecasts of one event at 7, 3 and 1 days are not independent either; the pooled row keeps
an event's rows together across horizons, the per-horizon rows cannot. No difference on this sample
separates skill from luck. The harness is the deliverable; its numbers are a pilot.

### Leakage controls

| Control | Where |
| --- | --- |
| The as-of rule is inside the ports. The snapshot exchange shows quotes, listings and results only up to the simulated clock; the frozen evidence port returns only documents published at or before the as-of time; every retrieval index filters on publish or resolution time inside the read from Chroma, before any row is ranked. | [snapshot/reader.py](../src/pmfa/world/snapshot/reader.py), [evidence/corpus.py](../src/pmfa/world/evidence/corpus.py), [knowledge/index.py](../src/pmfa/knowledge/index.py) |
| A canary document dated one day after the window, containing `evaluation.canary_text` and the words every query uses, sits in the evidence index but not in the corpus. A guard on the knowledge port raises `LeakageDetected` the moment any retrieval returns it, and every finished episode is scanned for it. One hit aborts the run and marks it aborted. The manifest's `leakage_checks` counts the retrievals and episodes checked, and the report says so; a market-only run builds no index, so its canary is not exercised. Dated after every as-of time, the canary catches a missing as-of filter, not one that lets documents through hours or days late. | `CanaryGuard`, `assert_episode_clean` in [world/backtest.py](../src/pmfa/world/backtest.py) |
| Every decision reads the order book as of the as-of time; only the paper fill is priced from a later candle, and no role or decision sees that book (see "Fill assumptions and their limits" below). The order's outcome, filled or not, has a time: the end of the candle that priced it, or, when no candle was found, an hour after the arrival time (the end of the hour searched), or the arrival time when the market had closed by then (see "Fill assumptions and their limits"). The fills are stamped with it and the order carries it as `outcome_at`. The paper account's balance and positions are read as of the clock, each equity point values the account as of its own time, and the stops that read orders (fill failures, a changed source) count an order only from its outcome time on. So no decision made before that time sees the order's price or outcome, not even a second episode at the same clock time. | [snapshot/book.py](../src/pmfa/world/snapshot/book.py), [execution/paper.py](../src/pmfa/execution/paper.py), [execution/halt.py](../src/pmfa/execution/halt.py) |
| In the trading pass an episode starts at the latest of its trigger's time, the clock's time and the latest stored order outcome. An episode that starts later than its trigger runs with that later time as its as-of time, and the report counts these late starts. The scoring pass keeps its fixed as-of times and relies on the time filter of the row above. | `_trading_pass` in [evaluation/backtest.py](../src/pmfa/evaluation/backtest.py) |
| No web access for data: the backtest world's exchange is the snapshot, its evidence is the stored corpus, and neither holds an HTTP client; the only network calls are the model calls through the gateway. | `build_backtest_world` in [world/backtest.py](../src/pmfa/world/backtest.py) |
| The response cache key includes the as-of time, which every role input carries, so a question asked at a later time is a different entry. | [models/cache.py](../src/pmfa/models/cache.py) |
| The knowledge-cutoff guard described above, and no server-side refusal fallback in a backtest, so only the assigned models can answer. | [models/pricing.py](../src/pmfa/models/pricing.py), called first in [evaluation/backtest.py](../src/pmfa/evaluation/backtest.py); `backtest_config` in [world/backtest.py](../src/pmfa/world/backtest.py) |

### Cost controls

- **Dry run.** `--dry-run` writes the manifest with the plan and prints model calls and dollars per
  system, with its token assumptions, and calls no model
  ([estimate.py](../src/pmfa/evaluation/estimate.py)). A call is priced from the mean recorded cost
  of the same task on the same model in the response cache when there is one, and from assumed
  tokens times the catalog price otherwise (baseline calls always use the assumptions, because the
  cache does not record whether an answer had passages). The floor assumes every pipeline episode
  stops after its first call; the ceiling bounds every call an episode can make, with each
  evidence follow-up's re-score priced on the critic slot of its level. When the ceiling exceeds the
  run's cap, the plan says the run would stop partial.
- **Dollar cap per run.** The gateway's run meter enforces `budget.max_usd_per_run` (default $100)
  before every call ([meter.py](../src/pmfa/models/meter.py)). The API client retries a failed
  request by itself (twice by default), so one call can be up to three sends, each of which the
  provider may bill. Before each call the meter reserves the worst case of all of them: an upper
  bound of the prompt's input tokens plus the full output limit, priced on the assigned model,
  times the sends. A call that could take the run past the cap is not sent. A call that returns is
  charged the usage it reports; one that fails in the API client is charged the whole reservation.
  What the cap promises: the meter never ends above it, as far as the input-token bound holds. What
  the meter cannot see: when the client retried a send that timed out and the retry succeeded, the
  call is charged at the successful send's reported usage only, though the provider may have
  billed the first send too. A worst-case charge is not known spending, so the manifest's `usage`
  counts it apart (`failed_calls`, `failed_cost_usd`), and the report then says how much of the
  total charged against the cap is the worst-case price of calls that failed before reporting
  their usage, which the provider may have billed less or nothing for. When the cap trips, the run
  stops cleanly,
  is marked partial, and writes everything it ran. Each system's status then says how far it got:
  `run` when it finished everything planned, `partial: k of n points` (and `j of m triggers` for the
  pipeline, counting the trigger whose episode the cap ended `error`) when it stopped part way, `not run: ...` when the cap came before its first forecast.
  The report marks the rows of a system scored on fewer points, and shows no P&L when the trading
  pass ran no trigger. `--cap` changes it for one run.
- **Response cache.** Validated answers are stored on disk by content under `data/cache/models`, so
  rerunning the same questions costs nothing.
- **Subsample first.** `--limit N` keeps an evenly spaced subsample of N scoring points and N
  triggers; the manifest lists what was left out.
- **Per-episode caps**: 30 model calls and $2.00 per episode, the dollars reserved and charged the
  same way as the run's. Because each call reserves three sends' worst case, a call is refused once
  the episode's charges exceed the cap minus three times its worst case: at the defaults, about
  $0.89 before a depth-1 score on Opus 5.5 (worst case about $0.37) and about $1.45 before a deeper
  score on Sonnet 5.5 (about $0.18).

### Fill assumptions and their limits

A backtest order meets two books ([build_backtest_world](../src/pmfa/world/backtest.py)):

- **The decision book** is the snapshot's book as of the as-of time: one level per side from the
  latest candle that ended at or before it. Every decision reads it: sizing, the price re-read
  before sending, the recompute when nothing is offered at the limit, the gate, and routing's price
  move. Nothing priced after the as-of time reaches a decision.
- **The fill book** is what the order actually fills against, built from one candle after the
  order is sent ([world/snapshot/book.py](../src/pmfa/world/snapshot/book.py)). No decision sees it,
  so a limit that this later candle does not meet leaves the order unfilled.

The fill book:

- An order arrives 60 seconds after the as-of time (`execution.backtest_latency_seconds`).
- It meets the one-minute candle containing the arrival time, at the worst touch of that period:
  buying YES pays the period's highest YES ask, buying NO pays 1 minus its lowest YES bid.
- Each level holds 10% of that candle's volume (`execution.backtest_volume_share`), floored to whole
  contracts. Orders are immediate-or-cancel; the unfilled remainder is dropped, and taker fees are
  paid on every fill.
- The liquidity floor is a proxy: dollars traded in the trailing 60 minutes instead of dollars
  resting near the touch.
- The fill book is dated at the end of the candle that priced it: up to a minute after the arrival
  time on a one-minute candle, up to an hour on the hourly fallback. When no candle is found it is
  dated an hour after the arrival time, the end of the hour searched, and when the market had closed
  by the arrival time, at the arrival time. That date is the order's outcome time: the paper
  account, the equity points and the stops that read orders (fill failures, a changed source) count
  the order only from then (see "Leakage controls").
- In the trading pass the next episode does not start before that time, so an episode can start
  later than its trigger, with the later time as its as-of time. `metrics.json` counts these late
  starts and the report prints the count in "How each fill was priced". The scoring pass keeps its
  fixed as-of times and relies on the time filter.

The limits: Kalshi's history has no order-book depth, so liquidity is inferred from candle volume.
One-minute candles exist only for minutes in which a quote or trade changed, so they are sparse; when
none contains the arrival time, the hourly candle is used and the fill is marked coarse. The book is
empty and nothing fills when neither candle holds the arrival time, when the market has closed by
the arrival time, or when the candle's volume times `execution.backtest_volume_share` is under one
contract. A side is empty when the candle has no quote to price it from: buying YES needs a YES ask
below 1, buying NO a YES bid above 0. Each report counts how every order was priced. Simulated P&L
is not evidence of tradable edge. With no human present, approve-tier proposals are filled and
tagged, and reported apart from auto-tier ones.

What the sparse candles mean for a trading simulation was measured with
[scripts/fill_coverage.py](../scripts/fill_coverage.py) on the 2026-11-25 data. At the 55 news
triggers of the trading pass there are 4,086 open market sides; 204 of them (5%) pass the $500
liquidity floor (`caps.liquidity_floor_dollars`). Of those 204, 118 (58%) had contracts at any price
on their side in the candle an order would meet and 86 (42%) had none. Of the 118, 73 (36% of the
204) had contracts at or below the as-of ask. The script counts contracts at any price for the first
count, and an order whose limit does not meet the candle's touch still fills nothing. In a backtest
the book a decision reads has one level per side, so an order's limit is that as-of ask snapped up
to a valid tick, and the second count is the closer one: 131 of the 204 (64%) had nothing at or
below it. The candle an order would meet was a one-minute candle 129 times, the hourly fallback 73
times, and missing twice. 35 of the 55 triggers had at least one liquid side with contracts to fill
against. The script uses the triggers' own times, so a start delayed by an earlier order's outcome
is not modelled.

A backtest applies the same stops as the live modes
([execution/halt.py](../src/pmfa/execution/halt.py)), and both passes start with an equity point at
the window's start, the bankroll the stops measure from. When the pipeline runs, both passes settle
outcomes as the clock passes them (the scoring pass before each scoring point, the trading pass
before each episode), so the stops read settled results in both. Two of the stops were expected to
trip early: the fill-failure stop in the trading pass, and the calibration stop in either pass. In
the paid runs the calibration stop did and the fill-failure stop did not.

The fill-failure stop trips when more than `oversight.fill_failure_halt_fraction` (0.10) of the last
`oversight.fill_failure_window` (10) orders did not fill, that is two or more in ten, once ten
orders exist. With 42% of the liquid sides above having no contracts at any price in the candle an
order would meet, and 64% none at or below the as-of ask, the trading simulation is likely to halt
itself on fill failures early. That was the expectation, and it was not what happened: the two
published runs' trading passes placed 7 and 9 orders before the calibration stop halted them, so
the fill-failure stop never had the ten orders it needs. 3 and 5 of those orders filled.

The calibration stop trips for a category when the expected calibration error of the pipeline's
resolved ledger entries is above `routing.calibration_error_max` (0.10) at each of three weekly
checkpoints (now, one and two weeks before; `oversight.calibration_halt_weeks` = 2), each holding at
least `routing.calibration_min_resolved` (30) entries (`calibration` in
[state/store.py](../src/pmfa/state/store.py)). The ledger holds one entry per market per forecast,
so one CPI release (21 or 26 markets) forecast twice already passes 30. The window's first CPI
release, June 2026 (`KXCPIYOY-26JUN`, closed 2026-07-14), is the one that surprised the market: the
market's own prices on its 63 scored rows have an expected calibration error of 0.140, against
0.0559 over all 312 rows (computed from the market baseline's `forecasts.csv` with ten equal bins, as
[metrics.py](../src/pmfa/evaluation/metrics.py) does). An agent whose forecasts of that release are
no better calibrated than the market's would trip the calibration stop about two weeks after it,
near the end of July, in the scoring pass and in the trading pass alike, and neither would place an
order for the rest of the window. What was observed: the calibration stop tripped in both passes of
both published runs, but on `fed_decision`, not `cpi`, and later than expected. The scoring pass
halted on 2026-10-25 in both runs; the trading pass on 2026-10-07 under the earlier model
assignments and on 2026-10-02 under the current ones. The pipeline abstained on every scoring
forecast of the June CPI release (see [Results](#results)), so that release, on which the
expectation rested, gave the scoring pass's ledger no entries.

Nobody resumes a halt in a backtest: once a stop trips, the later episodes of that pass still run,
and every one that reaches the gate has already forecast and spent model calls, ends `halted` there
and sends no order. An episode that exits earlier, such as `no_match` or `no_edge`,
never reads the halt and keeps that exit; `self_halts` in `metrics.json` counts how many ended
halted from then on. The report states each pass's halt under "Exits by reason", and under
"Simulated trading after fees" says that the trading figures describe the run only up to the halt.
A halt in the scoring pass stops only its orders: each forecast is made before the gate, so every
scoring point is still forecast and scored. `pmfa backtest --no-trade` runs the scoring pass alone.
Setting `oversight.fill_failure_window = 0` in the configuration a run reads turns the fill-failure
stop off; `oversight.calibration_halt_weeks` and `routing.calibration_error_max` are the settings
behind the calibration stop (the second also decides the auto tier). Whether these stops should apply
inside a backtest is an open question.

### What a run writes and what is committed

`pmfa backtest` writes a run directory under `runs/` (ignored by git), named `<date>-<run name>`:
`manifest.json` (configuration, model ids, effort levels and listed cutoffs, window, commit and,
when the working tree was dirty, the changed and untracked paths, snapshot and corpus manifests, the
snapshot's content digest (`snapshot_content_sha256`) and file hash (`snapshot_sha256`), a digest of
the corpus content hashes, plan, progress, usage, the canary checks, and the leakage, cost and fill
statements), `forecasts.csv` (one row per system, market and as-of time, with the outcome, the
market price and any abstention note), `trades.csv`, `episodes.jsonl` (the run's episodes in the
order it made them, the scoring pass first), `metrics.json`, and `traces/` (up to three full
pipeline episodes saved as replayable examples, each checked by replaying it). A saved trace holds
the store's starting state as of its episode's as-of time and nothing dated later ([decision
0043](decisions/0043-trace-starting-state.md)). Besides the scores, `metrics.json` holds each
system's `error_concentration` (its summed squared error by price band, largest event and three
largest markets, which the report prints as "Where the error comes from"), `self_halts` (for the
scoring and the trading pass, null or the first halted episode with its trigger, start time and
reason, and how many episodes ended halted from then on), and, when a trading pass ran,
`late_starts` (how many trading episodes started later than their trigger, of how many, and the
longest wait in seconds). `pmfa report RUN_DIR` adds `report.md` and `figures/` from the manifest
and metrics alone ([report.py](../src/pmfa/evaluation/report.py)). When the scoring pass ran
pipeline episodes, the report says above its first per-pass table, in "Routing tiers", that the
pass's points follow the calendar and never wait for an earlier order's outcome, so its tiers and
its exits after the forecast step say little about trading. `--publish NAME` copies `manifest.json`,
`forecasts.csv`, `metrics.json`, `report.md`, `figures/` and `traces/` to `evaluation/runs/NAME/`,
and the published manifest's `outputs` lists exactly those files. It refuses a run whose models were
supplied by the caller (scripted answers in a test, or a rehearsal): it prints `not published: ...`,
exits 1 and copies nothing to `evaluation/runs/` (the report is still built in the run directory).
It refuses a dry run, an aborted or unfinished run, and a run directory missing a file of the set
the same way, so an earlier publication of that name is left as it was.
`trades.csv` and `episodes.jsonl` stay in the local run directory. With `--scores-only`, the
per-forecast table and the traces stay there too: they hold exchange prices, which Kalshi's
Developer Agreement does not allow to be shared without permission
([Sources and credits](#sources-and-credits)), so only the manifest, the metrics, the report and its
figures are published, and the published manifest's notes say so. The trades (`trades.csv`) are
never published. The published metrics leave out the parts that hold exchange prices or from which
one can be worked out, and the report and figures are drawn again from them:

- every dollar result of the trading simulation, whenever it made a fill: realized P&L, fees and
  open cost in total and per routing tier, the maximum drawdown and the P&L interval are null.
  Whole contracts, cent prices and the fee schedule leave a single answer for one trade's profit
  and fee, a routing tier or an event can hold a single fill however many there are in all, and an
  interval over two events is twice each event's result. Counts stay, and the publication says how
  many fills there were and whether the result was a gain, a loss, or neither. A self-halt reason
  of the daily loss stop or the drawdown states the day's starting or the peak equity, so it is cut
  to the condition's name; other halt reasons hold no dollars and stay whole;
- the equity curve, P&L by market and by event, and each system's event and markets with the
  largest share of the error;
- the mean of a bin of the market's reliability table holding fewer than five forecasts: the
  market's forecasts are exchange prices, so such a mean is one or a few of them. When exactly one
  bin is withheld the market's calibration error is withheld too, since that error is a
  count-weighted sum over the bins and would give the mean back. The other systems' bins hold
  their own forecasts and are published;
- every system's reliability table in which abstentions are scored as the market price, with its
  calibration error. Set beside the answered table, it gives the market's price on the abstained
  forecasts. Its forecast count stays.

What is published are aggregate scores and counts, model-call costs, and the run's manifest. They
are aggregates, not a promise that nothing about a price can be inferred from them. Each system's
scores are published with the market's score on the same forecasts beside them, so where one system
answered forecasts that another did not (it abstained, a call failed, or a point was not run), the
difference is the market's summed squared error on exactly those forecasts. Over the twenty-odd
markets of an inflation event that is one more aggregate. Over a few forecasts it is not: a rate
decision has five markets whose prices nearly determine one another, so their sum gives the prices
back. So in each horizon, and among the news-triggered forecasts, the forecasts one system answered
and another did not, and the forecasts the run holds that a system did not answer, must number zero
or at least ten. Otherwise the run is refused as scores only, before anything is written or
deleted: `pmfa report --publish NAME --scores-only` prints `not published: this run cannot be
published as scores only: ...` and exits 1. Keep such a run unpublished, or run it again so that
those forecasts are answered (answers already in the response cache cost nothing).

The owner chose scores only for
every run with model forecasts (2026-11-27). A run made from a working tree with uncommitted changes
says so in its report, in the published manifest's notes and in a warning when it is published: its
commit does not hold exactly the code that produced it.

## Results

### The market baseline (2026-11-26)

The market's own score is published in full as
[evaluation/runs/2026-11-26-market-baseline/](../evaluation/runs/2026-11-26-market-baseline/report.md).
No Anthropic API key was available, so it requested the market alone (`systems_requested` in its
manifest) and its report lists the other systems as "not requested". It made no model call and
spent $0.

| Horizon | Forecasts | Markets | Events | Market Brier score | 95% interval |
| --- | --- | --- | --- | --- | --- |
| all | 312 | 104 | 7 | 0.0345 | 0.0107 to 0.0775 |
| 7 days | 104 | 104 | 7 | 0.0376 | 0.0116 to 0.0799 |
| 3 days | 104 | 104 | 7 | 0.0330 | 0.0091 to 0.0759 |
| 1 day | 104 | 104 | 7 | 0.0329 | 0.0095 to 0.0760 |

What these numbers mean:

- They describe the market, not the agent. They are the bar: a system has positive skill only if
  its Brier score on the same rows is below these. The market's skill against itself is 0 by
  definition.
- The scores are low because most rows are priced near 0 or 1: 185 of 312 prices sat below 0.10 and
  82 above 0.90, mostly far strikes of CPI ladders. Those rows are not all easy. Of the market's
  summed squared error over the 312 rows, 10.7661, the 185 rows priced below 0.10 carry 0.5%, the
  45 rows from 0.10 to 0.90 carry 45.6%, and the 82 rows above 0.90 carry 53.9%. Six of those 82
  rows carry 53.4% on their own: KXCPIYOY-26JUN-T3.5 and T3.6, priced 0.975 to 0.99 at all three
  horizons, both resolved NO. One event, KXCPIYOY-26JUN, carries 69.5% of the error (63 rows), and
  three of its markets carry 26.9% (T3.5), 26.5% (T3.6) and 14.2% (T3.7), three rows each; T3.7 was
  priced 0.705 to 0.725 and also resolved NO. So the market's score on this sample rests mostly on
  one release that surprised it. Since most of the market's error sits in a handful of rows of that
  one event, a system's skill against the market is likely to be decided mostly there. The report
  shows the split under
  [Where the error comes from](../evaluation/runs/2026-11-26-market-baseline/report.md#where-the-error-comes-from).
- The market sharpens slightly toward the close (0.0376 at 7 days, 0.0329 at 1 day), but the
  intervals overlap almost entirely.
- The market's expected calibration error over all horizons is 0.0559.
- 226 of 312 prices came from the last trade, because one side of the quote was empty (mostly far
  strikes with no bid). The standing quote was fresh on most rows (median 0.45 hours since it last
  changed); the last trades were older (median 60.5 hours). 18 of those trades lay outside the
  standing one-sided quote and were clamped to it, which moves the pooled Brier score by less than
  0.000001.

This run is market-only: it built no retrieval index and made no retrieval
(`leakage_checks` in its [manifest](../evaluation/runs/2026-11-26-market-baseline/manifest.json)),
so the canary guarded nothing in that run; there the as-of rule applied to the snapshot's price
reads. The tests exercise the canary, for example
[tests/evaluation/backtest/test_backtest.py](../tests/evaluation/backtest/test_backtest.py), where a
canary in a retrieval result aborts the run.

### The paid runs (2026-11-27 and 2026-11-28)

No system forecast better than the market's price, in any paid run. The full pipeline scored worse
than the market. The sample is 7 settled events, so every interval is wide and nothing here
separates skill from luck.

Five runs with model calls were made, in this order. Every one read the same frozen data (the
rebuild of 2026-11-27: 7 settled events, 104 markets, 56 documents). Each full run scored 312
forecasts per system (104 markets at 7, 3 and 1 days before the close) and reproduced the market's
numbers above exactly. "New answers" were paid for; the rest came from the response cache.

| Run | Date | Commit | What ran | New answers | Cost | What it was for |
| --- | --- | --- | --- | --- | --- | --- |
| `2026-11-27-scoring` | 2026-11-27 | f26a4be | Scoring pass only; market, `prompt_only`, `single_pass`, `pipeline`; earlier model assignments | 195 | $8.2630 | First pilot, and the first paid run. Not published. |
| `2026-11-28-full` | 2026-11-28 | 129a77e | Both passes, all five systems; earlier model assignments | 166 | $7.5324 | Second pilot, and the first trading pass. Not published. |
| `2026-11-28-final` | 2026-11-28 | b7ef30d | Both passes, all five systems; earlier model assignments | 438 | $12.5187 | Published as scores only, as `2026-11-28-earlier-models`. |
| `2026-11-28-opus-pilot` | 2026-11-28 | 0898c56 | One scoring point and one trigger, all five systems; current model assignments | 3 | $0.1021 | A check of the new assignments before the full run. Not published. |
| `2026-11-28-opus` | 2026-11-28 | 0898c56 | Both passes, all five systems; current model assignments | 476 | $13.5998 | The headline run. Published as scores only, as `2026-11-28-opus`. |
| Total | | | | 1,278 | $42.0160 | Of the $100 budget. |

Each published run was then run again from the cache under a $2 cap (`2026-11-28-final-rerun` and
`2026-11-28-opus-rerun`), for $0.0000, to check that it repeats. Both runs were published with
`pmfa report --publish NAME --scores-only` at commit c83cc5b. Their scores-only folders are not in
the repository yet; they will be added under `evaluation/runs/`. Until then, every number below is
quoted from the runs' own reports.

The earlier model assignments put the first-level Critic and the three baselines on Fable 5.2 (high
effort), the deeper Critic on Sonnet 5.5 (high), and the Generator, the Researcher, the Monitor and
the fast path on Haiku 5.5. The current ones, set by the owner on 2026-11-28
([decision 0046](decisions/0046-models-by-reasoning-needed.md)), put the first-level Critic and the
baselines on Opus 5.5 (high); the deeper Critic (high), the Generator (medium) and the fast path
(low) on Sonnet 5.5; and the Monitor (low) and the Researcher (medium) on Haiku 5.5.

### The headline run: current model assignments (2026-11-28-opus)

Made at commit 0898c56 under a $30 cap. It completed on its first attempt in 58 minutes (05:00:51
to 05:59:05 UTC) and cost $13.5998 for 476 new answers; 145 more came from the cache. It made 624
calls, with 3,859,320 input and 439,172 output tokens.

**Scores.** Every interval is a 95% bootstrap over whole events. Skill is 1 − Brier ÷ the market's
Brier on the same forecasts; above zero beats the market. Only the pipeline abstained, so it has
two rows per horizon: on the forecasts it answered, and on all of them with each abstention scored
as the market's price.

| System | Horizon | Forecasts | Brier score (95% interval) | Market on the same forecasts | Skill (95% interval) |
| --- | --- | --- | --- | --- | --- |
| `market` | all | 312 | 0.0345 (0.0107 to 0.0775) | 0.0345 | 0 |
| `market` | 7d | 104 | 0.0376 (0.0116 to 0.0799) | 0.0376 | 0 |
| `market` | 3d | 104 | 0.0330 (0.0091 to 0.0759) | 0.0330 | 0 |
| `market` | 1d | 104 | 0.0329 (0.0095 to 0.0760) | 0.0329 | 0 |
| `prompt_only` | all | 312 | 0.0843 (0.0573 to 0.1280) | 0.0345 | -1.4432 (-7.9654 to 0.1228) |
| `prompt_only` | 7d | 104 | 0.0813 (0.0585 to 0.1207) | 0.0376 | -1.1604 (-6.1915 to 0.1769) |
| `prompt_only` | 3d | 104 | 0.0840 (0.0532 to 0.1316) | 0.0330 | -1.5485 (-10.0617 to 0.1899) |
| `prompt_only` | 1d | 104 | 0.0876 (0.0582 to 0.1342) | 0.0329 | -1.6608 (-10.6361 to -0.0044) |
| `single_pass` | all | 312 | 0.0671 (0.0327 to 0.1103) | 0.0345 | -0.9433 (-5.5927 to 0.0477) |
| `single_pass` | 7d | 104 | 0.0502 (0.0251 to 0.0898) | 0.0376 | -0.3352 (-3.1895 to 0.4523) |
| `single_pass` | 3d | 104 | 0.0859 (0.0353 to 0.1411) | 0.0330 | -1.6058 (-8.4438 to -0.3908) |
| `single_pass` | 1d | 104 | 0.0650 (0.0335 to 0.1045) | 0.0329 | -0.9746 (-7.6308 to 0.0682) |
| `single_pass_similarity` | all | 312 | 0.0597 (0.0378 to 0.0893) | 0.0345 | -0.7306 (-4.3714 to 0.1400) |
| `single_pass_similarity` | 7d | 104 | 0.0589 (0.0335 to 0.0942) | 0.0376 | -0.5667 (-3.2956 to 0.3351) |
| `single_pass_similarity` | 3d | 104 | 0.0593 (0.0381 to 0.0881) | 0.0330 | -0.7987 (-5.6530 to 0.0706) |
| `single_pass_similarity` | 1d | 104 | 0.0609 (0.0394 to 0.0921) | 0.0329 | -0.8497 (-6.3828 to 0.0414) |
| `pipeline`, answered | all | 249 | 0.0529 (0.0260 to 0.0977) | 0.0132 | -3.0126 (-4.7873 to -1.3141) |
| `pipeline`, answered | 7d | 83 | 0.0574 (0.0278 to 0.1176) | 0.0170 | -2.3679 (-3.8365 to -1.2503) |
| `pipeline`, answered | 3d | 83 | 0.0496 (0.0199 to 0.0970) | 0.0113 | -3.3888 (-7.0280 to -1.0423) |
| `pipeline`, answered | 1d | 83 | 0.0518 (0.0266 to 0.0868) | 0.0112 | -3.6126 (-7.1292 to -1.2196) |
| `pipeline`, abstentions as market | all | 312 | 0.0662 (0.0332 to 0.1069) | 0.0345 | -0.9189 (-4.2462 to -0.1680) |
| `pipeline`, abstentions as market | 7d | 104 | 0.0698 (0.0336 to 0.1172) | 0.0376 | -0.8561 (-3.2717 to -0.1840) |
| `pipeline`, abstentions as market | 3d | 104 | 0.0635 (0.0268 to 0.1075) | 0.0330 | -0.9266 (-5.4878 to -0.1402) |
| `pipeline`, abstentions as market | 1d | 104 | 0.0653 (0.0317 to 0.1011) | 0.0329 | -0.9828 (-5.6926 to -0.1509) |

Every system scored worse than the market at every horizon. With abstentions scored as the market,
the pipeline (0.0662) is level with `single_pass` (0.0671) and ahead of `prompt_only` (0.0843), and
`single_pass_similarity` (0.0597) is ahead of both, but every interval overlaps every other. On the
forecasts it answered, the pipeline's skill interval lies wholly below zero: the market was nearly
right on those forecasts (0.0132), and the pipeline was not.

**Calibration.** The expected calibration error on answered forecasts: market 0.0559, `prompt_only`
0.0814, `single_pass` 0.0421, `single_pass_similarity` 0.0612, pipeline 0.0467 (on its 249
forecasts). A lower calibration error than the market's did not mean a better Brier score: a
system can be right on average across a bin and still far from the outcome on each question.

**Abstentions.** The three one-call systems answered every forecast. The pipeline abstained on 63,
all of them the 63 forecasts of `KXCPIYOY-26JUN`, the window's first event: 42 `insufficient_origins`
and 21 `no_evidence`. The corpus starts at the window's start (2026-07-01), and the event closed on
2026-07-14, so almost no evidence about it had been published at its scoring points. It answered
the other 249, in 83 markets of 6 events.

**The scoring pass's exits.** Its 21 pipeline episodes ended `no_edge` 9 times (6 because no market
met the liquidity floor, 3 because the edge was below the minimum), `executed` 7, `halted` 2,
`insufficient_origins` 2 and `no_evidence` 1. None ended `error`, `low_coverage`, `rules_mismatch`
or on a budget cap, and the gate rejected nothing. The pass halted itself on 2026-10-25 on the
calibration stop: the `fed_decision` calibration error had been above 0.1 for two weeks (0.153 at
the halt). Its orders are paper orders at fixed calendar points and are not reported as trades.

**The trading pass.** It ran the pipeline at 56 news triggers. 16 came after the last stored event
had closed (every document from 2026-10-28 18:00 UTC on), so there was nothing to match. Of the 40
documents it saw, the Monitor matched 23: 6 to the Fed's July decision, 6 to September's and 8 to
October's, and 1 each to the July, August and September CPI events. Its 40 answers came from the
cache and are the same as in the run under the earlier assignments, whose Monitor model was the
same. Exits: `no_match` 33, `executed` 9, `no_edge` 8, `halted` 3, `no_evidence` 2,
`low_coverage` 1. The pipeline placed 9 orders and 5 of them filled. All 9 were approve-tier
proposals, sent as if approved and tagged, because no person is present in a backtest, and all were
priced from a one-minute candle. The simulation ended in a loss; the scores-only publication leaves
out its dollar figures. It halted itself on 2026-10-02 on the calibration stop (`fed_decision` error
above 0.1 for two weeks, 0.192 at the halt), and 3 of the 22 episodes from then on ended `halted`.
The gate rejected nothing, and no episode started late. With 9 orders, the fill-failure stop, which
needs ten, never applied.

**News-time scores.** The trading pass's forecasts are also scored at the news time: 168 forecasts
in 6 events, 153 answered and 15 abstained. On the answered ones the pipeline scored 0.0800 (0.0247
to 0.1553) against the market's 0.0506 on the same forecasts, a skill of -0.5827 (-1.0059 to
0.2609); with abstentions scored as the market, the skill is -0.5164 (-0.9097 to 0.2497).

**Cost.** A scoring episode cost $0.15 on average (median $0.14, at most $0.41), with 7.5 calls on
average (at most 17) and 47.9 model seconds (at most 125.5). A trading episode cost $0.15 on average
(median $0.00, at most $0.59), with 7.2 calls on average (at most 23). The new answers of the pilot
and the run together cost $13.7019:

| Task | Model | New calls | Cost |
| --- | --- | --- | --- |
| Critic's score, first level | Opus 5.5 | 77 | $4.5135 |
| Critic's score, deeper levels and fast path | Sonnet 5.5 | 120 (3 repaired) | $3.6973 |
| Generator | Sonnet 5.5 | 134 | $3.2566 |
| The three baselines | Opus 5.5 | 63 | $2.1406 |
| Researcher's passage selection | Haiku 5.5 | 85 | $0.0940 |
| Monitor's match and Researcher's query plan | Haiku 5.5 | 0 (all from the cache) | $0 |

No answer was served by a model other than the one assigned (0 of 1,277 cached answers), and no API
call failed.

**Checks.** The canary checked 185 retrievals and 77 episodes and found nothing. The three saved
traces replay and match. The pruning audit covers 38 resolved episodes: the mean posterior share on
frozen scenarios was 0.114, and the most likely scenario was a frozen one in 0.079 of them. The
rerun for nothing (`2026-11-28-opus-rerun`, 621 answers from the cache, $0.0000) reproduced every
block of `metrics.json`, the episodes block included; its `trades.csv` was identical byte for byte,
and its `forecasts.csv` identical apart from the run id. Only the run-level call count in the
manifests differed (624 against 621): an answer served from the cache added one call to the run's
total even when it had been repaired, which commit 6779abb corrected after the run.

### The run under the earlier model assignments (2026-11-28-final)

Made at commit b7ef30d, before the model assignments changed. It completed in 57 minutes and cost
$12.5187 for 438 new answers; 161 more came from the cache. Its baselines' answers were the pilots',
served from the cache.

| System | Answered | Brier, all horizons (95% interval) | Skill (95% interval) | Calibration error |
| --- | --- | --- | --- | --- |
| `market` | 312 | 0.0345 (0.0107 to 0.0775) | 0 | 0.0559 |
| `prompt_only` | 312 | 0.0945 (0.0607 to 0.1404) | -1.7392 (-8.9140 to -0.0883) | 0.1318 |
| `single_pass` | 312 | 0.0519 (0.0290 to 0.0813) | -0.5026 (-3.8993 to 0.2671) | 0.0406 |
| `single_pass_similarity` | 312 | 0.0578 (0.0345 to 0.0836) | -0.6741 (-4.1530 to 0.1436) | 0.0443 |
| `pipeline`, answered | 249 | 0.0657 (0.0268 to 0.1272); market 0.0132 | -3.9825 (-6.4373 to -1.3779) | 0.0563 |
| `pipeline`, abstentions as market | 312 | 0.0764 (0.0377 to 0.1244) | -1.2147 (-5.6991 to -0.2023) | |

By horizon, `single_pass` scored 0.0462, 0.0505 and 0.0588 at 7, 3 and 1 days, and
`single_pass_similarity` 0.0677, 0.0520 and 0.0536; the pipeline scored 0.0630, 0.0623 and 0.0719
on its answered forecasts and 0.0743, 0.0736 and 0.0814 with abstentions as the market. It abstained
on the same 63 forecasts for the same reasons. Its scoring pass ended `executed` 8, `no_edge` 8,
`halted` 2, `insufficient_origins` 2 and `no_evidence` 1, with no `error`, and halted itself on
2026-10-25 on the same calibration stop. In its trading pass the Monitor matched the same 23 of 40;
the exits were `no_match` 33, `no_edge` 9, `executed` 7, `low_coverage` 3, `halted` 2 and
`no_evidence` 2. It placed 7 orders and 3 filled (all approve tier, tagged, priced from a one-minute
candle); the result was a loss, and the calibration stop halted trading on 2026-10-07. The gate
rejected nothing and no episode started late. Its news-time scores: 168 forecasts in 6 events, 143
answered, Brier 0.0872 (0.0310 to 0.1712) against the market's 0.0453, skill -0.9225 (-1.5499 to
0.0576), and -0.6854 with abstentions as the market. A scoring episode cost $0.25 on average (at
most $0.39), a trading episode $0.15 (at most $0.52). The Critic's first-level score on Fable 5.2
took $9.52 of the new answers' cost (70 calls), its deeper score on Sonnet 5.5 $2.67 (95 calls, 2
repaired), and the Generator on Haiku 5.5 $0.19 (110 calls); passage selection, matching and query
plans took $0.13 together, and the baselines nothing new. The canary checked 192 retrievals and 77
episodes and found nothing, its three saved traces replay and match, and no answer was served by
another model (0 of 798 cached answers). Its pruning audit: the mean posterior share on frozen
scenarios was 0.054, and the most likely scenario was never a frozen one. Its rerun for nothing
(599 answers from the cache, $0.0000) matched `forecasts.csv`, `trades.csv` and every metrics block
except four call counts in the episodes block: two episodes with a repaired answer counted one call
fewer from the cache, which commit 0898c56 corrected before the headline run.

**The two runs compared.** Under the current assignments the pipeline's Brier score fell at every
horizon (on answered forecasts 0.0529 from 0.0657; with abstentions as the market 0.0662 from
0.0764), and on the news-time forecasts (0.0800 from 0.0872). `prompt_only` improved (0.0843 from
0.0945). `single_pass` got worse (0.0671 from 0.0519), mostly at the 3-day horizon, and
`single_pass_similarity` stayed about the same (0.0597 from 0.0578). Every one of these differences
sits inside overlapping intervals on 6 or 7 events, so none of them is a finding. The baselines
changed model too (Fable 5.2 to Opus 5.5), so the two runs differ in every model system, not only in
the pipeline, and neither the stronger Generator nor the Opus Critic can be credited with the
pipeline's change. The cost was about the same: the Generator on Sonnet 5.5 ($3.26 for 134 calls,
against $0.19 for 110 on Haiku) took back what the Critic on Opus 5.5 saved against Fable 5.2 ($4.51
for 77 calls, against $9.52 for 70).

### What the pilots exposed, and what changed before the published runs

The two pilots are not published: the code changed after each of them. With abstentions scored as
the market, the pipeline scored 0.0671 in the first (it abstained on 94 forecasts, 26 of them on an
error) and 0.0738 in the second.

The first pilot (scoring pass only) exposed three defects. One episode ended `error` because the
Critic scored one of three scenarios, and the repair retry covered only malformed answers; the
retry now covers an incomplete answer too (commit a8ebf42, before the third run). Saved traces
replayed with differences in their recorded model seconds; the seconds are now counted in whole
milliseconds (129a77e, before the second pilot). And the report said "No order was placed" for a
run without a trading pass (b7fc3a8). The first pilot's commit came before the one that forces the
server-side refusal fallback off in every backtest (9f0d8da); the pilot's settings had it off all
the same, and its manifest records `refusal_fallback = "off"` and a clean tree. The headline run
found no cached answer served by a model other than the one assigned.

The second pilot, the first with a trading pass, exposed two more. It did not repeat the first: from
the first scoring point with resolved forecasts (2026-08-05) on, the pipeline was asked different
questions, because the Critic's calibration examples, ledger rows that tie on similarity, came back
from the approximate vector index in a different order. About $4.55 of answers were paid for again.
Every index search is now exact and repeatable (8043c93, 3eb91b0;
[decision 0045](decisions/0045-exact-repeatable-search.md)), and since then a rerun for nothing
reproduces every score. And the Monitor refused almost everything. Before the change: 54 of 56
triggers ended `no_match` (16 with no open event, 38 refused), the Monitor matched 2 of the 40
documents it saw, and the simulation placed one order. It had read "bears on exactly one candidate"
as "states the resolving figure", and four CPI months had taken four of the five candidate places,
so the nearest Fed meeting was not offered. The candidates are now the next event of each series,
and the instruction says that a trigger bears on an event when it is evidence about how the event
will resolve (8ba15ed; [decision 0044](decisions/0044-match-next-event-of-a-series.md)). After the
change: the Monitor matched 23 of the same 40 documents in both published runs, 33 triggers ended
`no_match`, and the simulation placed 7 and 9 orders. The same incomplete Critic answer also
recurred once; b7ef30d fixed what a second check found in these fixes.

What was and was not changed after seeing results. The matching change was made after seeing that
54 of the second pilot's 56 triggers ended `no_match` and that the simulation placed one order; no
result of a matched episode had been seen beyond that one order. The scoring pass does not use the
match step, so the systems' scores at the fixed horizons are untouched by it; the trading pass and
the news-time scores are what it changed. The other fixes make an answer possible or repeatable,
and change no forecast already produced. Exact search does change which passages and calibration
examples a run is given (the exact nearest instead of an approximation), the same for every system,
and it was not chosen on a score. The model assignments changed at the owner's
instruction (commit 4e1de71, at 02:42 UTC on 2026-11-28, while the earlier-assignments run was
still running; it finished at 03:05). Between the two published runs, a failed API call also came
to be charged its worst case and to end its episode instead of the run (ac8d836), and a repaired
answer served from the cache to count the two calls it took (0898c56); neither published run had a
failed API call. Not changed between any two runs: the Generator's, Critic's and Researcher's
instructions, the beam search and its checks, the aggregation, the shrinkage toward the market
price, the sizing rule, the gate's limits, the routing thresholds and the stops' settings. Nothing
was tuned on a score. Each published run was made once at its commit and then rerun for nothing to
check that it repeats; neither was repeated to get a different number. These five runs and the
two free reruns are every backtest with a model that was made.

### What the results mean and do not mean

They mean that on this sample no system forecast better than the market's own price: the first
half of the evaluation's question has the answer no. The second half is not shown either way: with
abstentions scored as the market, the pipeline was level with one call with retrieved passages and
ahead of a single prompt, inside overlapping intervals, and under the earlier assignments it was
behind both one-call systems with passages.

They do not mean that the agent cannot beat the market, or that the architecture adds nothing.
Seven events cannot separate skill from luck: every interval overlaps every other, and the
differences between the two published runs are smaller than the intervals. The trading simulation
placed 7 and 9 orders, too few for its result to mean anything about edge, and its fills are
simulated from candles.

Weaknesses the runs showed, reported as they are and not fixed:

- The pipeline's score on the forecasts it answered is far worse than the market's on those same
  forecasts (0.0529 against 0.0132 in the headline run): the market was nearly right on them.
- The pipeline never forecast the event where the market was most wrong. The window's first event,
  `KXCPIYOY-26JUN`, carries 69.5% of the market's own error, and the pipeline abstained on all 63 of
  its forecasts in every run, because the corpus starts at the window's start.
- 16 of the trading pass's 56 documents came after the last stored event had closed (the snapshot
  holds settled events only), so they could match nothing.
- The calibration stop tripped in both passes of both published runs, on `fed_decision`. The
  fill-failure stop never had the ten orders it needs.
- The Critic's five calibration examples are often the same market at three horizons.
- A news-triggered episode can spend a whole depth-3 tree and then end `low_coverage` (three in the
  earlier-assignments run, one in the headline run).

### Running the systems that need a model

The paid runs above were made in the steps below, and the same steps repeat them. Before any paid
run, rehearse it.
[scripts/rehearse_backtest.py](../scripts/rehearse_backtest.py) drives the whole backtest over the
frozen data with a fixed rule in place of every model answer: every system at every scoring point
and the pipeline at every news trigger. It builds the retrieval indexes, sizes and gates orders
against real books, fills them from real candles, applies the stops, saves six traces and replays
each one, and writes a report to `runs/<date>-rehearsal`, which git ignores. It needs no key, costs
nothing and takes about a minute. It exits 0 only when the run completed with no scoring point or
trading trigger left unrun; the pipeline ran in both passes, episodes got past matching in both,
and no pipeline episode ended `rules_mismatch`, `low_coverage` or `error` (a fixed answer refused,
or a step failed); the pipeline made forecasts and sent at least one order; and at least one trace
was saved and every saved trace replays and matches. It prints each failed check as a line starting
`PROBLEM:`. It replaces its run directory, so it refuses, with exit status 1, to write into one
that holds anything other than a run answered by supplied models (such as an earlier rehearsal);
it never replaces a run made with the live gateway or with no models. It does not reach the model
side: the fixed rules stand in for the gateway, so the structured-output schemas, the response
cache, cassette recording, the role runners and the dollar caps are never reached (the per-episode
call cap still applies), and because its critic always scores, critic rejections and evidence
follow-ups never run. Its manifest records `models_source` as `supplied` and starts its notes with
one that begins `REHEARSAL:`, and its report says the models were supplied by the caller and its
numbers are a test of the harness.

```bash
uv run python scripts/rehearse_backtest.py
```

On the 2026-11-25 data it passed: 105 scoring forecasts (21 points for each of 5 systems), 21
pipeline episodes in the scoring pass (executed 2, halted 7, `no_edge` 12) and 55 in the trading
pass (executed 3, halted 10, `no_edge` 27, `no_match` 15), 3 trading orders (none filled), and six
saved traces that all replay and match. The Critic was given calibration examples in 18 of the 21
scoring episodes. The canary checks covered all 103 retrievals and the 76 finished episodes and
found nothing, and no trading episode started late. Both passes halted themselves on the calibration
stop ("cpi error above 0.1 for 2 weeks"): the scoring pass on 2026-07-28, after which 7 of 16
scoring episodes ended halted, and the trading pass on 2026-07-29, after which 10 of 44 did. This
shows that the pipeline around the models runs end to end on the real data and that a stop trips and
is reported. It shows nothing about forecasting: its answers are fixed rules, so its scores, trades
and halt say nothing about how a model would do. `pmfa report --publish` refuses a run whose models
were supplied by the caller, such as a rehearsal: it prints `not published: ...`, exits 1 and copies
nothing to `evaluation/runs/` (the report is still built in the run directory).

#### The Claude API key

```bash
export ANTHROPIC_API_KEY=...
```

Create the key in the [Claude Console](https://platform.claude.com/settings/keys) and select a
workspace for it there. A key that is not scoped to one workspace is refused unless each request
names its workspace; for such a key, also set `ANTHROPIC_WORKSPACE_ID`. In a Claude Code cloud
session a variable named `ANTHROPIC_API_KEY` is not passed to commands: save the key there under
another name, for example `PMFA_ANTHROPIC_API_KEY`, and name it in `models.api_key_env`.

#### The runs, in order

The headline run was made in the steps below, with `ANTHROPIC_API_KEY` set and the data built; the
commands are the ones it used. The earlier runs went through the same steps under their own run
names (`scoring`, `full`, `final`, `final-rerun`); the first pilot ran the default four systems with
`--no-trade`. `pmfa backtest` writes `runs/<date>-<run name>`, the date being the day the run
started, and prints the directory when it finishes.

**1. Dry run.** It calls no model.

```bash
uv run pmfa backtest --dry-run --systems market,prompt_only,single_pass,single_pass_similarity,pipeline
```

On the 2026-11-25 data, without a key, it printed the run directory it wrote the plan to, then:

```text
Window: 2026-07-01 to 2026-11-25T20:10:48.937084+00:00; 21 scoring point(s), 55 trading trigger(s)
Models: none

system                   status                 forecasts   calls (min-max)       USD (min-max)
market                   would run                     21       0-0             0.00-0.00
prompt_only              not run: no API key           21      21-21            2.65-2.65
                          one baseline call per scoring point; a repair retry would add one
single_pass              not run: no API key           21      21-21            2.90-2.90
                          one baseline call per scoring point; a repair retry would add one
single_pass_similarity   not run: no API key           21      21-21            2.90-2.90
                          one baseline call per scoring point; a repair retry would add one
pipeline                 not run: no API key           76      76-1683          0.04-81.66
                          scheduled episodes by tree depth: depth 1: 18, depth 2: 3
                          55 news-triggered episode(s), each bounded with a full depth-3 tree after one Monitor call
                          the maximum assumes no repair retries: an unusable answer gets one retry, which could add up to as many calls again within each episode's call cap; the run's dollar cap ($100) is the ceiling on what the meter charges
                          the floor assumes every episode stops after its first call (no candidate event, or no evidence)

Estimated total: $8.49 to $90.10 (run cap $100)
Assumptions:
  - Prices are the catalog's dollars per million tokens (config.models.catalog).
  - baseline on claude-opus-5-5: assumed 1500 input and 6000 output tokens, $0.1260 per call
  - baseline_with_passages on claude-opus-5-5: assumed 4500 input and 6000 output tokens, $0.1380 per call
  - generate on claude-sonnet-5-5: assumed 5000 input and 2500 output tokens, $0.0350 per call
  - match on claude-haiku-5-5: assumed 3000 input and 600 output tokens, $0.0006 per call
  - plan_queries on claude-haiku-5-5: assumed 1500 input and 800 output tokens, $0.0006 per call
  - score on claude-opus-5-5: assumed 6000 input and 6000 output tokens, $0.1440 per call
  - score on claude-sonnet-5-5: assumed 6000 input and 6000 output tokens, $0.0720 per call
  - select_passages on claude-haiku-5-5: assumed 4500 input and 1200 output tokens, $0.0010 per call
  - Answers already in the response cache cost nothing on a rerun; the estimate does not subtract them.
```

With the default systems (without `single_pass_similarity`) the total is $5.59 to $87.20. The
rebuild of 2026-11-27 that the paid runs read has 56 trading triggers, one more. The headline run
cost $13.5998, inside the estimate and near its floor. Once the cache holds recorded costs, a fresh
dry run prices calls from them instead of from the assumed token counts.

**2. A small pilot.** One scoring point and one trigger, under a small cap. The headline run's pilot
cost $0.1021: three new answers (the three baselines on Opus 5.5) and five from the cache. Both of
its pipeline episodes ended `no_evidence`.

```bash
uv run pmfa backtest --systems market,prompt_only,single_pass,single_pass_similarity,pipeline --limit 1 --cap 3 --run-name opus-pilot
```

**3. The full run**, under a cap chosen from the pilot and a fresh dry run. The headline run's cap
was $30, and it spent $13.5998 in 58 minutes. Answers already in the cache cost nothing: since every
index search became exact ([decision 0045](decisions/0045-exact-repeatable-search.md)), a run asks
the same questions as an earlier run on the same data. Before that change the second pilot paid
again, about $4.55, for answers the first had bought. Both published runs kept the default stops,
and both halted themselves on calibration (see "Fill assumptions and their limits").

```bash
uv run pmfa backtest --systems market,prompt_only,single_pass,single_pass_similarity,pipeline --cap 30 --run-name opus
```

```bash
uv run pmfa report runs/2026-11-28-opus
```

**4. The free rerun.** The same command under a cap too small for real work. Every answer comes from
the cache, so it costs nothing, and its scores must equal the first run's. Compare its
`metrics.json`, `trades.csv` and `forecasts.csv` with the first run's. For the headline run it cost
$0.0000 and matched (see [the headline run](#the-headline-run-current-model-assignments-2026-11-28-opus)).

```bash
uv run pmfa backtest --systems market,prompt_only,single_pass,single_pass_similarity,pipeline --cap 2 --run-name opus-rerun
```

**5. Publish as scores only.** The earlier-assignments run was published the same way, from
`runs/2026-11-28-final` under the name `2026-11-28-earlier-models`; both with the code at commit
c83cc5b.

```bash
uv run pmfa report runs/2026-11-28-opus --publish 2026-11-28-opus --scores-only
```

Publishing without `--scores-only` copies the manifest, the per-forecast table, the metrics, the
report and figures, and the saved traces to `evaluation/runs/NAME/`, to be committed. With
`--scores-only`, which the owner chose for every run with model forecasts, it leaves out the
per-forecast table, the traces and the price-revealing parts of the metrics. The notebook
[notebooks/evaluation.ipynb](../notebooks/evaluation.ipynb) reads the newest published run: it
recomputes the scores when the per-forecast table is there, and reads them from `metrics.json` when
the run was published as scores only.

## Limitations

- **The agent did not beat the market, on a small sample.** In both published paid runs every
  system's Brier score was worse than the market's, and the pipeline's skill interval lies below
  zero ([Results](#results)).
- **The sample is small.** The window from 2026-07-01 holds 7 settled events in the two followed
  series. No result on it can separate skill from luck; the harness is the deliverable and its numbers
  are a pilot.
- **Many backtest prices are old trades**: 226 of the 312 scored prices used the last trade
  ([The market baseline](#the-market-baseline-2026-11-26)).
- **Backtest fills are simulated from candles**, with no order-book depth
  ([Fill assumptions and their limits](#fill-assumptions-and-their-limits)).
- **The trading simulation halted itself early** in both published runs, on the calibration stop
  for Fed decisions in early October, after 7 and 9 orders: too few for its result to say anything
  about edge ([Fill assumptions and their limits](#fill-assumptions-and-their-limits)).
- **The pipeline never forecast the window's first event**, the June CPI release, where the market
  was most wrong: the corpus starts at the window's start and held almost no evidence for it.
- **16 of the trading pass's 56 news triggers had no open event**: they came after the last stored
  event had closed, and the snapshot holds settled events only.
- **Sample episodes are hand-made.** Their model records are fixed text written in advance, with an
  AI coding assistant and with the outcomes known. They are not the output of the pipeline's roles.
- **Exchange-side protections are documented, not verified.** The subaccount restriction, the
  funds-transfer block and the order-group breaker have not been exercised against a live demo
  account.
- **An injected passage can still distort a probability**, within the caps; roles cannot act on it.
- **Evidence is official sources only**: Federal Reserve and BLS. No news wires or web search. A
  generic RSS or Atom feed source exists for the live modes, off by default and secondary only.
- **Stage demotion runs only in the live modes.** Each pass of the shadow or demo loop drops the
  stage one step after daily loss stops on two days of the last seven; backtests and the episode
  pipeline itself do not apply the rule.

## Sources and credits

Evidence text comes from the Board of Governors of the Federal Reserve System
([federalreserve.gov](https://www.federalreserve.gov/disclaimer.htm)) and the U.S. Bureau of Labor
Statistics ([bls.gov](https://www.bls.gov/bls/linksite.htm)). Both agencies place their text in the
public domain and ask to be credited as the source; this project credits them here and in the
README, and each example's README names its sources and URLs. Market data comes from Kalshi's
public API. The exchange data committed here is: the examples' `world.json` files (one event and a
handful of markets per example, one book level per side, no candle series), some of whose prices the
`expected/` outputs repeat; the test fixtures under
[tests/world/kalshi/fixtures/](../tests/world/kalshi/fixtures/) whose `_source` says they were
recorded, API responses cut down to a few items each (the four candle files hold two to seven
candles each), and the events under [tests/forecast/fixtures/](../tests/forecast/fixtures/), cut
down to a few markets each; and the market baseline's `forecasts.csv` (312 rows: the market price of
104 markets in 7 events at three horizons, each with its outcome), `manifest.json`, which names the
12 events the snapshot builder did not store, with their close times, and `metrics.json`,
`report.md` and `figures/`, which summarize those rows (scores by horizon, sample sizes by event and
market, reliability, where the error comes from) and draw them as Brier scores by horizon, a
reliability diagram and an equity curve, which is empty because the run did not trade. The fixtures
whose `_source` says CONSTRUCTED were built by hand from Kalshi's API documentation and hold no
recorded exchange data. The snapshot with its candle series and the corpus are not committed: they
are rebuilt locally and ignored by git. The one synthetic story in `single-origin-syndicated` uses
made-up outlets on reserved `.example` domains.

When they are added under `evaluation/runs/`, the folders of the two paid runs published as scores
only (`2026-11-28-earlier-models` and `2026-11-28-opus`) will hold aggregates only: each run's
manifest, its metrics, its report and three figures drawn from those metrics. They hold scores,
counts, calibration errors and model-call costs, and no per-forecast table, no traces and no trades.
Their metrics leave out what [What a run writes and what is committed](#what-a-run-writes-and-what-is-committed)
lists: every dollar result of the trading simulation, the equity curve, P&L by market and by event,
each system's event and markets with the largest share of the error, the market's small reliability
bins, and the reliability tables with abstentions scored as the market. Of the trading result they
say only the number of fills (3 and 5) and that it was a loss.

**The exchange data here is not cleared for reuse.** Kalshi's API documentation says that using the
API binds the user to its [Developer Agreement](https://kalshi.com/developer-agreement). The copy
read for this project on 2026-11-27 (v1.1, from Kalshi's public documents; the linked page refused
an automated request, so check it for a newer version) limits use of the API to "facilitating a
members own trading on the Exchange". It prohibits "collecting, caching, aggregating, or storing
data or content accessed via the API except for purposes of facilitating your own trading on
Kalshi", and says "You may not share such data or content with third parties in any manner without
prior written authorization from Kalshi." No authorization has been asked for or given for this
project. Whether the committed exchange data and the local snapshot may be kept is therefore an
open question that only Kalshi can settle; until it is settled, do not reuse that data.
