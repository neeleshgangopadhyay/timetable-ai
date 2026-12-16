# timetable-ai

A timetabling engine for educational institutions, benchmarked on the **ITC-2007 Track 3**
competition instances, with an LLM layer that explains *why* an impossible timetable is
impossible — and never gets to decide whether it is.

Timetabling is NP-hard constraint satisfaction: place every lecture so that no teacher,
student group or room is double-booked, while minimising soft violations like scattered
curricula and undersized rooms. The hard part in practice is not solving it. The hard part
is what to tell an administrator when the requests they have collected **cannot all be
honoured at once.**

---

## Results

Measured on the 21 official ITC-2007 Track 3 instances. Aggregates are over the
**reported 19** — `comp11` is excluded as trivial (optimum 0) and `comp15` is excluded as
byte-identical to `comp03` apart from its header, a documented property of the dataset
that this project's own benchmark output surfaced before the literature confirmed it.

| | Greedy colouring | + backtracking search | + simulated annealing |
|---|---|---|---|
| **Complete timetables** (of 19) | 8 | **18** | 18 |
| **Hard violations** (all 21) | 0 | 0 | 0 |
| **Mean soft-cost reduction** | — | — | **85.4%** |

Three independently measured claims, not one headline:

- **8 → 18 complete timetables** once backtracking with MRV and forward checking replaced
  greedy colouring.
- **9 → 18 under an identical 100,000-node budget** with forward checking as the only
  variable — so the gain is attributable to propagation, not to extra time.
- **85.4% mean soft-cost reduction** from annealing, across 19 instances, with **zero
  regressions** against the search output it starts from.

### Per-instance soft cost after the full pipeline

Best-known values are *current* bests after fifteen years of research — **not** the 2007
competition winner's scores, which are much weaker (the winner took 51 on `comp02`, where
the best known is now 24). Comparing against current bests is the harsher choice.
Unverified rows are left blank rather than guessed.

| Instance | Ours | Best known | Instance | Ours | Best known |
|---|---|---|---|---|---|
| comp01 | **9** | 5 *(proven optimal)* | comp12 | 511 | |
| comp02 | 173 | 24 | comp13 | 123 | |
| comp03 | 122 | 64 | comp14 | 107 | |
| comp04 | 77 | 35 *(proven optimal)* | comp15 | 122 | *(≡ comp03)* |
| comp05 | 357 *(partial)* | | comp16 | 107 | |
| comp06 | 139 | | comp17 | 137 | |
| comp07 | 95 | | comp18 | 115 | |
| comp08 | 91 | | comp19 | 116 | |
| comp09 | 157 | | comp20 | 172 | |
| comp10 | 125 | | comp21 | 183 | |
| comp11 | **0** | 0 *(proven optimal)* | | | |

**`comp11` reached its proven optimum of 0** — from 1508 — in 11 seconds of a 30-second
budget, stopping early because zero cannot be improved. That result is load-bearing for
everything else in the table: it proves the move set can reach a *global* optimum rather
than merely descend toward one. Had `comp11` stalled at 40, no other row would have been
trustworthy.

**`comp05`'s 357 must not be compared to its best known.** That timetable is still
incomplete — 143 of 152 lectures placed — and an incomplete timetable scores *lower*
precisely because its missing lectures go unpenalised. It is marked `(partial)` in the
harness for that reason. `comp05` is the hardest instance in the set: a published
constructive heuristic that succeeded on 1,000 of 1,000 runs on `comp01` managed
**0 of 1,000** on it.

**The honest claim** is *"mean 85% soft-cost reduction across 19 competition instances,
matching the proven optimum on comp11 and landing within 4 points of it on comp01"* —
not "competitive with the state of the art." See [Limitations](#limitations).

---

## How it works

Four algorithms in one pipeline. **Nothing is superseded** — each stage's output seeds the
next, and every component does more than one job.

| Stage | Algorithm | Also used as |
|---|---|---|
| ① | **DSATUR** graph colouring, lazy-deletion priority queue | value-ordering seed for ② |
| ① | **Kuhn's** augmenting-path bipartite matching, best-fit room order | Hall-type propagator in ② |
| ② | **Backtracking + MRV + forward checking**, trail-based undo, iterative | the feasibility oracle in ④ |
| ③ | **Simulated annealing**, Metropolis acceptance, measured start temperature | — |
| ④ | **QuickXplain** (Junker 2004) + deletion filtering as the baseline | the fix verifier for the LLM layer |

Construction runs first and is fast but often incomplete; its assignment seeds the
backtracking search, which is worth roughly 10× in nodes explored. The search produces
complete timetables, and its output in turn seeds annealing, which cuts soft cost without
ever breaking hard feasibility. The same search doubles as the feasibility oracle behind
conflict extraction, and conflict extraction doubles as the verifier for the LLM layer's
proposed fixes.

The conflict graph is used for **ordering**; a `(resource, atom)` hash map is used for
**legality** — a collision on insert *is* a clash, so clash detection is linear in occupied
resource-atoms rather than O(E²). Rooms are kept out of the graph deliberately: room
contention is a matching problem per timeslot, not a colouring constraint.

---

## The explanation layer, and what it is not allowed to do

When requests collide, **QuickXplain** extracts a *minimal unsatisfiable subset*: a set of
requests that is still impossible, where dropping any single one restores feasibility. Every
element is load-bearing, so an administrator can act on any of them.

Measured against deletion filtering, the baseline:

| Constraint set | Conflict size | Deletion filtering | QuickXplain | Saving |
|---|---|---|---|---|
| 16 | 5 | 18 checks | 13 checks | **1.4×** |
| 117 | 5 | 119 checks | 15 checks | **7.9×** |

Exactly what the theory predicts — divide-and-conquer only pays when there is something to
divide. **Having both data points is worth more than either alone**, because it shows *when*
the algorithm pays rather than asserting that it does. An honest wrinkle: on the 16-constraint
case QuickXplain made fewer checks but took *more* wall-clock time, because the calls are not
equally expensive. Both numbers are reported.

The LLM then turns that set into plain English and ranks the fixes by how hard they are to
ask a real person for — a judgement no cost function encodes. **It is never allowed to decide
feasibility.** Three guards:

1. **Faithfulness** — every constraint the model names must be one it was given. Inventions
   are counted, dropped, and never shown. Not *corrected*: there is no safe way to guess what
   was meant, and naming an uninvolved teacher sends someone into a pointless conversation.
2. **Verification** — every surviving proposal is applied and re-solved against the oracle.
3. **Fallback** — model unreachable, unparseable, or entirely invented → the deterministic
   solver-generated explanation, clearly labelled.

Guard 3 is not hypothetical. It ran in production twice during development: once with no API
key configured, and once during a provider outage. **Delete the LLM and the system still tells
the truth** — just bluntly, in constraint ids instead of English.

### Why verification is not decoration

Dropping a member of a *minimal* conflict restores feasibility **by definition**, so a bare
"drop this one" proposal always verifies — that check is a regression test on the MUS
extractor, not on the model. So proposals may also be **narrowed**: *"you don't need all of
Friday back, only periods 0 and 1."* That claim can be wrong, and only re-solving reveals it.
It is the one place the model can be genuinely mistaken about feasibility, and the only place
verification earns its cost.

### The finding that shaped the design

Two rationales, produced for the identical five-constraint conflict:

| Source | Pick | Reason given |
|---|---|---|
| A scripted stand-in | day **4** | "nearest the end of the week, least disruptive" |
| The real model | day **0** | "start of the week, more open slots, fewer fixed commitments" |

Opposite conclusions, both fluent, **neither grounded in anything in the instance.** Nothing
in `comp01` says Monday has more free slots than Friday.

**Faithfulness checking validates which constraints the model cites, not whether its reasoning
is sound.** A report of "0 hallucinations" means the model named a real member of the conflict;
it says nothing about whether the *because* is true. The proposal was safe only because guard 2
re-solved it. Verification caught what faithfulness checking structurally cannot — which is why
rationale groundedness is tracked as a metric separate from citation faithfulness.

---

## Quick start

```bash
git clone https://github.com/neeleshgangopadhyay/timetable-ai
cd timetable-ai
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate.bat
pip install -r requirements.txt                   # pytest and its dependencies — that's all
python -m pytest -q                               # 136 tests, offline, no key required
ERROR: file or directory not found: #
```

```bash
# Generate synthetic instances and benchmark the pipeline on them
python -m bench.run --generate
```

**The runtime has no third-party dependencies.** Everything in `requirements.txt` is pytest
and its own transitive dependencies; the solver, the LLM client and the harnesses import only
the standard library. That is a deliberate constraint, not an accident — see
[Design decisions](#design-decisions-worth-defending).

### Running against the real competition instances

The ITC-2007 files are research data published by the University of Udine and are **not
committed** to this repository — referenced, not copied. To fetch them:

```bash
git clone https://git.code.sf.net/p/cpsolver/itc2007 cpsolver-itc2007
cp cpsolver-itc2007/data/ctt/*.ctt data/itc2007/
```

```bash
python -m bench.run                      # the table at the top of this README
python -m bench.compare --timeout 10     # greedy vs search, head to head
python -m bench.compare --timeout 60 --ab   # the forward-checking A/B
python -m bench.pipeline                 # all three stages, stage by stage
python -m bench.explain --only comp01 --break-course   # plant a conflict, extract the MUS
```

Note that each `.ctt` file carries its original anonymised Udine name in its `Name:` header
(`comp01.ctt` reads `Fis0506-1`), while published result tables index by competition number —
so the harnesses key on the filename, not the header.

### Running the LLM layer

Any OpenAI-compatible provider works. Defaults point at Groq's free tier, so an API key alone
is enough:

```bash
cp .env.example .env     # then put your key in it; .env is git-ignored
python -m bench.diagnose --only comp01 --break-course
```

```bash
python -m bench.diagnose --only comp01 --break-course --fake   # scripted reply, no provider
python -m bench.diagnose --only comp01 --break-course          # with no key: the fallback path
```

Both of the last two are worth running. The `--fake` flag exercises the full chain with a
clearly-labelled scripted reply; running with no key at all shows what a user sees when the
model is down.

---

## Design decisions worth defending

**Why Kuhn's matching and not Hopcroft–Karp.** Room matchings are per-timeslot and tiny — at
most about 20×20. Hopcroft–Karp's √V advantage only appears in the hundreds of nodes. Choosing
the simpler algorithm *and saying why, from measured sizes*, beats reaching for the
asymptotically better one by reflex.

**Why AC-3 is deliberately absent.** Over not-equal constraints, arc consistency prunes nothing
that forward checking plus unit propagation misses — and unit propagation is free, because MRV
always selects a singleton domain first. Implementing AC-3 would have been code that
measurably does nothing.

**Why greedy colouring was actually failing.** DSATUR orders by *saturation degree*; backtracking
orders by *minimum remaining values*. On this data those diverge, because an unavailability
shrinks a domain without touching saturation. The evidence: 18 of 19 instances solved with
`backtracks == 0` and `nodes == lectures`, meaning the search never retracted a single value.
**Greedy's weakness was its heuristic, not its lack of backtracking** — the backtracking
machinery turned out to be insurance barely drawn on. That is only sayable because the
counters were instrumented from the start.

**Why there is no separate delta function.** The classic bug in incremental local search is
drift: the delta and the apply are written separately, disagree on an edge case, and the search
silently optimises the wrong number. So `SoftState.relocate` applies the move, returns the
change, and **is its own inverse** — evaluating a move means applying it, rejecting one means
applying it back. The undo path cannot disagree with the do path because it *is* the do path.
Costs about 1.5× a hand-written delta; pinned by a test asserting the maintained cost matches a
full recompute **component by component** after every move, since two errors could cancel in a
total.

**Why annealing's starting temperature is measured.** Sample 300 random moves, take the mean
size of the worsening ones, set T = mean / ln 2. A hand-picked temperature is the usual reason
an annealing run either freezes immediately or wanders randomly for its whole budget.

**Why the conflict search has four answers, not two.** `satisfiable`, `conflict`, `structural`
(impossible even with every request dropped — the institution is over-subscribed), and
`undecided` (the oracle ran out of budget). Deciding infeasibility is exponential in the worst
case, so a bounded oracle genuinely sometimes cannot answer. Reporting *"I ran out of time"* as
*"there is no conflict"* would be the worst available failure: a confident wrong diagnosis.
`UNKNOWN` is also treated as not-infeasible inside the search, so an uncertain run yields a
conflict that may be too *large* rather than one that is *wrong* — over-reporting is
recoverable, blaming the wrong teacher is not.

**Why a constraint is modelled per (course, day), not per slot.** The source files store
unavailability per `(day, period)`, and the first implementation followed suit. That was wrong
twice over. For the algorithm: a single forbidden slot barely restricts anything, so a conflict
needs dozens of them, which destroys the conflict-to-constraint ratio QuickXplain depends on.
For people: nobody says *"I can't do Monday period 3,"* they say *"I can't do Fridays."*
Switching granularity took one conflict from **27 constraints to 5** — unreadable to actionable.
**The unit a constraint is modelled in should be the unit a human negotiates in.**

**Why there is no LLM SDK.** One OpenAI-compatible request body plus a configurable base URL
reaches Groq, OpenRouter, Gemini or OpenAI, so switching provider is a config change rather
than a rewrite — which matters because free tiers move. The evaluation harness needs latency,
token and retry instrumentation anyway, and collecting it directly is less code than wrapping
an SDK to expose it. And on a locked-down Windows machine running a very new Python, every
wheel is a risk.

**That decision has a price, and it was paid.** An SDK sets a `User-Agent` for you. `urllib`
sends `Python-urllib/3.x`, which Cloudflare — fronting the provider — rejects with a 403
*before the API ever reads the key*, so a perfectly valid key looks revoked. The fix is one
header; finding it took three rounds, made worse by an error handler that parsed only the JSON
body it expected and discarded the plain-text body naming the cause. Both the header and the
raw-body fallback are now pinned by tests. **The errors worth diagnosing are precisely the ones
that did not come from the service you were aiming at, and those never arrive in its format.**

---

## Limitations

Stated plainly, because a results table without one is marketing.

- **`comp02` (173 vs 24) and `comp12` (511 vs ~333) are far off the best known.** These are the
  dense instances, where published metaheuristics use much richer neighbourhoods than this
  project's three moves. Kempe chains and ejection chains are the known answer and are not
  implemented.
- **`comp05` has never been solved completely** — 143 of 152 lectures, after 1.2 million nodes
  and 773,000 backtracks. Annealing preserves hard feasibility but cannot create it.
- **Only 5 of 19 best-known values are verified.** The rest are deliberately blank. No aggregate
  "within X% of best known" claim is made, because the data to support one isn't in hand.
- **Annealing is deterministic given a seed, but not given a wall-clock budget**, since the
  number of moves depends on machine speed. One instance came out 126 on one run and 123 on
  another at the same seed. A move-count budget is the fix and is not yet implemented.
- **73–92% of generated annealing moves are rejected as infeasible**, rising with instance size.
  Sampling from free slots rather than random slots would multiply effective moves by roughly 8×.
  Left undone deliberately: 85.4% is a real number achieved without it, and tuning from a
  measured baseline beats tuning before measuring.
- **Rationale groundedness is not yet measured.** The model's *citations* are verified and its
  *proposals* are re-solved, but the plausibility of its stated reasoning is currently unchecked.
- - **Institutions can be described, but not in English yet.** The native schema is implemented —
  ragged weeks, breaks, role sets, room kinds, fixed blocks — and a school written as JSON solves
  through the same pipeline as a competition instance. What is missing is the layer above it:
  parsing a teacher's own words into a constraint, and resolving a typed name to a person. Until
  that exists an administrator still hand-writes JSON, so this is an engine with a schema rather
  than a product.
- **Three scheduling preferences are accepted and ignored.** `min_periods_per_day`,
  `max_periods_per_day` and `max_consecutive_free` are parsed and validated but no soft-cost
  component reads them, so a timetable can satisfy the schema while violating all three. They
  need two new incremental terms in the cost function. Parsing a preference is not honouring it.
- **The benchmark harnesses have no unit tests of their own**, and the HTTP client is tested
  against a stubbed transport rather than a live provider — a deliberate trade so that the whole
  suite runs offline in CI with no secrets.

---

## Project layout

```
core/      model, validator, two input adapters (ITC-2007 and the native
           institution schema), official soft costs, relaxable constraints
solver/    conflict graph, matching, DSATUR, propagation, backtracking, annealing, MUS
llm/       provider-agnostic chat client, prompt construction, parsing, fix verification
bench/     instance generator and the comparison harnesses
tests/     136 tests, all offline
```

| Package | Lines | Files |
|---|---|---|
| `core` | 1,650 | 7 |
| `solver` | 2,079 | 9 |
| `llm` | 734 | 3 |
| `bench` | 1,241 | 8 |
| `tests` | 2,326 | 9 |

Every test runs with no API key, no network access, and none of the ITC-2007 data files — which
is why CI needs no secrets and no fetch step.

---

## Data and attribution

ITC-2007 Track 3 (Curriculum-Based Course Timetabling) instances are research data from the
Second International Timetabling Competition, published by the University of Udine. They are
referenced by fetch instructions rather than redistributed here. See
[`data/itc2007/README.md`](data/itc2007/README.md) for provenance.

Best-known values are taken from the CB-CTT survey (arXiv:2201.07525, Table 13) and the
ITC-2007 lower-bounds literature. QuickXplain is due to Ulrich Junker (2004).