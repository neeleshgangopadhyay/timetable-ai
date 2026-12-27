# timetable-ai

Timetabling for schools, colleges and kindergartens. An administrator describes
their institution, staff say when they cannot teach, and a timetable is built —
or, when no timetable can exist, the specific requests that collide are named.

The hard part is not the timetable. It is the answer when there isn't one.

**[Try it → timetable-ai-hk2l.onrender.com](https://timetable-ai-hk2l.onrender.com/)**

The instance is on a free tier and sleeps after fifteen idle minutes, so the
first load can take **up to a minute** while it wakes. Register an institution
of your own from the front page — the six-step form takes about a minute and
needs no API key. There are no standing demo credentials to publish: accounts
live in memory and a redeploy clears them, so any password printed here would be
wrong by the time you read it.

The page alone, which never sleeps, is at
**[neeleshgangopadhyay.github.io/timetable-ai](https://neeleshgangopadhyay.github.io/timetable-ai/)**;
it calls the same API, so the wake-up wait still applies to the first request.

**562 tests**, CI green on three Python versions. Every role has been walked end
to end on the live site — administrator, two teachers, two students.

**[WALKTHROUGH.md](WALKTHROUGH.md)** is a ten-minute click-by-click run through
all five accounts, with the exact values to type.

---

## What it does

**Administrators** — principal, dean, student welfare or registrar — set the
institution up, collect availability, and generate. **Teachers** say when they
cannot teach, in their own words. **Students** see their own week and nothing
else. The difference is enforced by the server, not by hiding buttons: a
student's token cannot reach an administrator's route, and a timetable is
filtered by the caller's own `sub` claim because there is no person parameter to
pass.

Registration creates an institution and returns a join code. Staff and students
join with it. One server holds many institutions, and the code travels as a
**signed claim in the token** rather than a request field, so a teacher at one
school cannot name another.

---

## Where the AI is, and what it is not allowed to decide

A language model appears in three places. In none of them does it decide
anything. The pattern is **LLM-Modulo**: the model proposes, a deterministic
solver verifies, and nothing it says is trusted without a check that can fail it.

### 1. A teacher writes a sentence

> *"I can't teach Friday afternoons."*

The model turns that into a structured request. Five checks then decide whether
it is real:

1. **The name must appear verbatim in the teacher's own message.** A model that
   silently corrects `Shrama` to `Rajesh Sharma` is choosing which human a
   constraint is about, and that is not its decision. The draft is rejected
   rather than accepted with a tidied-up name.
2. **It must resolve to exactly one person.** `Sharma` in a school with two is
   returned as a question, never a guess.
3. **The times must exist** on that institution's grid. Period 9 on a six-period
   day is refused with the day's actual length.
4. **The hard-block cap must hold** — two per person, so availability stays a
   request rather than a veto.
5. **The week must still be solvable.** Checked by the feasibility oracle
   *before* the request is stored, so a teacher learns immediately that their
   request cannot be granted alongside the ones already on file, and is told
   which ones.

### 2. Explaining an impossible week

QuickXplain runs **first and alone**, and what it returns is ground truth: a
minimal set of requests such that dropping any single one makes the week
solvable. Only then is a model asked to put that into prose, and its reply is
checked against the core it was given. Anything it invented is discarded **and
reported** — a principal shown a request a colleague never made would go and
renegotiate a fiction. With no model configured, or an unparseable reply, the
deterministic explanation is returned and the reason is stated.

### 3. Drafting an institution from a paragraph

An administrator describes their school in prose and gets a **reviewable draft**.
It creates nothing. Three things are checked before it is ever shown: it must
parse through the same function registration uses; everything the description
did not state is listed as an assumption, with invented names flagged first; and
capacity is checked for **every resource** — per class, per room kind, per room
and per teacher — because a class, a laboratory or a person needing more
teaching time than the week holds is arithmetic rather than opinion.

That last check was widened after a real kindergarten slipped through: 24
sessions all needing a room, one room, a 20-period week. Only the class was
being checked, so the draft came back usable with four sessions that could never
be placed.

The model may not invent real people. Asked for "six teachers" with no names, it
emits placeholders and says so — a draft of six plausible invented names reads
exactly like a draft of six real ones.

### And none of it is required

**A deployment with no `LLM_API_KEY` is fully usable.** The three features above
refuse with a clear message; everything else — registration, sign-in, setting the
institution up, collecting availability, solving, the timetable — works exactly
as it does with a key, because an administrator can fill in a **six-step form**
instead of writing a paragraph. It reaches the same schema, runs the same
capacity arithmetic in the browser so the warning arrives while the figure that
caused it is still on screen, and its payload is tested against the real API
rather than against its own shape.

That matters more than it sounds: a deployment that could only be set up by a
language model would be a demo of a language model, not a timetabler.

---

## Where the data structures and algorithms are

| Stage | Algorithm | Why this one |
|---|---|---|
| Construction | **DSATUR** graph colouring, lazy-deletion priority queue | Saturation-first ordering handles the densely-conflicted events before the easy ones |
| Rooms | **Kuhn's augmenting-path** bipartite matching | Chosen over Hopcroft–Karp *after measuring* the real instance sizes — around 20×20, where the asymptotic advantage does not pay for the complexity |
| Pinned events | **Unit propagation** | DSATUR's `(-saturation, -degree)` key sorts a single-domain event *last*, so a pinned assembly was never placed at all. Propagation seats it first |
| Repair | **Backtracking with MRV and forward checking**, trail-based undo, iterative | Took completion from 8 to 18 of 19; with forward checking off, 9 |
| Optimisation | **Simulated annealing**, Metropolis acceptance, incremental delta evaluation | Measured starting temperature, self-inverse `relocate`, and a counter enforcing that the search never returns worse than its seed |
| Explanation | **QuickXplain** (Junker 2004) + deletion filtering | Finds a *minimal* conflict in a logarithmic number of feasibility checks rather than a linear scan |
| Names | **Optimal string alignment** edit distance, two rows, early cutoff | Suggesting a person the writer may have meant, without a dictionary |

Two modelling decisions do more work than any of the above:

**Atoms, not periods.** Time is quantised to `gcd(period_minutes, every break)`
and indexed flat across the week, so a 40-minute period and a 20-minute break
coexist without special cases. A double practical is two periods but four atoms
— and a cost component that tested adjacency as `atom ± 1` was silently
measuring a position no lesson can start at.

**People and rooms are both resources.** One rule — no resource in two events at
once — covers a teacher double-booked, a room double-booked, and a student lab
assistant whose duty must not clash with their own lessons. Roles are a **set**,
never a single value: a dean who teaches is one person with two roles, and
splitting them into two accounts would let her be booked into a lecture and a
meeting simultaneously.

---

## Benchmarks

Against **ITC-2007 Track 3** (Curriculum-Based Course Timetabling), 19 of the 21
published instances. The dataset is not vendored; `bench/` documents where to
fetch it.

```
python -m bench.compare --timeout 10
```

| | Greedy construction | With search |
|---|---|---|
| Complete timetables | 8 / 19 | **18 / 19** |
| Newly closed | — | 10 instances |
| Regressions | — | **0** (enforced, not observed) |

The ten newly closed are comp02, comp03, comp04, comp12, comp13, comp14, comp16,
comp17, comp19 and comp21. Eighteen solved at `nodes == lectures` with zero
backtracks — the search is finding them without exploring. Total search time
11.1s across all nineteen, 133,438 nodes expanded.

Annealing cuts soft cost by a **mean of 85.4%** with zero regressions across
80.9 million moves. On comp11 it reaches **0, the proven optimum**.

Honest comparison against published best-known values ([CB-CTT survey,
arXiv:2201.07525](https://arxiv.org/abs/2201.07525), Table 13):

| Instance | Best known | Here |
|---|---|---|
| comp01 | 5 (optimal) | 9 |
| comp02 | 24 | 173 |
| comp03 | 64 | 122 |
| comp04 | 35 (optimal) | 77 |
| comp11 | 0 (optimal) | **0** |

This is not competitive with the state of the art, and is not trying to be.
Those results come from solvers with years of instance-specific tuning. What is
being shown here is that the pipeline is correct, measured against a published
benchmark rather than against itself.

---

## Architecture

```
core/     the model: time grid, resources, schema, validator, ITC adapter    2,708 lines
solver/   conflict graph, matching, DSATUR, propagation, backtracking,
          annealing, QuickXplain                                            2,176 lines
llm/      the chat client, English-to-constraint parsing, conflict
          explanation, institution drafting                                 1,659 lines
api/      JWT auth, institutions, background jobs, HTTP routes              2,220 lines
web/      the application page, the admin form, the benchmark write-up      2,482 lines
bench/    harnesses over synthetic and ITC instances                        1,275 lines
tests/    518 tests                                                         8,792 lines
```

**The engine imports nothing but the standard library.** `core/`, `solver/`,
`llm/` and `bench/` reach only for `dataclasses`, `heapq`, `json`, `math`, `re`,
`random`, `csv`, `argparse`, `pathlib` and `urllib`. That is checked rather than
claimed: `tests/test_isolation.py` makes those packages genuinely absent and
asserts all 28 engine modules still import — including one test that the blocker
itself blocks, because two earlier versions of that check passed while testing
nothing. FastAPI, uvicorn and
PyJWT are needed only by `api/`, which is why the requirements are split across
three files.

CI runs the suite on **3.10, 3.12 and 3.14**.

```
requirements.txt       pytest                        the suite
requirements-api.txt   pyjwt                         tokens
requirements-web.txt   fastapi, uvicorn, httpx       the HTTP layer
```

Passwords are `hashlib.pbkdf2_hmac` at the OWASP iteration count — stdlib,
because `bcrypt` is a C extension and `passlib` imports `crypt`, removed in 3.13.

---

---

## Using it

Four steps, three kinds of account. Nothing below needs an API key except the
plain-English box in step 2, which has a form beside it that does the same job.

### 1. An administrator sets the institution up

Open the site and choose **Administrator**. The form asks, in six steps:

| Step | What it wants |
|---|---|
| **The week** | which days run, how many periods, when the day starts, how long a period is |
| **Breaks** | after which period, and for how many minutes |
| **Rooms** | name, kind (classroom, lab, hall), and how many each seats |
| **Classes** | name and size — Class 6, Year 9, Nursery A |
| **Teachers** | name and the subjects each one teaches |
| **Lessons** | subject, class, teacher, how many periods a week, single or double |

As you fill it in, a running total compares **periods of teaching to place**
against **room-periods available**, and warns at 90% — a week that fits exactly
is the most fragile one a school can have, so it says so before you find out the
hard way.

Everything you type is kept in the browser as you go, so a reload or a sleeping
server does not cost you the form. **The password is never stored.**

Submitting creates the institution and returns a **join code**. Staff and
students need it to create their own accounts.

### 2. Teachers say when they cannot teach

A teacher signs up with the join code, then writes a sentence in their own
words:

```
I cannot teach on Wednesday afternoons
I would prefer not to teach Monday mornings
I am not available Tuesday period 1
```

A language model turns the sentence into a proposed constraint; **five
deterministic checks then decide whether it can be granted**, and the model
decides none of them. One of the five refuses any name the sender did not type,
which is why an instruction embedded in the message is refused rather than
obeyed.

The reply says exactly what was recorded, including whether it was read as a
**refusal** or a **preference** — those are different, and the difference is
kept all the way to the solver.

If a request would make the week impossible, it is refused with **the specific
set of requests that collide**, not a generic failure.

### 3. The administrator closes the window and generates

The admin page shows how many teachers have answered. Closing the window stops
further submissions; generating without closing it warns first, because a
timetable built mid-collection will not reflect the requests still coming in.

Generating runs as a background job and reports **lessons placed, hard
violations, unplaced lessons and the time taken**.

### 4. Everyone reads their own week

- **The administrator** sees the whole school: every lesson, with its class,
  room and teacher. Two classes running in the same period appear stacked in one
  cell, so a clash cannot hide behind a tidy-looking grid.
- **A teacher** sees only their own lessons.
- **A student** sees only their own class's week, with no controls at all.

The filtering is enforced by the server, not by hiding buttons: a timetable is
filtered by the caller's own claim in the signed token, and **the route takes no
person parameter**, so there is nothing to edit in a URL to reach somebody
else's week.

---

## Running it

```
git clone https://github.com/neeleshgangopadhyay/timetable-ai
cd timetable-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt -r requirements-api.txt -r requirements-web.txt
```

Run the suite:

```
python -m pytest -q
```

Build the page and serve both it and the API on one port:

```
python -m web.build
python -m uvicorn api.server:app --reload --port 8000
```

Then open <http://127.0.0.1:8000/>. The interactive docs are at `/docs`.

Register a demo institution in one command, which saves re-typing it every time
the server restarts — a free instance keeps everything in memory, so each
redeploy starts empty:

```
python -m api.seed
```

`examples/greenfield-school.json` is the school used for the walkthrough: three
days, four periods, two teachers, two rooms, two classes, twelve lessons. It
seeds a running instance and prints the join code and every sign-in id:

```
python -m api.seed --url https://timetable-ai-hk2l.onrender.com --file examples/greenfield-school.json --password <choose-one>
```

Plain-English input needs an OpenAI-compatible provider. Put the key in a
git-ignored `.env`; everything else works without one, and the routes that need
it say so rather than failing quietly.

```
LLM_API_KEY=...
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
```

`LLM_BASE_URL` is the API root, without
`/chat/completions` — the client appends that itself, and including it gives a
404 from a doubled path.

Set `JWT_SECRET` to at least 32 bytes in any real deployment. Without it a
random key is generated per process, so tokens stop working on restart — which
is annoying in exactly the way that prompts someone to set it, and far safer
than shipping a default.

---

## What is deliberately not here

**No database.** Accounts and institutions live in memory and are lost on
restart. The deployment target is Render's free web service, which has an
ephemeral filesystem and spins down after fifteen idle minutes, so persistence
there would need an external store. The interfaces are narrow enough that
swapping them touches `api/tenants.py` and `UserStore` and nothing else.

**No password reset or refresh-token rotation.** A demo needs neither, and
pretending otherwise would be security theatre.

**No approval queue.** An administrator currently sees which requests collide but
cannot accept or reject them one by one. That is real work, not a stub, and it
belongs in its own phase.

**Four schema fields are parsed and ignored** — `min_periods_per_day`,
`max_periods_per_day`, `max_consecutive_free` and `free_first_period`. They are
accepted so institutions can express them, and they currently affect nothing.

**Soft preferences are recorded, not weighted.** A teacher's "I would rather
not" is stored and shown; no cost component reads it yet.

**`bench/run.py` has no 19-instance filter.** `compare` and `pipeline` hold
comp11 and comp15 back from their summary lines, as every published CB-CTT table
does; `run` reports all 21 together. The figures above come from `compare` and
`pipeline`, so they are unaffected — but the two tools disagree, and that is a
trap for anyone reading `run`'s output as if it were the headline.

**The admin form has never been used by a human.** It is exercised by node and
end-to-end against the real API, which is not the same as somebody typing into
it on a phone.

---

## The expensive lesson

Seven times in this project a second adapter arrived — ITC instances, then
native institutions — and a subsystem built against the first silently returned
a *plausible wrong answer* against the second rather than crashing. Compactness
cost was measured against an adjacency test that, in a school where a period
spans two atoms, pointed at a position no lesson can start at: 291,000 annealing
moves with the component pinned at exactly 28, and 28 points of phantom
isolation inflating every baseline.

Five of those seven returned a wrong answer rather than an error. The standing
rule that came out of it: **when a second adapter arrives, run every existing
subsystem against it before building anything on top, and re-establish every
property that was only ever verified on the first.**

The related one, from an end-to-end walkthrough with 24 tests already green: the
API accepted a constraint and then scheduled straight over it. No test caught it
because every test asserted the request was *accepted* — and acceptance was the
part that worked.