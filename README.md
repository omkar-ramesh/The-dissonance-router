# The Dissonance Router

**An AI agent that notices when what you say you want doesn't match what you do, and spends more model power only when that happens. Every routing decision is logged with its reason.**

Built for the Nebius x NVIDIA Global AI Hackathon (track: Best Apps and Agents). Runs on NVIDIA Nemotron models served by Nebius Token Factory.

<p>
  <a href="https://github.com/omkar-ramesh/The-dissonance-router/actions/workflows/tests.yml"><img src="https://github.com/omkar-ramesh/The-dissonance-router/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="project%20images/01-chat-empty.png"><img src="project%20images/01-chat-empty.png" alt="The Dissonance Router: the chat on the left, and the mirror on the right showing what you said against what you do" width="900"></a>
</p>

*A Meta version of this project, rebuilt for Meta's Muse models, is at [dissonance-router-meta](https://github.com/omkar-ramesh/dissonance-router-meta).*

---

## Contents

1. [The idea](#the-idea)
2. [How it works, step by step](#how-it-works-step-by-step)
3. [Nemotron and Nebius Token Factory](#nemotron-and-nebius-token-factory)
4. [Quick start](#quick-start)
5. [Using the app](#using-the-app)
6. [Models, offline and online](#models-offline-and-online)
7. [Evaluation and reports](#evaluation-and-reports)
8. [More features](#more-features)
9. [Design guidelines](#design-guidelines)
10. [HTTP API](#http-api)
11. [Project layout](#project-layout)
12. [Known limitations](#known-limitations)
13. [License](#license)

---

## The idea

Most assistants store "I prefer short answers" and treat it as fact. People often do the opposite: they keep asking for more detail, ask for rewrites, or ignore the brief reply. The assistant keeps missing, and nobody tells it.

The Dissonance Router doesn't pick a model by how hard the question is. It picks by **how uncertain the agent is about you**, so the same question can go to different tiers for different people, and the answer always says why.

---

## How it works, step by step

The whole loop, from one message to the next:

```mermaid
flowchart LR
    M[Your message] --> R[Nemotron Nano reads it<br/>and quotes your words]
    R --> O[Observed profile<br/>words and behaviour]
    S[Stated profile<br/>what you said] --> C
    O --> C[Conflict score<br/>0 to 1 per dimension]
    C --> T{Strongest<br/>contradiction}
    T -->|below 0.40| N[Nano]
    T -->|0.40 to 0.70| P[Super]
    T -->|0.70 and above| U[Ultra]
    N --> A[Answer<br/>with the reason logged]
    P --> A
    U --> A
    A --> F[Your reaction:<br/>thumbs, Copy, Try again]
    F --> O
```

### Step 1: Say how you like answers

The agent keeps two profiles per user across five dimensions: **tone, length, sourcing, structure** and **revision**. The **mirror**, on the right of the screenshot at the top, shows both and names the tier that will answer next.

| Profile | Source |
|---|---|
| **Stated** | What you told it you prefer. Click a word in the mirror to set it |
| **Observed** | What it learned from how you actually ask for things |

When the two disagree, that disagreement is the signal.

### Step 2: Ask normally, and let it learn

- **Words.** **Nemotron Nano reads each message** for style requests, in any language ("I'm still lost", "short version please", "no need for sources"). It must quote your exact words as evidence, or nothing is learned. Words inside quotation marks are someone else's and don't count. It is one short call per message, with thinking off and a cache. If Nano is unavailable, a keyword reader takes over.
- **Behaviour.** What you *do* with an answer: 👍, 👎 with a reason ("too long"), Copy, or Try again.
- **Habits, not remarks.** A value only becomes a habit when it repeats recently. Recent turns weigh more and old habits fade, so one offhand remark changes nothing.

### Step 3: Score the conflict and route to a tier

<p align="center">
  <a href="project%20images/02-chat-mirror.png"><img src="project%20images/02-chat-mirror.png" alt="The user said concise but keeps asking for detailed, so the router escalated to Ultra, shows dissonance 0.95 and offers to update the preference" width="900"></a>
</p>

Here the user said *concise* but kept asking for *detailed*: the dissonance reached 0.95 and the answer went to Ultra. Each dimension gets a score from 0 to 1:

| Situation | Score |
|---|---|
| Stated and observed agree, or nothing observed yet | 0.00 |
| A preference is emerging that was never stated | 0.40, rising to 0.65 |
| Opposite poles (stated *concise*, observed *detailed*) | 0.70, rising to 0.80 / 0.90 / 0.95 as the same contradiction repeats |

The strongest single contradiction decides the tier. The average is not used, because one clear contradiction averages to 0.14 across five dimensions and would never escalate.

| Score | Tier | Why |
|---|---|---|
| 0.70 and above | **Ultra** | The agent is unsure what you want, so the answer matters |
| 0.40 to 0.70 | **Super** | A preference is emerging |
| Below 0.40 | **Nano** | No conflict, so use the cheap fast model |

On an Ultra escalation the model is told about the contradiction and asked to serve both sides: for example a one-line TL;DR for the "concise" you said, then the depth you keep asking for.

### Step 4: Explain every choice, and ask

<p align="center">
  <a href="project%20images/10-settings-notes.png"><img src="project%20images/10-settings-notes.png" alt="The note bot's timeline of what the agent learned and why" width="900"></a>
</p>

Every decision is logged in plain words, for example *"you said 'concise', you behave 'detailed', seen 3x, score 0.90"*, and the agent offers to update your stated preference. Accepting closes the conflict, and it can be undone.

The **note bot** keeps the timeline above: *"You said you prefer short answers"*, *"Learned: you keep wanting detailed answers"*, *"Contradiction on length… answers moved up to Ultra"*. Notes are written from records the agent already keeps, using fixed sentences, so they use **no tokens** and invent nothing. Quotes from a conversation that Memory deletes are erased from the notes too.

### Step 5: Save past conversations, and delete them on time

<p align="center">
  <a href="project%20images/09-settings-memory.png"><img src="project%20images/09-settings-memory.png" alt="Memory: saved conversations, and what each persona taught Hope" width="900"></a>
</p>

**＋ New chat** saves the conversation you're leaving as a compressed file (`data/memory/…/conversation-N.json.gz`) and starts a clean thread. Your profile stays, since a new chat isn't a new person, and the model only sees the current conversation.

- **Retention:** each saved conversation is **deleted after 10 days unless you press Keep**. The file and the message text both go; routing numbers like tier and score stay.
- **Cleanup:** runs at startup, every hour, and when Memory is opened.
- **Reminder:** three days before a deletion the chat reminds you (at most once a day), with no model call and no tokens.
- **Actions:** Keep or Unkeep, Open, Download the `.json.gz`, or Delete now. Retention is set with `MEMORY_RETENTION_DAYS`.

### Step 6: Spend inside a budget

<p align="center">
  <a href="project%20images/07-settings-budget.png"><img src="project%20images/07-settings-budget.png" alt="Budget page: spending limit, live usage, and predicted against measured cost for each answer" width="900"></a>
</p>

Settings → Budget sets a $ limit (a simulated wallet: real token counts × Token Factory list prices, no real money). The router plans every answer within it:

- If the tier it wants would take more than 20% of what's left, it steps down (Ultra → Super → Nano) and says so: *"the router chose Ultra, but ~$0.006 is more than 20% of the $0.0097 left, so Super answered"*.
- Under 25% left, thinking is off and answers are shorter.
- Every answer's length is capped so it can't cost more than what's left. When nothing useful fits, it says the budget is used up (`402`).

Each answer shows the cost **predicted** before the call next to the cost **measured** after. Typical answer lengths are learned from real answers, so predictions improve with use.

### Step 7: Try five personas

<p align="center">
  <a href="project%20images/05-settings-profile.png"><img src="project%20images/05-settings-profile.png" alt="Five scripted demo personas and a clean profile" width="900"></a>
</p>

Five scripted users, each replayable with one click (Proof, or Settings → Profile). The script is fixed; the answers come from the real configured models. Write-ups are in [docs/personas/](docs/personas/).

| Persona | Role in the demo | Expected outcome |
|---|---|---|
| **Hope** | Says short, asks short | Success: every answer stays on Nano |
| **Jordan** | Says short, keeps asking for detail | Success: the contradiction escalates the tier |
| **Casey** | Complains without style words | Known gap: the implicit complaint can be missed |
| **Sam** | Says "don't keep it short" | Known gap: the negation can be read backwards |
| **Kai** | A model invents a source | A planted false link is flagged (the card says it is a stand-in) |

**Hope as reviewer.** When a demo fails, Hope reviews it without calling a model (0 tokens): why it failed (from a fixed playbook keyed by reason code), a proposed fix checked by re-reading the failing message, and an optional **kept rule** (for example "wall of text" means shorter answers) that the signal reader uses from then on. Hope cannot write a better answer for free and does not change the escalation thresholds. Each run is recorded as a lesson (a code and pass/fail per persona, never message text). This shows a rule getting fixed, not a model getting smarter, so fixes should be checked on held-out phrasings.

### Step 8: Check the evidence

<p align="center">
  <a href="project%20images/06-settings-reports.png"><img src="project%20images/06-settings-reports.png" alt="Saved test runs on the real Nemotron models, with outcomes, tokens and cost" width="900"></a>
</p>

Every run is saved as a report: which models, which persona, where it ran, and what it measured. The **Proof** view and Settings → Reports show 548 saved runs, 512 of them on the real Nemotron models through Token Factory. Failures are shown with reason codes, not hidden. See [Evaluation and reports](#evaluation-and-reports).

---

## Nemotron and Nebius Token Factory

<p align="center">
  <a href="project%20images/08-settings-models.png"><img src="project%20images/08-settings-models.png" alt="The Nemotron model behind each tier on Token Factory, and the local stand-ins" width="900"></a>
</p>

The three tiers run NVIDIA Nemotron 3 models served by Nebius Token Factory (an OpenAI-compatible API):

| Tier | Token Factory model | Used when |
|---|---|---|
| Nano | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` | Words and behaviour agree. Also reads every message for style requests |
| Super | `nvidia/nemotron-3-super-120b-a12b` | A preference is emerging |
| Ultra | `nvidia/Nemotron-3-Ultra-550b-a55b` | A clear contradiction (reasoning on) |

**Where Token Factory helped**

- **The 550B model.** Nemotron 3 Ultra cannot run on one local GPU, so local runs use a stand-in (`deepseek-r1:32b`). Token Factory is the only place the real Ultra tier runs.
- **Volume.** I ran 512 reports, one per test, on the real Nemotron models, with several runs in parallel. Each report is saved in `docs/reports/`.
- **One switch.** The same code runs against local Ollama or Token Factory. `models.toml` lists the model ids for each, and the Models page switches between them.
- **Measured cost.** Token counts come from the API's usage field, so the budget limiter and the cost figures use real numbers.

Other Nebius services: Token Factory only. Prices in `models.toml` are planning figures and have not been checked against Nebius billing.

Local development used Ollama models, selected per tier in `models.toml`:

| Tier | Local development |
|---|---|
| Nano | `nemotron-3-nano:4b` |
| Super | `nemotron-3-nano:30b` |
| Ultra | `deepseek-r1:32b` (stand-in) |

---

## Quick start

Requires Python 3.10 or later and [Ollama](https://ollama.com).

```bash
python -m venv venv
venv\Scripts\activate            # Windows (use: source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
copy .env.example .env           # cp on macOS/Linux

ollama pull nemotron-3-nano:4b
ollama pull nemotron-3-nano:30b
ollama pull deepseek-r1:32b
```

Step-by-step instructions for every test run and the report format: [docs/RUNNING.md](docs/RUNNING.md).

**Run the tests** (no models needed)

```bash
python -m pytest
```

**Start the app**

```bash
python -m src.main      # open http://127.0.0.1:8000
```

**Talk to the agent from the terminal**

```bash
python -m src.cli set me stated length concise      # you say you want short answers
python -m src.cli chat me "Explain how attention works, in more detail please"
python -m src.cli chat me "Can you elaborate on the softmax scaling?"   # contradiction: escalates
python -m src.cli profile me
python -m src.cli log me
python -m src.cli accept me length                   # adopt the observed preference
```

---

## Using the app

<p align="center">
  <a href="project%20images/03-chat-and-proof.png"><img src="project%20images/03-chat-and-proof.png" alt="Chat and Proof side by side: the evaluation summary, session usage, why each answer escalated, and the demo personas" width="900"></a>
</p>

One page, three views (left sidebar, or `/?view=chat|both|proof`). **▶ Play the demo** runs the core contradiction in about a minute with real model calls. A short guided tour starts on the first visit.

| View | What it shows |
|---|---|
| **Chat** | Every answer tagged with the model that wrote it. Escalated answers say why in plain words. Under each answer: 👍, 👎 (pick a reason), Copy and ↻ Try again, all of which count as behaviour. The mirror shows each dimension as a spectrum, with the gap glowing as the contradiction grows |
| **Proof** | The evaluation report ([docs/EVAL.md](docs/EVAL.md)): success cases, known failures with reason codes, false-claim checks, and cost against fit for always-Nano, the router and always-Ultra |
| **Chat + Proof** | Both side by side, as above |

The evaluation summary, this session's tokens, speed and estimated cost, and the decision list stay visible. Everything on the page is real data: session numbers come from your own calls, and the Proof view reads the latest `python -m src.eval` report (falling back to the committed snapshot `docs/eval-report.json`). If there is no report it says so.

**Settings:** Overview, Profile, Reports, Budget, Models, Memory, Notes, About, and Accessibility (replay the tutorial, read this README).

---

## Models, offline and online

[`models.toml`](models.toml) lists the model for each tier in two profiles, with prices. Edit it and restart.

| | Offline | Online |
|---|---|---|
| Runs on | Local Ollama | Nebius Token Factory |
| Cost | Simulated wallet only | Spends credits |
| Availability | Always | Locked until the key is set and `confirmed = true`; asks for confirmation; never in the public demo |

- The **Offline / Online** switch is in Settings → Models.
- Values in `.env` still override the file.
- Token counts are measured; prices are list prices until checked against Nebius billing. The Budget page says which numbers are measured and which are estimated.

---

## Evaluation and reports

```bash
python -m src.eval        # 13 scripted conversations; add --live for the real models
```

It shows three outcomes side by side:

- **Success:** 8 scenarios.
- **Failure with a reason code:** 4 known limits, for example `MISSED_SIGNAL`, `FALSE_SIGNAL`, `OVER_ROUTED`.
- **False claims:** every explanation the agent gives is checked against its database and invented links are flagged. 7 of 7 injected false claims are caught.

It also prices always-Nano against always-Ultra and the router. Method and limits: [docs/EVAL.md](docs/EVAL.md).

Every evaluation run is saved as one file in [`docs/reports/`](docs/reports/) and shown as a card on the **Proof** page. Click a card for the full detail: every scenario with its turns, tiers, tokens, cost and reason codes, or for the blind comparison, every answer and the judge's reason.

**Filters**

- **Local:** runs made while building, on local stand-in models or the simulator.
- **Token Factory:** runs on the real Nemotron models.
- **Archived:** older runs, moved to [`docs/reports/archive/`](docs/reports/archive/) and kept as evidence.

Where a run happened is read from the tier providers, not typed in.

**Saving runs**

```bash
python -m src.eval --save              # scenario run
python -m src.eval compare --save      # blind Nano-vs-Ultra comparison
python -m src.eval.demos --save        # one report per persona
```

The local test runs are also published on their own: [the-dissonance-router-local-runs](https://github.com/omkar-ramesh/the-dissonance-router-local-runs). API: `GET /reports`, `GET /reports/{id}`.

---

## More features

- **Efficiency choices.**
  - *Thinking only where it pays.* Nano and Super answer with reasoning off (`reasoning_effort: none` on Ollama); Ultra keeps it. On local Nemotron Nano that cut "hi" from 33 to 13 output tokens.
  - *The cheapest model does the reading.* The signal reader is Nano with thinking off, a 100-token cap and a cache, so re-weighing history costs nothing.
  - *A 2-second bug found by measuring.* On Windows every new connection to `localhost` tried IPv6 first and cost about 2.2 s before falling back; `127.0.0.1` costs 0.16 s. Model calls now use `127.0.0.1` and cache model metadata.
- **Public demo mode.** Set `PUBLIC_DEMO=1` for a hosted link: random private session ids (short, guessable ids are refused), a per-IP rate limit (`RATE_LIMIT_PER_MIN`, default 6), output caps per tier, and a daily spend cut-off (`DAILY_BUDGET_USD`, default $1). Limits are in memory: right for a single-instance demo, not for production.
- **Dev dashboard.** A small local dashboard runs the test suite and live-model scenarios and shows progress in real time: pass/fail, the model chosen and why, tokens, speed, time to first token, and an estimated cost per run compared with sending everything to Ultra. Run it with `python -m src.devdash` (opens http://127.0.0.1:8765); runs are saved to `data/history/`. Its cost figures use Token Factory list prices from third-party listings, so treat them as rough estimates; override prices with `PRICE_*` variables in `.env`.

---

## Design guidelines

Six rules, each enforced in code and checked by its own test ([details](docs/GUIDELINES.md)):

1. **Words are claims, behaviour is evidence.** Neither wins automatically; only you change what you said.
2. **Weak signals teach nothing, and old ones fade.** A habit needs repeats; recent messages weigh more.
3. **This turn's instruction beats the profile, for this turn.** "Keep it short" is obeyed now, learned only if repeated.
4. **Spend power where it matters.** Greetings, thanks and quick lookups stay on Nano whatever the profile says.
5. **Explain every choice, never change a preference silently.** Every answer says why; adopting a habit needs your yes and can be undone.
6. **Be honest and keep it private.** Say when something failed or isn't known; never invent sources.

---

## HTTP API

Served by the same app (interactive docs at `/docs`).

| Method | Path | What it does |
|---|---|---|
| `POST` | `/chat` | `{user_id, message}` → answer, tier chosen, reason, conflict scores, stats, and the "update your preference?" suggestion when there is one |
| `GET` | `/profiles/{user_id}` | Stated vs observed profiles, live conflict scores, and the tier the next request would get. Read-only |
| `GET` | `/decision-log/{user_id}?limit=10` | Recent routing decisions, newest first (timestamps in UTC) |
| `POST` | `/update-style` | `{user_id, dimension, value}` sets a stated preference |
| `POST` | `/accept` | `{user_id, dimension}` adopts the observed value as the stated one and closes the conflict |
| `POST` | `/feedback` | `{user_id, interaction_id, kind: up\|down\|copy, reason?}`: behaviour on an answer; returns the updated profiles |
| `POST` | `/regenerate` | `{user_id}`: another answer to the last message (counts as a rejected draft) |
| `POST` | `/conversations/new` | Save the current chat and start a new one |
| `GET` | `/memory/{user_id}` · `/memory/{user_id}/{id}` | Saved conversations, or one transcript (`/download` for the file) |
| `POST` · `DELETE` | `/memory/keep` · `/memory/{user_id}/{id}` | Keep or delete a saved conversation |
| `GET` · `POST` | `/budget/{user_id}` · `/budget` | Read or set the spending limit `{user_id, limit_usd, reset_spent}` |
| `GET` | `/notes/{user_id}` | Note bot (`tokens_used` is always 0) |
| `POST` · `GET` | `/hope/review` · `/hope/apply` · `/lessons` | Hope's zero-token failure review, kept rules and lessons |
| `GET` | `/proof` | The latest evaluation reports: keyword reader, Nano reader, and the blind Nano-vs-Ultra comparison (`null` where missing) |
| `GET` | `/health` | Status and which model serves each tier |

If the model backend is unreachable, `/chat` returns `503` with the reason.

---

## Project layout

```
src/agent/        profiles, conflict detection, routing, signals, prompts, LLM client, decision logger
src/agent/hope.py zero-token failure review and kept reader rules
src/api/          FastAPI routes, request schemas, dependencies
src/main.py       app entry point (API + product page)
src/web/          product page (single HTML file)
src/db/           SQLite connection and schema
src/eval/         scenarios, grading with reason codes, false-claim checks, saved reports
src/devdash/      local test dashboard (stdlib server + one HTML page)
src/cli.py        terminal interface
models.toml       offline / online models per tier, with prices
docs/reports/     saved runs (.json.gz); older ones in docs/reports/archive/
project images/   screenshots used in this README
tests/            323 unit tests (no network)
```

---

## Known limitations

- The Nano reader keeps only the first request it finds in a message (extra keys were mostly invented on the 4B model), so "no bullets and be casual" teaches one of the two. It misses some phrasings rather than guessing.
- Behaviour signals cover thumbs, reasons, Copy and retry; not yet edits to an answer or reading time.
- Local stand-in models behave differently from Nemotron; prompts will be re-tuned on Token Factory.

---

## License

[MIT](LICENSE)
