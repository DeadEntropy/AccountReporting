# bkfeed: design

Status: **draft**. Guidance for implementing `bkfeed`; update it as decisions are made.

This repo is **public**: this file holds the design only. No secrets, tokens, account numbers, personal paths or real
transaction data, here or anywhere in the repo.

## Purpose

`bkfeed` pulls bank transactions from **Plaid** and stores the raw responses as files. It is the only part of the
system that talks to Plaid or holds Plaid credentials.

`bkanalysis` turns those files into the standard transaction format, the same way it turns bank statements into it,
and merges both sources. The two packages communicate **only through files**:

```
bkfeed (fetch: holds secrets)  ──▶  raw Plaid files (append-only history)  ──▶  bkanalysis (Plaid source: pure, no network)
                                                                                    │
                                    raw bank statements  ──▶  bkanalysis transforms ─┤
                                                                                    ▼
                                                                    merge (per-account cutoffs) → processing → data_manager.csv
```

Why files:

- **Rebuildable:** replaying the full history of raw files regenerates the output. If the output is lost, or the
  transform changes, nothing has to be fetched again (and some of it couldn't be: banks may only serve ~90 days).
- **Offline development and tests:** the transform never needs credentials or network.
- **Security:** only `bkfeed` sees the Plaid secret and access tokens.
- **Isolated failures:** a Plaid outage stops the fetch, not the rebuild; a transform bug loses no Plaid data.

## Package boundary

- `bkfeed/` is a top-level package next to `bkanalysis/`, in the same repo and image build.
- `bkanalysis` **never imports** `bkfeed`. Their only contract is the file format (see "Raw file format").
- `plaid-python` is an **optional dependency** (`pip install .[feed]`): the dashboard image doesn't get it.
- The Plaid source transform lives in `bkanalysis` but **outside** `transforms/account_transforms/`: those modules turn
  one statement file into rows, while Plaid data is an incremental log (added / modified / removed) over several
  accounts, with stable transaction IDs and richer fields. The statement `Loader` must never see Plaid files.

## Code structure

The `bkfeed` command is a console-script entry point declared in the packaging (`bkfeed …` = `python -m bkfeed …`).
The CLI is a thin layer; the logic lives in plain modules that the CLI, the scheduler, tests and notebooks all call.

```
bkfeed/
  __main__.py    python -m bkfeed → cli.main()
  cli.py         parse arguments, call one function, print the result. No logic
  config.py      bkconfig.ini + path environment variables
  store.py       secrets folder checks, token store, backups, recovery files
  link.py        link(), resume_link(), reauth()
  fetch.py       fetch(label) → one raw folder
  rawfiles.py    write (atomic) and read raw folders; newest cursor
  daily.py       run_daily(): fetch every enabled connection, then the bkanalysis build
  scheduler.py   serve(): sleep until the next run time, call run_daily() in-process, repeat
```

- `bkfeed` may import `bkanalysis` (for the build step in `run_daily()`); never the other way round.
- Notebooks import the modules (`from bkfeed import fetch`) instead of copying code.

## Commands

| Command | What it does | Notes |
|---|---|---|
| `link <label>` | New connection via Hosted Link → exchange public token → save access token + write-once backup | Uses a Plaid connection slot (not freed by removal): guarded, see below |
| `resume-link` | Finishes a link whose sign-in completed but whose token wasn't saved | Avoids re-linking (a second slot) after a crash |
| `reauth <label>` | Update mode on an existing connection | Same connection, no new slot. For login-required errors and before consent expiry |
| `fetch [label…]` | `/transactions/sync` + `/accounts/get` + `/item/get` → raw files | One-off pull |
| `run-daily` | `fetch` all enabled connections, then the `bkanalysis` build | What the scheduler runs |
| `serve` | Long-running scheduler: `run-daily` at the configured time | The container's main command |
| `status` | Per connection: Plaid error state, consent expiry, last successful fetch, slots used | Makes failures visible instead of silently stale data |
| `list` | Local registry: label, institution, item ID, accounts | Never prints tokens |
| `verify-tokens` | Each token stored, backed up, and still accepted by Plaid | |
| `revoke <label>` | `/item/remove` | Emergency stop. Explicit confirmation; does not free a slot |

First milestone: `link`, `resume-link`, `fetch`. The rest follow.

Implemented so far: **`fetch`** (v1, tested against Plaid sandbox: full sync, then incremental from the stored cursor,
both from the command line and in the container with the raw files on the NAS share).

Out of scope: transforming data (that's `bkanalysis`), webhooks, any web server or open port, money movement.

## Guards (in code, not in notebooks)

- **Environment:** sandbox by default. Production must be chosen explicitly (`environment = production` in
  `bkconfig.ini`, which the scheduled job uses, or `--env production`) **and** needs its secret present; when the
  secret is absent, refuse with a clear message (leaving it out is a deliberate safety setting, not an error to work
  around).
- **Products hard-coded to `transactions`.** No option enables `auth`, `identity`, `transfer` or others.
- **Linking:** refuse if the label already has a token, a backup or a recovery file; show slots used and ask for
  confirmation; save the Link session before sign-in so an interrupted link can be resumed; rehearse in sandbox first.
- **Token storage:** atomic writes (`fsync`, `os.replace`, directory `fsync`), read back and compared; never remove or
  change a stored token; write-once read-only backup per connection; emergency recovery file if saving fails.
- **Secrets on local disk only** (owner-only permissions; refuse a network filesystem). Never in the repo, the image,
  logs or command output.
- **Raw files never contain a token** (checked before writing).

## Plaid notes

- SDK v48 (`from plaid import Plaid, PlaidEnvironment`): the client **defaults to production**, always pass the
  environment. Errors are `plaid.core.api_error.ApiError` with a model (not a dict) in `e.body`.
- API version pinned (`2020-09-14`).
- `/transactions/sync` pages with `has_more`; on `TRANSACTIONS_SYNC_MUTATION_DURING_PAGINATION` restart the
  pagination from the cursor the sync started with.
- Some institutions give ~90 days of history and no pending transactions, whatever is requested.

## Starting point

The proof of concept (outside this repo) has working code to move here: credentials loading and filesystem checks,
token storage with backups and recovery, the Hosted Link flow with session polling, and snapshot capture/load of raw
responses. Its notebook becomes a thin client of `bkfeed`.

## Data pull (fetch): draft, under discussion

### Trigger

- **Scheduled**, once a day at **05:00 local time**, by the container itself (option A): the container's main
  command is `bkfeed serve`, a long-running loop that calls `run_daily()` in-process (`fetch` for every enabled
  connection, then the `bkanalysis` build). Compose runs it with `restart: always`. Outbound only; no webhook.
- **Missed runs:** if the server was off at 05:00, `serve` runs once at start-up when the last successful run is
  older than the last scheduled time.
- **Manual**: `docker compose exec <service> bkfeed fetch [label…]` (or `status`, `list`) inside the running
  container; `bkfeed run-daily` runs the whole job now.
- One run at a time (lock file). A failed connection doesn't stop the others.

### Inputs

| Input | Source | Secret? |
|---|---|---|
| Environment, connections, schedule | `config/bkconfig.ini` (see "Configuration") | No |
| Folder paths | Environment variables (see "Configuration") | No |
| Plaid client ID + secret | `.env` in the secrets folder | Yes |
| Access token + item ID per connection | Token store in the secrets folder | Yes |
| Sync cursor | The newest raw file of that connection (no separate state) | No |

`fetch` only reads the secrets folder (it can be mounted read-only); `link` and `reauth` write to it.

### Output

One folder per connection per run, written to a temporary name and renamed when complete (never a partial folder):

```
$PLAID_PATH/<env>/<label>/<UTC timestamp>/
  transactions_sync.json   every /transactions/sync page of this run, verbatim, in order
  accounts_get.json        /accounts/get: accounts + balances (a daily balance history)
  item_get.json            /item/get: status, consent expiry
  manifest.json            run metadata: time, cursor before/after, counts, request IDs, SDK + API versions
```

- Written on every run, even with no new transactions (balances, proof the run happened).
- **Append-only:** files are never edited or deleted. The `bkanalysis` Plaid source replays all folders of a
  connection in order.
- A run that fails writes no folder; the error goes to a run log used by `status`.

### Storage locations

| What | Where | Why |
|---|---|---|
| Raw Plaid files (`PLAID_PATH`) | On the NAS share, **next to** the dashboard's data folder but **not inside** it | Can't be re-fetched, so it sits on the redundant, backed-up storage. The dashboard only needs the final CSV |
| Secrets (`SECRETS_PATH`): `.env`, token store, backups | Server's **local disk**, owner-only permissions | The NAS share is world-writable: fine for data, not for credentials |

## Configuration

Follows the conventions of the dashboard image (`AccountReportingWebapp`): **paths come from environment variables
with container defaults**, settings come from an `.ini` in a `config/` folder resolved relative to the working
directory (like `bkanalysis`'s `config/config.ini`, see `config_helper.source`).

| Environment variable | Default | What |
|---|---|---|
| `DATA_PATH` | `/data` | Dashboard data folder: the pipeline writes `data_manager.csv` here (same name and default as the dashboard) |
| `PLAID_PATH` | `/plaid` | Raw Plaid files |
| `SECRETS_PATH` | `/secrets` | Plaid `.env` (client ID + per-environment secrets), token store, token backups |

Settings: `config/bkconfig.ini` (no secrets, no paths; `*.ini` is gitignored), kept with the deployment:

```ini
[bkfeed]
environment = production            ; sandbox | production

[schedule]
time     = 05:00
timezone = America/New_York

[connection:<label>]                ; one section per bank login (Plaid Item)
institution_id = ins_...
enabled        = true               ; false pauses fetching without touching the token
```

- A connection's label links its section to its token in the secrets folder. Labels are lowercase letters, digits and
  `-` (they become folder names).
- `--config <file>` overrides the settings path; `--env sandbox|production` overrides `[bkfeed] environment`
  (default: sandbox). Production still needs its secret in `.env`.
- Secrets folder layout (same as the proof of concept): `.env` (`PLAID_CLIENT_ID`, `PLAID_SECRET_SANDBOX`,
  `PLAID_SECRET_PRODUCTION`), `items.json` (`{env: {label: {access_token, item_id, institution, created_at}}}`),
  `token-backups/`.
- Naming accounts (Plaid `account_id` → the dataset's account names) is **not** `bkfeed`'s job: it lives in the
  `bkanalysis` config (`config/config.ini`) used by the Plaid source transform.

## Running in a container

`bkfeed` runs in a pipeline image built from this repo. Code is in the image; **config, secrets and data are
mounted**, so the image can be rebuilt or published freely.

Image conventions, matching `AccountReportingWebapp`:

- `Dockerfile`, `.dockerignore` and `BUILD_HELP` at the repo root.
- `python:3.11-slim` base, `WORKDIR /app`.
- **Explicit `COPY`** of the runtime code only (`bkanalysis/`, `bkfeed/`, packaging files), never `COPY . .`;
  `.dockerignore` as defence in depth (tests, notebooks, docs, `*.ini`, `*.csv`, `.env`, data).
- Non-root `appuser`.
- Built, tagged and pushed to Docker Hub as `deadentropy/account_reporting_pipeline:latest` (commands in `BUILD_HELP`).
- **Implemented** (`Dockerfile`, `.dockerignore`): installs `.[feed]` from a throwaway copy of the source, then a
  build step refuses to finish if any `*.ini`, `*.csv`, `*.json`, `*.ipynb` or `.env*` file is in the installed
  packages. `.dockerignore` is an allow-list (`setup.py`, `bkanalysis/`, `bkfeed/` only). `ENTRYPOINT ["bkfeed"]`;
  `CMD` is `--help` until `serve` exists.
- Compose hardening (tested): `read_only: true` with a `tmpfs` on `/tmp`, `cap_drop: [ALL]`,
  `no-new-privileges`; only the mounts are writable.

Mounts:

| Container path | Host side | Mode |
|---|---|---|
| `/app/config/` | Deployment `config/` folder (`bkconfig.ini`, later `config.ini`) | read-only |
| `/secrets` | Local disk, owner-only | read-only for the scheduled job; read-write only for `link` / `reauth` / `resume-link` |
| `/plaid` | NAS, next to the dashboard data | read-write (append-only by design) |
| `/data` | The dashboard's data folder | read-write (pipeline output) |

- **Nothing personal is ever in the image or the repo.** No config is copied into the image: it is mounted at
  `/app/config/`. The image holds only code that is already public on GitHub, so publishing it exposes nothing.
- Guard: a build check (CI or `BUILD_HELP`) lists the image's files and fails if it finds `*.ini`, `*.csv`, `.env`,
  `*.json` data or notebooks.
- **Interactive commands** (`link`, `reauth`, `resume-link`) need the secrets read-write, which the running
  container doesn't have, so they run as one-off containers with the secrets mounted
  read-write (e.g. `docker compose run --rm -v …:/secrets:rw … bkfeed link <label>`). Hosted Link needs no inbound
  port: the command prints a URL to open in a browser and polls Plaid.
- **User:** the secret files are owner-only, so the container must run with the owner's UID: compose sets `user:`
  to it (the image's `appuser` is the default otherwise).
- The secrets-folder checks (owner-only permissions, not a network filesystem) still run inside the container.
- Timezone for the schedule comes from `bkconfig.ini` (`[schedule] timezone`), not from the container's clock.

## Decisions log

- Daily run at 05:00 local time, scheduled **inside the container** (`bkfeed serve`, like chore-aisist), not by
  host cron or a systemd timer.
- Raw Plaid data on the NAS next to the dashboard data (not inside it); secrets on local disk.
- Settings in `config/bkconfig.ini`, paths in environment variables, secrets in `.env`: same conventions as the
  dashboard image and `bkanalysis`.
- Container conventions copied from `AccountReportingWebapp` (slim base, explicit `COPY`, non-root, Docker Hub via
  `BUILD_HELP`), except that config is mounted, not baked in.
- No seeding: the history starts with the first `bkfeed fetch`, not with the proof of concept's captures.
