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
- `bkanalysis` **never imports** `bkfeed`. Their only contract is the file format, defined once in
  `bkanalysis/transforms/plaid/raw_files.py` (folder layout, file names, read-only functions); `bkfeed` imports it from
  there (see "Output").
- `plaid-python` is an **optional dependency** (`pip install .[feed]`): the dashboard image doesn't get it.
- The Plaid source transform lives in `bkanalysis/transforms/plaid/`, **next to** `transforms/account_transforms/`: those modules turn
  one statement file into rows, while Plaid data is an incremental log (added / modified / removed) over several
  accounts, with stable transaction IDs and richer fields. The statement `Loader` must never see Plaid files.

## Plaid transform (`bkanalysis/transforms/plaid/transform_plaid.py`)

Same interface as the statement transforms: `can_handle(path, config)` and `load(path, config)`, where `path` is one
connection folder (`$PLAID_PATH/<env>/<label>`) and `config` the `[Plaid]` section of `config/config.ini`. Like them,
it rebuilds the whole history on every load: it reads every fetch folder oldest first and applies each
`/transactions/sync` page in order (added and modified replace by `transaction_id`, removed deletes), so a full
re-sync counts nothing twice and keeps the history the bank no longer serves.

**An unbroken history is required.** Each fetch must start where the previous one stopped (its `cursor_before` = the
previous `cursor_after`), or from scratch (no `cursor_before`: a full sync, a valid restart); the oldest folder must
start from scratch. Otherwise a fetch folder is missing and the changes it held are lost: `load` raises
`IncompleteHistoryError` naming the folder instead of returning data that could lack rows or keep removed ones.

- **Posted only:** pending transactions are dropped (when one posts, Plaid adds it under a new ID and removes the
  pending one).
- `Date` = purchase date (`authorized_date`) when the bank gives one (it matches the statements' transaction date),
  else the posted date. `Amount` = −`amount` (Plaid: positive = money out). `Memo` = `name`. `Subcategory` = Plaid's
  detailed category, a first guess only: the memo mapping still categorises.
- Extra columns: `TransactionId`, `PostedDate`, `MerchantName`, `MCC`, `SourceFile` (`plaid/<label>/<fetch folder>`).
- **Accounts are opted in by name** in the config; any other account of the connection is skipped with a warning
  (e.g. a loan the pipeline already generates):

  ```ini
  [Plaid]
  accounts = {'<label>:<account_mask>': ('<account name>', '<account type>'), ...}
  ```

  The names must be the ones the statements use, so each account's history continues across the switch.

## Merge with the statements (`bkanalysis/transforms/plaid/merge_plaid.py`)

`DataManager` loads the statements as before (the `Loader` never sees Plaid files), then, when `config.ini` has a
`[Plaid]` section, every connection folder under `[Plaid] folder` (`<PLAID_PATH>/<env>`), and merges them before
processing:

```ini
[Plaid]
folder   = /plaid/production
accounts = {...}
```

- **The statements are the source of truth.** For each account, the cutoff is the date of its last statement row:
  Plaid rows dated after it are added, all others dropped. No cutoff is configured: downloading a newer statement
  moves it forward on the next build.
- **Never a duplicate:** a statement row is never dated before the purchase, and a Plaid row's `Date` is the purchase
  date, so a Plaid row dated after the last statement row can't be in the statements.
- **A temporary gap is accepted:** a transaction bought on or before the cutoff but posted after the statement was
  downloaded (late refund, hotel bill, same-day charge) is missing until the next statement download, which has it.
  Matching rows across the boundary belongs to a later reconciliation report, not to the build.
- **Possible later: an overlap check** that closes that gap at once: in the few days before the cutoff, add the
  Plaid rows with no matching statement row (same account and amount, close date, matched one-to-one). Left out for
  now on purpose: it is the most complex option, and a wrong non-match (an amount or date that differs between the
  two sources) would count a transaction twice. Decide once the reconciliation report shows how often the gap occurs.
- An account with no statement rows takes every Plaid row, with a warning (a name in `[Plaid] accounts` that doesn't
  match the statements' account name would otherwise duplicate its whole history silently).
- A missing `[Plaid] folder`, or an `IncompleteHistoryError`, stops the build: no output rather than wrong output.

Not yet: the reconciliation report.

## Code structure

The `bkfeed` command is a console-script entry point declared in the packaging (`bkfeed …` = `python -m bkfeed …`).
The CLI is a thin layer; the logic lives in plain modules that the CLI, the scheduler, tests and notebooks all call.

```
bkfeed/
  __main__.py           python -m bkfeed → cli.main()
  cli.py                parse arguments, call one function, print the result. No logic
  config.py             bkconfig.ini + path environment variables; environment and label validation
  plaid_utils.py        shared Plaid pieces: API version, environments, error helpers, Hosted Link sessions
                        (create, scan, poll). No secret: the client comes from secret_store.make_client
  file_utils.py         durable file writes (create + fsync, folder fsync), UTC timestamp format
  secret_store.py       secrets folder checks, token store, backups, recovery files, pending Link session
  link.py               check_institution(), start_link(), complete_link(), link_sandbox(): library only, see "Linking"
  fetch.py              fetch(label) → one raw folder
  raw_files_handler.py  writing side of the raw file format (atomic folder write, token check); newest cursor; fetch
                        lock. The format and its readers come from bkanalysis.transforms.plaid.raw_files
  fetch_log.py          fetch log: one line per connection per attempt, failures included
  status.py             status(): health of each connection, from the stored files only
  reauth.py             start_reauth(), complete_reauth(): update mode for an existing connection
  build.py              build(): the bkanalysis build (statements + Plaid -> data_manager.csv, unmapped_memos.csv,
                        then the prices: data_market.csv, then status.json), unattended, under the fetch lock;
                        describe(): its one-line outcome
  refresh.py            refresh(): fetch every enabled connection, then build if [bkfeed] build is on;
                        describe(): the one-line outcome per connection
  schedule.py           Schedule: the [schedule] settings (times, days, time zone, retry delay), the scheduled
                        moments they give. Pure; used by config, the scheduler and status
  scheduler.py          serve(): refresh when due, wait for the next check, repeat. The decisions (run_is_due,
                        refresh_if_due) are separate from the loop
```

- `bkfeed` may import `bkanalysis` (for the build step in `refresh()`); never the other way round.
- Notebooks import the modules (`from bkfeed import fetch`) instead of copying code.

## Commands

| Command | What it does | Notes |
|---|---|---|
| `reauth <label>` | Update mode on an existing connection: prints a Hosted Link URL, waits for the sign-in, shows the connection's state | Same connection, same token, no new slot, nothing written (see "Re-authentication") |
| `fetch [label…]` | `/transactions/sync` + `/accounts/get` + `/item/get` → raw files | One-off pull |
| `refresh` | Bring the data up to date now: `fetch` all enabled connections, then `build` if `[bkfeed] build` is on | What the scheduler runs; the build runs even if a connection failed (the others' data is still new) |
| `build` | Rebuild `data_manager.csv` from the statements and the raw Plaid files, without fetching | After mapping memos or adding a statement; exit 1 if it fails |
| `serve` | Long-running scheduler: `refresh` at the times in `[schedule]` | The container's main command |
| `status [--json]` | Per connection: state, last successful fetch, last error, consent expiry, when Plaid last got data from the bank | Makes failures visible instead of silently stale data. Offline (see "Status"); exit 1 if any connection needs attention |

There is **no `link` command**, on purpose: see "Linking".

Dropped (2026-12-16): `list` (shown by `status`), `verify-tokens` (every scheduled fetch proves the token works, and
`status` shows when it stops), `revoke` (a rare emergency, done at the bank or with `/item/remove` by hand; it frees no
slot, so it isn't worth a command that can be typed by mistake).

Implemented so far: **`reauth`**, **`status`**, **`fetch`** (v1, tested against Plaid sandbox: full sync, then incremental from the stored cursor,
both from the command line and in the container with the raw files on the NAS share), **`refresh`** and **`serve`**
(tested against Plaid sandbox, from the command line and in the hardened container: scheduled run, `docker stop`).
**`build`** (and the build in `refresh`) runs `DataManager(interactive=False)`: no prompt, the mapping files are never
written, a memo with no mapping keeps its cleaned text with an empty Type. Those memos are counted in one log line
(no memo text or amounts in the logs) and listed in `$DATA_PATH/unmapped_memos.csv`, rewritten on every build, to be
mapped in the next interactive run. Before building it checks that the `bkanalysis` config reads the Plaid folder of
the environment bkfeed fetches (`[Plaid] folder` = `$PLAID_PATH/<env>`) and that `DATA_PATH` exists; it reads the raw
files and writes the outputs under the fetch lock (an older build never replaces a newer one), `unmapped_memos.csv`
first and `data_manager.csv` last, each atomically: a failed build leaves `data_manager.csv` as it was, unless only
syncing its folder to disk failed after it was replaced (the failure line says so). A statement file that fails to
load stops the build (the notebook only prints it and goes on). Then, still under the lock, it rebuilds the prices
the dashboard values the dataset with: `MarketManager("USD").load_prices` (the dashboard's reference currency; the download caches cleared first, as
`serve` runs build after build in one process) (daily, up to today, from
Yahoo Finance) -> `data_market.csv` + `data_market_asset_map.csv`, the map first and the prices last, each atomically.
A failure there keeps the previous price files and doesn't undo the dataset: the line reads `ok build: …; prices
FAILED: … (data_market.csv is unchanged)` (or, if only syncing it to disk failed, that the new file may be in
place) and counts as a failed build (exit 1, logged as an error). The build
therefore needs network access (Yahoo Finance; also for `[Market] instr_to_preload`).
Last, still under the lock, it writes `$DATA_PATH/status.json` (atomically): the signal a reader such as the dashboard
watches to know a new build is complete, since the files above are each replaced atomically but not together. It is
replaced on every build and holds the build's summary, counts and dates only (`built_at`: when, UTC):

```json
{
  "format": 1,
  "built_at": "2026-12-21T10:00:43+00:00",
  "dataset": {"file": "data_manager.csv", "rows": 39358, "last_date": "2026-12-18"},
  "prices": {"file": "data_market.csv", "ok": true, "assets": 94, "last_date": "2026-12-21"},
  "unmapped": {"file": "unmapped_memos.csv", "transactions": 12, "memos": 11}
}
```

It is written even when only the prices failed (`prices.ok` false: `data_market.csv` is the previous one), never when
the dataset failed, so it always describes the `data_manager.csv` in place. `format` changes only if a field changes
meaning or goes away. If writing it fails, the line ends `status.json FAILED: …` and the build counts as failed: the
dataset is in place, but readers won't notice it until the next build.

For a reader (the dashboard, implemented in `bkwebapp/data_source.py`): `status.json` marks a finished build, but nothing stops the next build while a reader
loads, the lock covers writers only. The reader's rules, all from file modification times (one `stat` per file):
- **Signal.** Reload when `status.json`'s modification time changes: that build's files are all in place. (Not
  `built_at`, which has whole seconds: two builds can't finish in the same second, a build takes tens of seconds,
  but the file's time doesn't depend on that.)
- **Consistent load.** Note the times of `status.json` and of the outputs, load, then check them again: if any
  changed, a build wrote meanwhile; discard what was loaded and try again at the next check. Loading only starts
  when no output is newer than `status.json` (otherwise a build is under way).
- **No signal.** An output newer than `status.json` (or no `status.json` at all) that hasn't changed for a while
  (10 min; a build writes all its files within a minute or two) is loaded anyway, shown as unconfirmed: a build
  that stopped before writing `status.json`, an older bkfeed, or files copied by hand from a manual `bkanalysis`
  run. Until then a running reader keeps what it has; one starting with nothing loads the files as they are.
- **Prices.** `prices.ok` false: the dataset is new but `data_market.csv` is the previous build's (values after its
  last date are not current): load the dataset and say the prices are stale (from `data_market.csv`'s last date).

Out of scope: transforming data (that's `bkanalysis`), webhooks, any web server or open port, money movement.

## Linking (library only)

A new connection uses a Plaid Trial slot, and removing a connection does not free it. Linking is rare (once per
bank) and always done by a person, so it is **not exposed in the command line**: no typo, script or scheduled job can
start one. The functions are tracked and tested here, and a notebook (outside this repo) calls them:

| Function | What it does |
|---|---|
| `check_institution(client, institution_id)` | Read-only: name, OAuth, transactions support, health |
| `start_link(secrets, env, label, institution_id)` | Refuses a label that already has a token (items, backup, recovery file) or a pending session with a completed sign-in; creates a Hosted Link session (`transactions` only, 730 days); saves the session on disk **before** returning the sign-in URL |
| `complete_link(secrets, env, label, institution_id)` | Polls the session (every attempt, not only the first), checks the bank **before** the exchange (a wrong pick is discarded: no slot used), exchanges with retries (safe: same public token gives the same access token), saves the token (`save_item_safely`), verifies it with `/item/get` using the copy read back from disk, clears the session. Safe to call again within 30 minutes of signing in, also after a crash: this replaces `resume-link`. If the token was already saved by an interrupted call (in `items.json`, or only in a `RECOVERY-*` file, which it then moves into `items.json`), it only verifies and finishes (no second exchange) |
| `link_sandbox(secrets, label)` | Sandbox only: a fake connection without sign-in, for tests |

Token storage (`secret_store.py`): `save_item` (adds only; the write guard refuses any change that would remove or alter a
stored token), the write-once read-only backup, `save_item_safely` (read-back check, emergency `RECOVERY-*` file,
`TokenNotSavedError` carrying the token if even that fails), `restore_from_backup`, `list_items` (no tokens).
Every change to `items.json` holds an exclusive lock (`.items.lock`). Backups and recovery files are matched by the
env and label written inside them, never by a name prefix (label `bank` must not match `bank-a`). Recovery files get
a unique name and are created exclusively (never replaced).

**Check `saved_in` after `complete_link`.** When it names a `RECOVERY-*` file instead of `items.json`, the token is
safe but `fetch` can't use it yet (fetch reads only `items.json`), and the pending session is kept. Fix the write
failure, then call `complete_link` again: it moves the token into `items.json` with its backup, without a new
exchange. Likewise, if a save stopped between `items.json` and the backup, calling `complete_link` again writes the
missing backup (`ensure_backup`) before finishing; if that still fails it raises and keeps the session.
Backups are written complete under a hidden temporary name and published with a hard link (never replaces an
existing one). A file that can't be read counts only for the label its exact name belongs to.

## Guards (in code, not in notebooks)

- **Environment:** sandbox by default. Production must be chosen explicitly (`environment = production` in
  `bkconfig.ini`, which the scheduled job uses, or `--env production`) **and** needs its secret present; when the
  secret is absent, refuse with a clear message (leaving it out is a deliberate safety setting, not an error to work
  around).
- **Products hard-coded to `transactions`.** No option enables `auth`, `identity`, `transfer` or others.
- **Linking:** library only (no command); refuse if the label already has a token, a backup or a recovery file;
  check the bank before the exchange; save the Link session before sign-in so an interrupted link can be resumed;
  rehearse in sandbox first.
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

The proof of concept (outside this repo) had the working code: credentials loading and filesystem checks (moved to
`secret_store.py`), token storage with backups and recovery (moved to `secret_store.py`), the Hosted Link flow with session polling
(moved to `link.py`). Its notebook is now a thin client of `bkfeed` for both linking and fetching.

## Data pull (fetch): draft, under discussion

### Trigger

- **Scheduled** by the container itself (option A), at the times in `[schedule]` (default 05:00 every day, New York
  time): the container's main command is `bkfeed serve`, a long-running loop that calls `refresh()` in-process
  (`fetch` for every enabled connection, then the `bkanalysis` build). Compose runs it with `restart: always`.
  Outbound only; no webhook.
- A run always fetches **every** enabled connection; `serve` only decides **whether a run is due**, from the files
  fetches already leave (no separate state): a run is due when some enabled connection has no attempt (fetch log entry
  or raw folder) since the most recent scheduled time. So:
  - **missed runs**: if the server was off at the scheduled time, `serve` runs once at start-up, not once per missed
    run;
  - a connection whose fetch **failed** was attempted: it doesn't trigger another run before the next scheduled time
    (a `needs sign-in` would fail again; a temporary error is covered by the next run; `status` reports both);
  - a run that **could not start** (lock taken, Plaid client can't be built) logs no attempt, so it stays due and is
    retried after `[schedule] retry_after`;
  - attempt times in the future are ignored (a clock moved back, or an edited log on the share would otherwise hold
    the runs back for good); a fetch log that can't be read is skipped with a warning (the raw folders still show
    every success).
- `serve` reads `bkconfig.ini` again every 5 minutes and checks at once when it changed: `enabled = false` pauses a
  connection, and a new `[schedule]` applies, without a restart and without waiting for the old wake time. While the
  file can't be read, nothing is fetched (not with the old settings).
- A bad `[schedule]` is a config error for every command (so `serve` stops at once, not at the first run). `serve`
  sleeps in steps of at most 5 minutes (a clock change or a suspended host can't make it oversleep), never dies on a
  failed check, and exits cleanly on `SIGTERM` (`docker stop`; a fetch folder still being written is removed).
  `tzdata` comes with the `[feed]` extra: the slim image has no time zone database.
- **Manual**: `docker compose exec <service> bkfeed fetch [label…]` (or `status`, `reauth`) inside the running
  container; `bkfeed refresh` runs the whole job now. Neither waits for the schedule.
- One run at a time (lock file). A failed connection doesn't stop the others.
- A problem that stops every connection stops the run before any attempt and is **not** written to the fetch log:
  the lock already taken (another fetch is running: nothing was attempted), or a Plaid client that can't be built
  (e.g. production's secret left out on purpose). Otherwise `status` would mark every connection `failing` for
  something that isn't about any of them. Duplicate labels on the command line are fetched once.

### Inputs

| Input | Source | Secret? |
|---|---|---|
| Environment, connections, schedule | `config/bkconfig.ini` (see "Configuration") | No |
| Folder paths | Environment variables (see "Configuration") | No |
| Plaid client ID + secret | `.env` in the secrets folder | Yes |
| Access token + item ID per connection | Token store in the secrets folder | Yes |
| Sync cursor | The newest raw file of that connection (no separate state) | No |

`fetch` only reads the secrets folder (it can be mounted read-only); linking (`bkfeed.link`, from the notebook) writes to it.

### Output

One folder per connection per run, written to a temporary name and renamed when complete (never a partial folder):

```
$PLAID_PATH/<env>/<label>/<UTC timestamp>/
  transactions_sync.json   every /transactions/sync page of this run, verbatim, in order
  accounts_get.json        /accounts/get: accounts + balances (a balance history, one point per fetch)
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
| Raw Plaid files (`PLAID_PATH`) | On the NAS share, **next to** the dashboard's data folder but **not inside** it | Can't be re-fetched beyond the bank's history window, so this storage **must be backed up** (snapshots and an offsite copy): a lost fetch folder is restored from there, never re-fetched (see the decisions log). The dashboard only needs the final CSV |
| Secrets (`SECRETS_PATH`): `.env`, token store, backups | Server's **local disk**, owner-only permissions | The NAS share is world-writable: fine for data, not for credentials |

**Threat model for the NAS side.** Anyone who can write to the share can alter the raw folders, the newest
manifest's cursor and the fetch log: at worst fetches fail (Plaid rejects a bad cursor; a folder dated in the future
blocks new ones) or `status` reports wrong health, until the bad files are moved aside. They can't obtain a secret
or a token (those are only on local disk), move money (transactions only) or link a bank. Write access to the share
already allows far worse (deleting the statements and the dataset), so bkfeed doesn't try to defend the raw files
against it; the NAS's own snapshots and backups are the protection.

## Status

`bkfeed status` makes no Plaid call and needs no secret or lock: it reads the newest raw folder of each connection
(its `manifest.json` and `item_get.json`) and the **fetch log**, `$PLAID_PATH/<env>/fetch_log.jsonl`. `fetch` appends
one line to that log per connection per attempt (time, label, ok, folder or Plaid's error fields; never a token),
because a failed fetch writes no raw folder. The log is bkfeed's own: not part of the raw file format.

States, most urgent first:

| State | When | What to do |
|---|---|---|
| `needs sign-in` | Last attempt (newer than the last success) or the item reports `ITEM_LOGIN_REQUIRED`, or the consent has expired | `reauth`: sign in at the bank (update mode, same connection, no slot) |
| `failing` | Last attempt failed with another error, or the newest fetch folder can't be read | Usually temporary: the next run retries. A damaged folder: move it aside |
| `consent expires soon` | Consent ends within 30 days | `reauth` before the date |
| `never fetched` | No raw folder yet | |
| `stale` | Two scheduled runs passed without a successful fetch (one missed run is tolerated), no failure logged | Is `serve` running? |
| `ok` / `disabled` | | Nothing |

Without webhooks, Plaid's warnings (`PENDING_EXPIRATION`, `PENDING_DISCONNECT`) never arrive: the consent date in
`item_get.json` and the fetch errors are what `status` has. Some banks report no consent date (Chase, Wells Fargo).

## Re-authentication (update mode)

Banks end a connection's access now and then (password change, new consent request, expired consent): its fetch
fails with `ITEM_LOGIN_REQUIRED`, `status` shows `needs sign-in`, and the other connections keep updating. The
scheduled refresh never waits for a person: it just fails that connection at each run until it is repaired.

`bkfeed reauth <label>` repairs it on Plaid's side:

1. `/link/token/create` with the connection's **existing access token** and **no products** (update mode), as a
   Hosted Link session (URL valid 30 minutes).
2. You open the URL and sign in at the bank.
3. `/link/token/get` is polled until a session records a success (abandoned attempts are reported and skipped).
   Update mode yields **no public token**: nothing is exchanged, the access token and item ID don't change.
4. `/item/get` shows whether the error has cleared, and the new consent expiry if the bank reports one.

It writes nothing to the secrets folder (read-only mount is fine) and saves no session: an interrupted
re-authentication loses nothing, run it again. It also works on a healthy connection, to renew consent before it
expires. The next fetch continues from the stored cursor and catches up on everything missed, as far back as the
bank serves history (Capital One: ~90 days, so don't leave it broken for months).

Rehearsal in sandbox: `reauth.reset_login_sandbox(secrets_path, label)` (`/sandbox/item/reset_login`) forces
`ITEM_LOGIN_REQUIRED`; then `bkfeed --env sandbox reauth <label>` and sign in with `user_good` / `pass_good`.

## Configuration

Follows the conventions of the dashboard image (`AccountReportingWebapp`): **paths come from environment variables
with container defaults**, settings come from an `.ini` in a `config/` folder resolved relative to the working
directory (like `bkanalysis`'s `config/config.ini`, see `config_helper.source`).

| Environment variable | Default | What |
|---|---|---|
| `DATA_PATH` | `/data` | Dashboard data folder: the build writes `data_manager.csv`, `data_market.csv` + `data_market_asset_map.csv` (same names and default as the dashboard), `unmapped_memos.csv`, then `status.json` last, here. Must exist; never created |
| `PLAID_PATH` | `/plaid` | Raw Plaid files |
| `SECRETS_PATH` | `/secrets` | Plaid `.env` (client ID + per-environment secrets), token store, token backups |

Settings: `config/bkconfig.ini` (no secrets, no paths; `*.ini` is gitignored), kept with the deployment:

```ini
[bkfeed]
environment = production            ; sandbox | production
build       = false                 ; true: refresh rebuilds data_manager.csv and data_market.csv after fetching

[schedule]                          ; every setting optional; these are the defaults
times       = 05:00                 ; one or more, comma-separated: 05:00, 17:00 = twice a day
days        = daily                 ; or weekdays, comma-separated: mon, thu = twice a week
timezone    = America/New_York      ; the times are local to it, never the container's clock
retry_after = 15                    ; minutes before retrying a run that could not start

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
- The build reads that `bkanalysis` config the usual way (`BK_DATA_ROOT/config/config.ini` when `BK_DATA_ROOT` is
  set, which also makes its relative paths start there).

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
  `CMD ["serve"]`.
- Compose hardening (tested): `read_only: true` with a `tmpfs` on `/tmp`, `cap_drop: [ALL]`,
  `no-new-privileges`; only the mounts are writable.

Mounts:

| Container path | Host side | Mode |
|---|---|---|
| `/app/config/` | Deployment `config/` folder (`bkconfig.ini`, later `config.ini`) | read-only |
| `/secrets` | Local disk, owner-only | read-only (linking writes to it from the host, not from the container) |
| `/plaid` | NAS, next to the dashboard data | read-write (append-only by design) |
| `/data` | The dashboard's data folder | read-write (pipeline output) |

- **Nothing personal is ever in the image or the repo.** No config is copied into the image: it is mounted at
  `/app/config/`. The image holds only code that is already public on GitHub, so publishing it exposes nothing.
- Guard: a build check (CI or `BUILD_HELP`) lists the image's files and fails if it finds `*.ini`, `*.csv`, `.env`,
  `*.json` data or notebooks.
- **Linking** is not done in the container: it runs from the notebook on the host, writing to the same secrets
  folder (read-write there). The scheduled job only reads it. Hosted Link needs no inbound port: the URL is opened in
  a browser and Plaid is polled.
- **User:** the secret files are owner-only, so the container must run with the owner's UID: compose sets `user:`
  to it (the image's `appuser` is the default otherwise).
- The secrets-folder checks (owner-only permissions, not a network filesystem) still run inside the container.
- Timezone for the schedule comes from `bkconfig.ini` (`[schedule] timezone`), not from the container's clock.

## Output and logs

- **Command results are printed** by the CLI: the `status` table (or `--json`), the `fetch` summary, the `reauth`
  sign-in URL, on stdout; errors (`FAILED <label>: ...`, `bkfeed: ...`) on stderr. They are the product of the
  command, so no timestamps or levels.
- **Diagnostics go through `logging`**: each module logs to `logging.getLogger(__name__)` (progress while waiting
  for a sign-in, retries, a fetch log that couldn't be written). The library never decides where they go:
  `cli.setup_logging()` sends the `bkfeed` loggers to stderr from INFO and the `bkanalysis` ones from WARNING; a notebook calls `logging.basicConfig`;
  tests read them with `caplog`. `serve` uses the same setup with a UTC timestamp and the level on each line.
- **What is kept:** output of `docker compose exec ... bkfeed <command>` goes only to the terminal that ran it (the
  reauth URL is never stored). The output of the container's main process (`serve`) goes to Docker's log (`docker
  logs`); its compose service sets log rotation (e.g. `max-size: 10m`, `max-file: 3`). The durable history is the
  fetch log (`fetch_log.jsonl`) and the raw fetch folders, which is what `status` reads.

## Decisions log

- Runs scheduled **inside the container** (`bkfeed serve`, like chore-aisist), not by host cron or a systemd timer;
  when, in `[schedule]` (default 05:00 every day, New York time): times + weekdays, no cron expression (no extra
  dependency).
- A run fetches every enabled connection; `serve` only decides whether a run is due (no per-connection selection).
  Off-schedule fetches are manual: `bkfeed fetch [label…]` or `bkfeed refresh`.
- Raw Plaid data on the NAS next to the dashboard data (not inside it); secrets on local disk.
- Settings in `config/bkconfig.ini`, paths in environment variables, secrets in `.env`: same conventions as the
  dashboard image and `bkanalysis`.
- Container conventions copied from `AccountReportingWebapp` (slim base, explicit `COPY`, non-root, Docker Hub via
  `BUILD_HELP`), except that config is mounted, not baked in.
- No seeding: the history starts with the first `bkfeed fetch`, not with the proof of concept's captures.
- Linking is a library (`bkfeed.link`), called from a notebook, never a command: a slot can't be used by mistake.
- No Plaid-side repair (`fetch --full` / `--repair`): a lost raw folder is restored from the backups, like a lost
  statement. The transform refuses a gap between the folders that remain (`IncompleteHistoryError`) instead of
  guessing; it can't notice a lost **newest** folder (the others still form an unbroken chain), so the backups are the
  only protection there.
- **The statements are the source of truth.** Plaid only adds, per account, what is dated after its last statement
  row; no cutoff dates to configure. No overlap matching for now (see "Merge with the statements").
