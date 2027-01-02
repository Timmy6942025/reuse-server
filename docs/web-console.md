# Deployed web console (Modal) - disabled by default

> **reuse-server is local-only and never meant to be deployed.** The supported
> console is `reuse web` (binds `127.0.0.1` only, no token). Ephemeral
> `modal run` (`reuse enhance`) is the only GPU path. `reuse deploy` and
> `modal deploy` are disabled unless `REUSE_ALLOW_DEPLOY=1` is set explicitly;
> never expose a public web endpoint. This document describes the optional
> deployed console for completeness; do not deploy.

`reuse web` runs the console locally on `127.0.0.1`. `reuse deploy --web`
deploys the same `web/index.html` console as a Modal web endpoint so the batch
queue, single-file jobs and server-side YouTube downloads are usable from any
device. The local console is unchanged.

## Deploy and stop (disabled by default)

`reuse deploy` refuses with an error unless `REUSE_ALLOW_DEPLOY=1` is set
explicitly; `modal deploy modal_app.py` is blocked the same way. `reuse deploy
--stop` always works to stop an existing deployment. Do not deploy reuse-server;
use `reuse web` locally.

```bash
REUSE_ALLOW_DEPLOY=1 reuse deploy --web --token "$(openssl rand -hex 24)"   # opt-in only; deploy GPU snapshot + console
REUSE_ALLOW_DEPLOY=1 REUSE_WEB_TOKEN=... reuse deploy --web                 # token from the environment
reuse deploy --stop                                    # stop the app (GPU + console)
```

`reuse deploy --web` requires a token: pass `--token TOKEN` or set
`REUSE_WEB_TOKEN`. Both `reuse deploy` and `reuse deploy --web` require
`REUSE_ALLOW_DEPLOY=1`; without it the command exits 2 with a local-only error
and runs nothing. It passes the token to `modal deploy` as an inline Modal
secret attached to the `web` function. Plain `reuse deploy` (no token) still
deploys the GPU snapshot app, but the web endpoint refuses every request with
`503` until it is redeployed with a token. If `REUSE_WEB_TOKEN` is set in the
environment, plain `reuse deploy` also enables the console.

The command prints the app id, the dashboard URL, the console URL (when Modal
prints a `*.modal.run` endpoint) and the token. Open the console once as:

```
https://<your-endpoint>.modal.run/?token=<TOKEN>
```

The page sets an `HttpOnly`, `SameSite=Lax` `reuse_token` cookie and redirects
to `/`, so the browser UI works without putting the token in every request.
API clients can instead send `X-Reuse-Token: <TOKEN>` or
`Authorization: Bearer <TOKEN>`; `?token=<TOKEN>` also works on any endpoint.

## Security

- **reuse-server is local-only; never deploy.** The deployed console is
  disabled by default (`REUSE_ALLOW_DEPLOY=1` is required to opt in) and is not
  the supported path. Use `reuse web` on `127.0.0.1` instead.
- **The Modal web endpoint is public.** Anyone with the URL reaches the server;
  the token is the only gate. Keep it secret, use HTTPS (Modal's endpoint is
  HTTPS), and rotate it by redeploying with a new token.
- **A token is required.** The server compares the presented token in constant
  time (`SHA-256` + `hmac.compare_digest`) and returns `401` when it is missing
  or wrong. With no `REUSE_WEB_TOKEN` configured it returns `503` and serves
  nothing (except that `/health` also reports `503`).
- **`/health` is the only public route.** It returns
  `{"ok": true, "service": "reuse-web", "auth_required": true}` when a token is
  configured; every other route (including `/` and the API) needs the token.
- **Stop the app when done:** `reuse deploy --stop` (or
  `modal app stop reuse-server`). A deployed app can bill scaledown idle time
  and the web endpoint stays reachable until stopped.
- The token is printed to your terminal by `reuse deploy --web`; it is not
  written to logs, job records or results. Do not commit it or paste it into
  shared logs.

## What runs where

- **`web` (CPU, FastAPI ASGI app):** serves `web/index.html`, authenticates
  requests, accepts uploads, resolves YouTube links, and reads job/batch state
  from Modal Dicts. It is mounted with the `reuse-results` Volume at `/results`.
- **`Enhance` (GPU class, L40S/H100, `max_containers=1`):** the existing
  snapshot-restored enhancer. Single jobs use `run()`; deployed batches use
  `run_web_batch(batch_id)`, which reads inputs from `/results`, writes outputs
  to `/results`, and updates the `reuse-batches` Dict with progress.
- **`yt_fetch` (CPU function):** downloads one YouTube item into
  `/results/yt/{ingest_id}/` through the shared `youtube.py` adapter
  (`web/youtube.py` is a compatibility shim; yt-dlp is installed in the image),
  updating the `reuse-ingests` Dict. `POST /batch/{id}/ingest`
  moves a finished download into a batch slot.
- **Modal Dicts:** `reuse-jobs` (single jobs), `reuse-batches` (batch records
  and cancel flags), `reuse-ingests` (YouTube downloads).
- **Volume `reuse-results` (`/results`):** persistent result storage.

## Persistence on `/results`

Results survive web or GPU container restarts because both the files and the
records live outside the container:

| item | path on `/results` |
|---|---|
| single job result | `/results/{job_id}.{ext}` |
| batch input | `/results/batches/{batch_id}/in/{0001}{suffix}` |
| batch result | `/results/batches/{batch_id}/out/{0001}.{ext}` |
| YouTube staging | `/results/yt/{ingest_id}/{file}` |

The volume is committed after every upload, every finished batch file, every
finished YouTube download and at batch completion (with reload-and-retry on a
concurrent commit). `GET /jobs/{id}/result` and
`GET /batch/{id}/file/{i}/result` reload the volume before serving, so a fresh
web container sees results written by a GPU container. `GET /store` reports
the volume usage and `POST /store/clear` removes finished jobs/batches and
their files while keeping live work.

### Results library and TTL

`GET /results` lists past jobs and batches from the Modal Dicts with their
download links:

```json
{
  "jobs": [{"id": "...", "kind": "job", "status": "done", "created": 1766...,
            "filename": "clip.wav", "fmt": "flac", "size": 8456,
            "files": [{"name": "clip.wav", "size": 8456, "status": "done",
                       "fmt": "flac", "url": "/jobs/<id>/result"}],
            "download_url": "/jobs/<id>/result", "error": ""}],
  "batches": [{"id": "...", "kind": "batch", "status": "done", "created": 1766...,
               "filename": "batch ...", "fmt": "flac", "size": 16912,
               "files": [{"index": 0, "name": "a.wav", "size": 8456,
                          "status": "done", "fmt": "flac",
                          "url": "/batch/<id>/file/0/result"}],
               "download_url": "/batch/<id>/file/0/result",
               "done": 1, "failed": 0, "total": 1, "error": ""}],
  "ttl_hours": 24, "now": 1766...
}
```

`DELETE /results/{id}` deletes a job or batch by id (same effect as
`DELETE /jobs/{id}` / `DELETE /batch/{id}`) and returns
`{"deleted": true, "kind": "job"|"batch"}` (or `{"deleted": false}`). The
local console (`web/dev_server.py`) serves the same `GET /results` and
`DELETE /results/{id}` endpoints.

Finished results expire after `REUSE_RESULT_TTL_HOURS` (default `24`; set `0`
to disable expiry). Cleanup runs on every new job or batch, on
`POST /store/clear`, on `GET /results`, and in the GPU container's `run()`
before a job starts; it removes finished jobs, batches and YouTube downloads
(ingest records) older than the TTL along with their result files, batch
directories and `/results/yt/{ingest_id}` staging directories, plus
unreferenced files and stray directories at the root of `/results` older than
the TTL (`batches/` and `yt/` entries are swept individually, including
unreferenced entries under `/results/yt`). Live jobs, batches and downloads
are never removed. The existing 7-day `_gc()` pass remains as a backstop.

The console's history drawer uses `GET /results` when connected to the
deployed console (the page sees `mode: "deployed"` from `GET /modal/status`),
shows the server's jobs and batches with their status/size, opens a result
from its download link and deletes through `DELETE /results/{id}`. The local
dev server keeps the browser-local history (last 8 runs in `localStorage` +
IndexedDB) and merges synced CLI/server runs alongside it (those are labelled
`CLI` or `server` in the drawer and expire with `REUSE_RESULT_TTL_HOURS`).
Opening `/history` (or `/?runs=1`) redirects/opens the local console with the
runs drawer already open. A batch is one row in the Runs drawer (`3 files ·
first.wav`), not one row per file; older consoles' per-file batch rows are
grouped on load. Opening a batch row (local or server) restores the batch
workspace - the queue rows for every file, the batch strip with Download all,
and the same `‹ n / m ›` file switcher as an in-session batch - so each file's
result can be inspected. The console keeps the browser's own batch outputs in
IndexedDB (so an opened batch survives a server restart); CLI-synced entries
remain separate server rows labelled `CLI` (CLI mirroring is skipped under
pytest and when `REUSE_CONSOLE_SYNC=0`; the local web server spawns its own
CLI runs with that flag so a browser batch is never recorded twice).

### Ops hardening

All limits are configurable through environment variables on the deployed
`web` function (and the matching variables work on the local dev server):

| variable | default | effect |
|---|---|---|
| `REUSE_RATE_LIMIT_RPM` | `120` | token-bucket refill rate (requests/minute); `0` disables rate limiting (local dev server default is `0`) |
| `REUSE_RATE_LIMIT_BURST` | `40` | token-bucket capacity |
| `REUSE_MAX_FILE_MB` | `512` | per-file upload cap (`POST /enhance`, `POST /batch/{id}/upload`) |
| `REUSE_MAX_TOTAL_MB` | `1024` | total upload cap for one batch |
| `REUSE_MAX_STORE_MB` | `1024` | result-volume budget reported by `/store` and enforced before uploads |
| `REUSE_MAX_BATCH_FILES` | `500` | maximum files in one batch |
| `REUSE_CORS_ORIGINS` | empty | comma-separated cross-origin allowlist, or `*`; empty means same-origin only |
| `REUSE_TRUSTED_PROXY_HOPS` | `0` | trusted proxies appending `X-Forwarded-For`; `0` ignores XFF for rate limiting |
| `REUSE_ALLOW_LOOPBACK_CALLBACKS` | empty | allow loopback callback targets (local tests only; off by default) |
| `REUSE_UPLOAD_TIMEOUT_S` | `300` | overall timeout for reading an upload body |
| `REUSE_REQUEST_TIMEOUT_S` | `300` | per-request timeout for API handlers (`0` disables) |
| `REUSE_CALLBACK_TIMEOUT_S` | `5` | timeout for one webhook POST |
| `REUSE_CALLBACK_RETRY_S` | `0.5` | delay before the single webhook retry |

The local dev server (`web/dev_server.py`) keeps larger local budgets so a
full playlist can queue: `REUSE_MAX_TOTAL_MB`, `REUSE_MAX_STORE_MB` and
`REUSE_MAX_INGEST_MB` default to `16384` (16 GiB), `REUSE_MAX_INGEST_ITEMS`
defaults to `500`, and single-job payloads kept in memory are capped at 1 GiB.
YouTube downloads run at most 3 at a time (`YT_DOWNLOAD_CONCURRENCY`), and the
server accepts a 128-connection backlog so a 120-item playlist does not hit
connection refusals. The deployed `web` function keeps the 1024 MB defaults
above; set the same environment variables to lower the local budgets.

- **Rate limiting:** a thread-safe token bucket keyed by the authenticated
  token (or by client IP when the token is missing/wrong, so bad-token
  attempts are limited per IP). The client IP is the connection peer;
  `X-Forwarded-For` is ignored unless `REUSE_TRUSTED_PROXY_HOPS=N` is set, in
  which case the Nth entry from the right (the hop appended by the trusted
  proxy) is used. Exceeding the limit returns `429` with `Retry-After`,
  `X-RateLimit-Limit` and `X-RateLimit-Remaining` headers.
- **Upload caps:** oversized uploads return `413` with a JSON `detail` naming
  the configured MB limit; a full result volume returns `507`. Batch uploads,
  batch ingests and YouTube downloads are checked against both the per-batch
  total and the store budget, and the check-and-reserve is atomic within a
  container (one shared lock), so concurrent uploads in that container cannot
  overshoot the cap. Modal Dicts have no compare-and-set and the lock is
  per-container, so cross-container races are not strictly atomic; the
  deployed console is intended to run as a single web container.
- **State consistency:** record writes and deletes share one in-process lock,
  and deleting a job, batch or download leaves a `deleted:` tombstone so late
  writers (callback claim/finish, batch settle, download progress) cannot
  resurrect it. Tombstones are per-record and expire with the TTL; they do not
  provide cross-container compare-and-set.
- **CORS:** requests with an `Origin` that is neither same-origin nor in
  `REUSE_CORS_ORIGINS` are refused with `403` (CSRF/DNS-rebinding guard).
  Allowlisted origins get `Access-Control-Allow-Origin` (echoed),
  `Access-Control-Allow-Credentials: true`, `Vary: Origin` and a `204`
  preflight response for `OPTIONS`.
- **Timeouts:** upload bodies are read with an overall deadline (`408` on
  timeout), API handlers are bounded by `REUSE_REQUEST_TIMEOUT_S` (`504` on
  timeout), and webhook POSTs use `REUSE_CALLBACK_TIMEOUT_S`. The local dev
  server applies `REUSE_UPLOAD_TIMEOUT_S` to body reads (`408` on timeout) and
  `REUSE_REQUEST_TIMEOUT_S` as the per-connection socket timeout (`0`
  disables it).

### Webhooks (`callback_url`)

`POST /enhance` and `POST /batch` accept an optional `callback_url` query
parameter (alias `callback`). It must be an `http` or `https` URL without
credentials; anything else is rejected with `400`. The host is resolved and
must target a public address: loopback, private, link-local, multicast,
reserved, unspecified and IPv4-mapped IPv6 targets are rejected with `400`.
Redirects are not followed. Before every delivery attempt the host is
re-resolved and validated, and the connection is pinned to the validated IP
with the original `Host` header and TLS SNI, so DNS rebinding cannot redirect
the POST to an internal address. Local tests can opt in to loopback callbacks
with `REUSE_ALLOW_LOOPBACK_CALLBACKS=1`. When the job or batch reaches a terminal
state (`done`, `error` or `cancelled`), the server POSTs a JSON body once with
a bounded timeout and at most one retry:

```json
{
  "kind": "job",
  "id": "<job_id>",
  "status": "done",
  "result_url": "https://<endpoint>/jobs/<job_id>/result",
  "download_url": "https://<endpoint>/jobs/<job_id>/result",
  "size": 8456,
  "error": "",
  "fmt": "flac",
  "created": 1766...,
  "finished": 1766...,
  "files": [{"name": "clip.wav", "size": 8456, "status": "done",
             "fmt": "flac", "url": "https://<endpoint>/jobs/<job_id>/result"}]
}
```

Batch callbacks use `"kind": "batch"`, include `status_url`, `total`, `done`,
`failed`, `size` (sum of output sizes), `error` and a `files` list with each
file's index, name, status, size, format and result URL. `result_url` /
`download_url` is the first finished file's URL (empty when nothing
succeeded). The absolute URL is built from the request base URL at submission
time; the local dev server uses `http://<Host>`. Delivery state is recorded on
the job/batch record (`callback_sent`, `callback_ok`, `callback_status`,
`callback_error`, `callback_attempts`). `callback_sent` becomes true only after
a successful delivery; a failed delivery leaves it false so a later terminal
`GET` retries (concurrent terminal `GET`s claim the delivery so it is not sent
twice), and a terminal `GET` also triggers a pending callback as a fallback if
the container vanished before delivering. Cancelled jobs and batches report
`status: "cancelled"`.

```bash
curl -X POST "https://<endpoint>/enhance?filename=clip.wav&callback_url=https://example.com/hook" \
  -H "X-Reuse-Token: $REUSE_WEB_TOKEN" --data-binary @clip.wav
curl -X POST "https://<endpoint>/batch?filename=a.wav&filename=b.wav&callback_url=https://example.com/hook" \
  -H "X-Reuse-Token: $REUSE_WEB_TOKEN"
```

## Batch queue

The deployed console exposes the same batch API as the local console, so the
page's queue works unchanged from any device:

- `POST /batch?filename=&sr=&window=&hop=&amp=&mono=&start=&end=&gpu=&fmt=&callback_url=`
- `POST /batch/{id}/upload?index=N` (raw bytes)
- `POST /batch/{id}/ingest?index=N` (`{"ingest": "<id>"}`)
- `POST /batch/{id}/start` -> spawns one `Enhance.run_web_batch` call
- `GET /batch/{id}` -> stage, per-file status/progress, elapsed, audio, log
- `GET /batch/{id}/file/{i}/result` and `/source`
- `POST /batch/{id}/cancel`, `DELETE /batch/{id}`

One batch runs in one GPU container (one startup, warmed across files), with
per-file error isolation, a cancel flag checked between windows, and a
deadline scaled from the batch's audio. `fmt` supports `flac`, `wav`, `mp3`,
`m4a` and `mp4`.

## YouTube

`GET /youtube/status`, `POST /youtube/resolve`, `POST /youtube/download`,
`GET /youtube/download/{id}` (and `/source`) and `DELETE
/youtube/download/{id}` work server-side through the shared `youtube.py`
adapter and yt-dlp in the image. Audio downloads keep YouTube's native
compressed stream (m4a from yt-dlp and Blood; no WAV transcode, so a 10-minute
video is ~10 MB instead of ~115 MB). Downloads are staged on `/results` and
handed to a batch slot with `POST /batch/{id}/ingest`. The deployed image has
no Blood downloader and no `POST /youtube/setup` route; its
`GET /youtube/status` returns only `available`, `backend`, `version`, `hint`,
`mp4` and `download_available`, and resolve/download use yt-dlp only.

Locally, when yt-dlp is missing or YouTube answers with its "confirm you're
not a bot" check, resolve and download fall back automatically to the native
`blood-yt` downloader (no cookies, no password prompts). `GET /youtube/status`
reports `ready`, `blood_available`, `blood_path`, `setup_available`,
`setup_stage`, `setup_error` and `setup_command`; the YouTube panel offers a
one-click **Set up native YouTube downloader** button that calls
`POST /youtube/setup` (or run `reuse youtube-setup` from a repo checkout),
which installs the Blood toolchain into `~/.blood` if absent and builds
`~/.cache/reuse/blood-yt` with no sudo, keychain access or prompts. `blood/yt`
is not shipped in the wheel, so uvx/uv tool installs need a clone for this
step. A bot-check error response carries `needs_setup: true` when blood-yt is
not installed yet. The local-only cookies/browser-profile options
(`REUSE_YT_COOKIES`, `REUSE_YT_COOKIES_FROM_BROWSER`), the setup route and the
Blood downloader are not available in the deployed image; the deployed
console uses yt-dlp's default session.

## API summary

All routes except `/health` require the token. The deployed console serves the
single-file API (`POST /enhance` with optional `callback_url`, `GET /jobs/{id}`,
`GET /jobs/{id}/result`, `POST /jobs/{id}/cancel`, `DELETE /jobs/{id}`), the
batch API above, the yt-dlp YouTube routes above (`POST /youtube/setup` is
local-console only), `GET /store`, `POST /store/clear`,
`GET /results`, `DELETE /results/{id}`, `GET /modal/status` (reports
`mode: "deployed"` so the page hides the local Modal sign-in flow),
`GET /health` and `GET /` (the console page).

## Console UI

The console is one page (`web/index.html`, no build step) served unchanged by
`reuse web` and the deployed endpoint. Google Fonts supply the typography; a
bundled local radix-2 FFT implements the spectrogram, so the page also works
offline. It keeps light/dark themes, keyboard shortcuts and ARIA live regions,
and uses a shared motion system (`--dur-*` / `--ease-*` tokens) for
micro-interactions, panel/dialog/drawer entrances, queue row
enter/exit/reorder, progress shimmer and the A/B scope crossfade.
`prefers-reduced-motion: reduce` turns off all motion (including the
`::details-content` expand/collapse transition) while preserving the static
state cues (color, text, icons).

**Workspace and batch file switching.** The large drop target is only shown
on an empty session; once a file or queue exists it collapses to a compact
"add files · add from YouTube" row, and dropping files anywhere on the page
shows a drop overlay. Adding files or dropping them onto an active or paused
queue appends to the queue instead of replacing it; a finished batch starts
fresh. Parameters become available for queued YouTube items too. Clearing a
queue while a batch is running asks first, and clearing stops the run rather
than leaving it in flight invisibly. A single-file job keeps a real
single-result layout (no fake "Batch" strip); its row still gets a download
link from the saved result. **Auto-save finished files** lives below the
parameters with a Choose folder control and a clear note that it covers
single files, batches and YouTube downloads. Completed batch rows become
buttons that open that file's own input and enhanced output as a matched pair
in Monitor (receipt, Download, EQ and A/B all follow the selected file); the
Monitor header also has a `‹ n / m ›` file switcher. The Activity panel shows
a larger progress bar with a percent readout, a one-line detail of the
current file/step and the timestamped log tail; batch runs drive the meter
from overall batch progress (not just the current file) and keep the
per-file percentages in the log. The queue shows real per-file states
(queued, running, done, error) and the pause action waits for the file that
was running when it was pressed.

**Playback and EQ.** Switching Input/Enhanced while playing keeps the source
position and playback state, so the A/B comparison is audible immediately.
The EQ dialog has a Play/Pause control and a live Web Audio preview chain:
moving a fader or choosing a preset changes the sound while it plays. Apply
renders the result offline at the source sample rate (preserving playback
position), always rebuilding from the original enhanced output so repeated
applies do not stack or rename to `.eq.eq.wav`; Cancel (or Escape) restores
the committed gains.

**YouTube playlists.** The resolved playlist list focuses the first row so
Up/Down move the cursor, Enter toggles the focused entry, and Shift+Up/Down
extends the checked range from the anchor (walking back shrinks it again),
like a browser history multi-select. The panel has visible Back/Close
controls at every stage and collapses after adding to the queue. When the
list opens, the Session panel scrolls its Add / Cancel footer into view (the
Run dock stays pinned below it). After Add, **Enhance is greyed out** with a
"waiting for N YouTube downloads" note until every queued item has finished
resolving/downloading; it unlocks automatically. The queue estimate counts
all queued items (including ones still downloading), not only ready rows.

The topbar **Errors** button opens a persisted error-history panel (local
storage `reuseErrors`, newest first, last 200 kept) with timestamps, the
failure kind/action/item and message; **Copy all** copies the list as
`[YYYY-MM-DD HH:MM:SS] kind[/action] · item: message` lines and **Clear**
empties it. Failures from downloads, previews, batches, EQ and YouTube resolves
are recorded there instead of only flashing a toast; the panel and the runs
drawer close each other, and success messages no longer reuse the error
heading. Long WAV previews decode a bounded prefix (up to 120 s) for the
waveform/spectrogram; large compressed files decode at a reduced sample rate
(down to 8 kHz) to keep the waveform PCM under a 96 MB cap, while the
spectrogram uses its own full-rate decode (capped at 384 MB) so long files
keep the full 0-24 kHz axis (up to the decoded Nyquist), stereo waveforms
label the left/right lanes L and R, and files the browser cannot preview show
a clear preview-unavailable state while still recording the reason in the
error history. The cost estimate recomputes when the audio metadata loads, using the real duration instead of the compressed-size guess. Playlist
downloads run at most 3 at a time and stay in the queue across reloads.
**Enhance** unlocks automatically when pending downloads finish, and also
runs a loaded preview after its queue row was cleared. A history entry opens
its output even when the original input is no longer stored (Input is then
disabled instead of showing stale audio); batch history rows keep their files
and batch id so the source/result can be re-fetched while it remains on the
server or loaded from IndexedDB. The monitor **All** action zips stored runs (deduplicated names);
the batch strip's **Download all (this batch)** zips the current batch.

## Cost and verification

The `web` and `yt_fetch` functions are CPU-only; GPU spend happens only when a
job or batch runs on `Enhance` (L40S/H100, `max_containers=1`). This deployed
path is disabled by default (`REUSE_ALLOW_DEPLOY=1` is required); use `reuse
web` locally instead. Stop an existing deployment with `reuse deploy --stop`
when finished.

`tests/test_web_modal.py` covers token accept/reject, missing-token refusal,
cookie/query/header auth, single-job and batch result persistence paths,
batch upload/start/cancel/error isolation, YouTube resolve/download/ingest,
store clearing, volume commit retry, the results library and TTL cleanup,
rate limiting, configurable upload caps, CORS, request/upload timeouts,
webhook validation/delivery/retry (against a local HTTP server) and the
`reuse deploy --web` CLI flags using fakes (no Modal calls, no GPU spend).
`tests/test_dev_server.py` covers the same results/TTL/caps/CORS/rate-limit
and callback behavior on the local server plus the history drawer's
server-history mode under node.

### Real deploy check (Dec 2026, historical; deployment is now disabled by default)

Deployed with `reuse deploy --web --token ...` (first deploy 37.7 s including
the new yt-dlp image layer; a redeploy of the same image 4.6 s), verified and
stopped with `reuse deploy --stop`:

- Unauthenticated `GET /` and `GET /jobs/x` -> `401`; wrong token -> `401`;
  `GET /health` -> `200 {"ok": true, "service": "reuse-web", "auth_required": true}`;
  authenticated `GET /` -> `200` (the 209 KB console page);
  `GET /youtube/status` -> `200` with yt-dlp `2026.12.12` available;
  `GET /store` -> `200`.
- A 1 s mono 16 kHz WAV single job (`POST /enhance?fmt=flac&gpu=L40S&sr=16000&mono=true`)
  finished in 1.5 s container elapsed (12.5 s wall including cold start) and
  returned an 8,456-byte FLAC (`fLaC` magic).
- The same file as a one-file batch (`POST /batch`, upload, start) finished in
  1.4 s container elapsed (7.0 s wall, warm container) and returned an
  8,456-byte FLAC.
- After a redeploy (new app id, fresh web container), the old job and batch
  records and their `/results` files were still served (`GET /jobs/{id}`,
  `GET /jobs/{id}/result`, `GET /batch/{id}` all `200`), confirming persistence
  across container restarts.
- `modal app list` showed both deployments `stopped`; `modal billing report
  --for today -r h --json` reported **$0.01889847** for the deploy-check app
  plus **$0.00005151** for the CPU-only redeploy verification (total
  **$0.01894998**, within the $0.03 budget).
