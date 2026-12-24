# Deployed web console (Modal)

`reuse web` runs the console locally on `127.0.0.1`. `reuse deploy --web`
deploys the same `web/index.html` console as a Modal web endpoint so the batch
queue, single-file jobs and server-side YouTube downloads are usable from any
device. The local console is unchanged.

## Deploy and stop

```bash
reuse deploy --web --token "$(openssl rand -hex 24)"   # deploy GPU snapshot + console
REUSE_WEB_TOKEN=... reuse deploy --web                 # token from the environment
reuse deploy --stop                                    # stop the app (GPU + console)
```

`reuse deploy --web` requires a token: pass `--token TOKEN` or set
`REUSE_WEB_TOKEN`. It passes the token to `modal deploy` as an inline Modal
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
their files while keeping live work. Single-job files older than 7 days are
expired by the existing `_gc()` pass.

## Batch queue

The deployed console exposes the same batch API as the local console, so the
page's queue works unchanged from any device:

- `POST /batch?filename=&sr=&window=&hop=&amp=&mono=&start=&end=&gpu=&fmt=`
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
`GET /youtube/download/{id}` (and `/source`) and `DELETE /youtube/download/{id}`
work server-side through the shared `youtube.py` adapter and yt-dlp in the
image. Downloads
are staged on `/results` and handed to a batch slot with
`POST /batch/{id}/ingest`. The local-only cookies/browser-profile options
(`REUSE_YT_COOKIES`, `REUSE_YT_COOKIES_FROM_BROWSER`) and the Blood prototype
are not available in the deployed image; the deployed console uses yt-dlp's
default session.

## API summary

All routes except `/health` require the token. The deployed console serves the
single-file API (`POST /enhance`, `GET /jobs/{id}`, `GET /jobs/{id}/result`,
`POST /jobs/{id}/cancel`, `DELETE /jobs/{id}`), the batch API above, the
YouTube API above, `GET /store`, `POST /store/clear`, `GET /modal/status`
(reports `mode: "deployed"` so the page hides the local Modal sign-in flow),
`GET /health` and `GET /` (the console page).

## Console UI

The console is one self-contained page (`web/index.html`, no build step or
external JS libraries) served unchanged by `reuse web` and the deployed
endpoint. It keeps light/dark themes, keyboard shortcuts and ARIA live
regions, and uses a shared motion system (`--dur-*` / `--ease-*` tokens) for
micro-interactions, panel/dialog/drawer entrances, queue row
enter/exit/reorder, progress shimmer and the A/B scope crossfade.
`prefers-reduced-motion: reduce` turns off all motion while preserving the
static state cues (color, text, icons).

## Cost and verification

The `web` and `yt_fetch` functions are CPU-only; GPU spend happens only when a
job or batch runs on `Enhance` (L40S/H100, `max_containers=1`). Stop the app
with `reuse deploy --stop` when finished.

`tests/test_web_modal.py` covers token accept/reject, missing-token refusal,
cookie/query/header auth, single-job and batch result persistence paths,
batch upload/start/cancel/error isolation, YouTube resolve/download/ingest,
store clearing, volume commit retry and the `reuse deploy --web` CLI flags
using fakes (no Modal calls, no GPU spend).

### Real deploy check (Dec 2026)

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
