# AGENTS.md

## Local-only: never deploy reuse-server

reuse-server is meant to run on the user's own machine. It is
**never meant to be deployed** - not as a Modal app, not as a public web
endpoint.

- **Never run `reuse deploy` or `modal deploy`.** `reuse deploy` is disabled by
  default and refuses with an error unless `REUSE_ALLOW_DEPLOY=1` is set
  explicitly; `modal_app.py` blocks `modal deploy` the same way. Do not set
  `REUSE_ALLOW_DEPLOY=1` unless the user explicitly asks to deploy.
- **Never create a public web endpoint.** The supported console is `reuse web`
  (`web/dev_server.py`), which binds `127.0.0.1` only and needs no token. Do not
  use `reuse deploy --web` / `--token` or expose the console publicly.
- **GPU jobs are ephemeral.** `reuse enhance` (and `modal run modal_app.py ...`)
  runs on Modal GPUs and stops when the command exits. That is the only GPU
  path. Do not keep a deployed app running.
- **`reuse deploy --stop` is allowed.** Stopping an existing deployment is
  harmless and reduces spend.
- **`--deployed` / `REUSE_DEPLOYED=1` is a read path only.** It runs against a
  deployed app if one already exists and falls back to ephemeral `modal run`
  when nothing is deployed. It never deploys anything.

When in doubt, use `reuse web` locally and ephemeral `reuse enhance` for GPU
work. If a task seems to require deploying, stop and ask the user.

## Repo checks

Before opening a PR, run:

```bash
python scripts/check_docs.py
python scripts/check_attribution.py --range origin/main..HEAD
python -m pytest -q
```

Commits must not carry agent/AI attribution or `Co-Authored-By` trailers.
