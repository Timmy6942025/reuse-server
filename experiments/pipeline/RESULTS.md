# REUS-69 — End-to-end pipeline efficiency: results and recommendation

Date: 2026-12-25. Baseline: `main` e186a4c1. Candidate prototype: `candidate.patch`
(applied in a scratch worktree, commit 09582fce). All Modal runs were ephemeral
L40S jobs; nothing was deployed.

## TL;DR

Two quality-neutral changes cut the real CLI wall time and end-to-end cost of a
10-minute file:

1. **Lossless local upload compression.** PCM WAV/AIFF (16/24-bit) and video
   audio tracks are transcoded locally to FLAC before upload; already-compressed
   inputs and MP4-muxing inputs are sent as-is. 600 s mono WAV 57.6 MB → 20.45 MB
   (2.8x); 600 s stereo WAV 115.2 MB → 40.9 MB (2.8x). Decoded PCM is
   bit-identical (md5 `cc7f72c90c864087c9ee8151774f6872` for both the WAV and the
   local FLAC, 115,200,000 bytes).
2. **Stream the result while the GPU pass is still running.** OLA regions are
   finalized as soon as no future window can touch them, fed to a streaming
   ffmpeg encoder, and the growing output file is tailed so chunks reach the
   client during the GPU pass. The final FLAC/WAV header (total samples, MD5,
   RIFF sizes) is patched by the client from the `done` event. Same-container
   output is **byte-identical** to production (`stream_vs_prod` max abs diff
   0.0, SI-SDR 178.33 dB, both 53,618,222 bytes).

Measured end-to-end CLI (600 s mono 48 kHz, 30 s window / hop 15 s, bf16, FLAC
output, `reuse enhance ... --sr 48000 --window 30 --hop 15 --amp bf16 --mono --json`):

| run | wall | RTF | cost (10-min file) | $/audio-min | $/audio-hour |
|---|---|---|---|---|---|
| production baseline (REUS-60, 00:22 UTC) | 69.0 s | 0.115 | $0.0400 | $0.00400 | $0.240 |
| production, this A/B (two runs) | 70.5 s / 84.0 s | 0.118 / 0.140 | $0.0409 / $0.0487 | $0.00409 / $0.00487 | $0.245 / $0.292 |
| **candidate (two runs)** | **54.3 s / 56.1 s** | **0.091 / 0.094** | **$0.0315 / $0.0325** | **$0.00315 / $0.00325** | **$0.189 / $0.195** |

Saving: **14.4 s (20.4%)** vs the best production run, **22.1 s (28.5%)** vs the
production mean; **20–33% lower end-to-end cost**. The GPU pass itself is
unchanged (isolated GPU-only RTF 0.062, $0.124/audio-hour, $0.0021/audio-min,
$0.021 per 10-min file). Production's two runs differed by 13.5 s from Modal
scheduling/network variance; the candidate's two runs differed by 1.8 s.

Default stereo 10-minute file (600 s stereo 48 kHz, 30 s window / hop 15 s,
bf16, FLAC output): production 120.8 s / $0.0701; candidate 110.7 s / $0.0643
and 112.7 s / $0.0654 (mean 111.7 s / $0.0649) → **9.1 s (7.5%) faster; 7.4%
cheaper**; outputs **byte-identical** (107,210,054 bytes, SI-SDR 181.34 dB,
max abs diff 0.0). Same-container stereo A/B: production 75.855 s (decode
1.04, GPU 73.36, encode 1.37) vs streaming 75.336 s (decode 1.00, GPU 73.72,
tail 0.039; 52 chunks, first at 4.589 s, last at 75.334 s) — the streaming
encoder does not slow the GPU pass. The single-run stereo CLI saving is smaller
than the component expectation (upload 115.2 → 40.9 MB saves ~12 s in the
upload probe: call→entry 21.45 s vs 9.4 s; transfer ~107 MB ≈ 11 s overlapped;
minus 2.3 s local FLAC encode) because Modal scheduling/network variance is
large (the mono upload probe's 20.45 MB call→entry was 37.56 s on a slow
scheduling run vs ~6–7 s expected). Judge the stereo change on the
container-side A/B and the upload probe; the mono A/B has two runs each.

Quality on the 8-clip held-out suite (REUS-71 `eval_compare.py`, production vs
candidate, same clips/settings): **objective parity `pass`**, no metric
regressed beyond tolerance against clean ground truth or fp32 reference;
worst-case deltas vs fp32: SI-SDR −0.020 dB (`en-clipped`), LSD +0.001 dB
(`en-clipped`), PESQ 0.000, STOI −0.0000, max_abs 0.000; vs production output:
SI-SDR mean 88.9 dB / worst 66.6 dB (`en-clipped`). Listening samples are saved
for human sign-off (pending).

Recommendation: integrate both changes (see `candidate.patch` and integration
notes below) in an integration PR, with the batch `gpu_s` accounting fix and
the tests listed below.

## What every quality metric compares against

- **Input compression**: decoded PCM of the original WAV vs decoded PCM of the
  local FLAC, md5 identical (`cc7f72c9…`, 115,200,000 bytes for the 600 s mono
  clip). Lossless for 16/24-bit PCM and for the decoded audio track of video
  containers; float/32-bit PCM and already-compressed inputs are sent raw.
- **Streaming output (same container)**: candidate output vs production output
  from the same container/GPU state: byte-identical (max abs diff 0.0,
  SI-SDR 178.33 dB). Both bf16 outputs vs the fp32 reference output: SI-SDR
  45.32 dB, max abs diff 0.0057 (identical for both).
- **Streaming output (separate containers, real CLI)**: candidate vs production
  decoded PCM: SI-SDR 48.29 dB, max abs 0.0050 — the same as production run-to-run
  (prod1 vs prod2: SI-SDR 48.29 dB, max abs 0.0050), i.e. GPU run-to-run
  nondeterminism (cuDNN benchmark/bf16), not the candidate.
- **8-clip suite** (`handoffs/pipeline-efficiency/eval-report.md`): every table
  names its reference — `clean` = clean ground-truth speech, `fp32` = fp32
  reference output, `production` = current production output. The 40 dB SI-SDR
  guardrail against fp32 is a floor, **not** proof of parity; the worst
  candidate clip is 40.21 dB (`it-reverb`), and the full metric set (SI-SDR,
  LSD, STOI, PESQ, HF energy, SNR, max abs) plus listening is the parity
  evidence.
- **Listening**: production vs candidate WAVs for all 8 clips are in
  `handoffs/pipeline-efficiency/listening/` (`index.html` A/B player, `notes.md`
  protocol, `notes.json` template). Human listening is **pending**; the
  objective evidence shows the candidate output is the same model output
  (byte-identical in the same container, lossless input).

## Where the 69 s went (600 s mono, production)

From `probe_modal.py`, `probe_ab.py` and `probe_startup.py` (L40S, ephemeral):

| phase | measured |
|---|---|
| client `app.run()` | 2.9–4.0 s |
| upload 57.6 MB WAV | ~10.6 s (5.45 MB/s; 20.45 MB FLAC ~3.4 s at 5.94 MB/s); stereo 115.2 MB vs 40.9 MB FLAC: call→entry 21.45 s vs 9.4 s in `probe_upload.py` (includes container boot/scheduling) |
| container boot/scheduling + imports | ~2.3–6 s + 1.8 s (`torch` 1.6–1.9 s, `mamba_ssm` 1.0 s) |
| model load (`CudaEnhancer`) | 2.6–2.8 s (build/load/to_cuda ~0.4 s, Mamba block construction ~1.3 s, extensions 0.05 s) |
| warmup (1 s zero input) | 1.1 s (first call: CUDA context init 1.18 s; 1 s compute 0.17 s) |
| decode | 0.35–0.5 s |
| GPU pass (OLA, 41 windows) | 37.3–40.0 s (steady-state 0.907 s/window) |
| peak check | 0.1 s |
| FLAC encode | 0.77–2.6 s (container-side; 0.77 s in the same-container A/B) |
| result transfer 53.6 MB | 5.2–5.5 s (~9.8 MB/s) |

The candidate removes the upload cost (57.6 → 20.45 MB, minus 0.51 s local FLAC
encode) and overlaps encode + transfer with the GPU pass (container-side
post-GPU tail 0.10 s vs 0.77 s encode + ~5.5 s transfer). Startup, model load
and the GPU pass are unchanged.

## Candidate design (see `candidate.patch`)

- `cli.py`
  - `_upload_payload(path, out_ext)`: local lossless FLAC transcode for PCM
    inputs (codecs `pcm_s16le/be`, `pcm_s24le/be`, `pcm_u8`, `pcm_s8`, bits ≤ 24,
    ≤ 8 channels) and video containers when `out_ext != "mp4"`; files < 1 MB,
    already-compressed audio, float/32-bit PCM and MP4-muxing inputs are sent
    raw. Tags preserved with `-map_metadata 0`.
  - `_accepts_stream(fn)` (same pattern as `_accepts_cancel`) so an older
    deployed app without `stream=` falls back to the existing protocol.
  - Single-file `consume`: patches the part file's first bytes from the `done`
    event's `header`; a `restart` event is followed by chunk index 0, which
    truncates the part file.
  - `_consume_stream` (parallel) and `stream_group` (batch): handle `total=0`
    streaming chunks, `restart` (reset indices/expected), `done` with `chunks`
    and `header` (patch part file, finish when complete). Non-streaming chunks
    with a known `total` still work unchanged.
  - Batch serial/parallel/retry paths use `_upload_payload` and pass
    `stream=True` when accepted.
- `pipeline.py`
  - `process_audio_stream(...)`: same decode/plan/OLA math as `process_audio`;
    window-major across channels so multi-channel outputs can be finalized and
    interleaved progressively. Finalizes `[finalized, next_window.start)` after
    each window, divides by the shared window sum, checks peak, writes float32
    to the encoder. Falls back to `process_audio` + chunked file emission for
    non-flac/wav outputs, resampling (`out_rate != sr`), dual mono and tagged
    sources.
  - `_StreamEncoder`: ffmpeg `-f f32le -i pipe:0 -c:a flac|pcm_f32le out`; a
    reader thread tails the growing file and emits `("chunk", i, 0, data)`
    tuples (2 MB chunks). On overshoot (> 1.0) the encoder is aborted, the GPU
    pass finishes, `_limit_peak` + full encode runs, a `restart` event is
    emitted, and the file is emitted with a known total.
  - `_emit_file_chunks`: fallback chunk emission with a known total.
- `modal_app.py`
  - `Enhance.run_stream(..., stream: bool = False)`: when `stream=True`, runs
    `process_audio_stream` with a `chunk_sink` that puts chunk tuples on the
    event queue; the `done` event carries `chunks`, `size`, `restarted` and the
    base64 first 4096 bytes of the final file (`header`). Default `stream=False`
    keeps the existing behavior and tests.
  - `Enhance.run_batch(..., stream: bool = False)` / `_batch_events(...,
    stream=False)`: same per file, chunk tuples `("chunk", name, i, 0, data)`,
    `done` event with `chunks`/`header`/`restarted`.

## Verification

- Local byte-identity (`test_streaming_local.py`, `test_candidate_stream.py`):
  mono, stereo, overshoot fallback, single window, dual mono, tagged/fallback,
  WAV output, MP3 fallback, sample-rate mismatch, `--mono` on stereo — all
  candidate outputs byte-identical to `process_audio`.
- Same-container real-GPU A/B (`probe_ab.py`, 600 s mono FLAC input):
  production 38.533 s (decode 0.084, GPU 37.31, encode 0.765) vs streaming
  37.361 s (decode 0.110, GPU 36.74, tail 0.101; chunks first at 2.926 s, last
  at 37.288 s); outputs byte-identical; both vs fp32 45.32 dB.
- Real CLI A/B (`run_cli_ab.sh`, `run_stereo_ab.sh`): numbers in the TL;DR.
- 8-clip suite (`eval_compare.py --run`): objective parity `pass`; full report
  and listening samples in `handoffs/pipeline-efficiency/`.
- Candidate worktree full test suite: **827 passed, 27 skipped** (baseline
  826+ passed, 21 skipped). Two existing batch tests needed the 1 MB compression
  threshold to keep their small fake WAVs raw; with that threshold they pass
  unchanged. New tests for the streaming protocol are in
  `test_candidate_stream.py` / `test_candidate_batch.py`.

## Rejected / not worth it

- **Queue upload overlap**: `modal.Queue` items are capped at 1 MiB; 39 × 512 KiB
  puts of the 20.45 MB FLAC took 17.92 s (~1.1 MB/s), slower than the 3.4 s
  function-argument upload. Rejected.
- **Volume upload overlap**: `results.batch_upload()` from a background thread
  stalled in the probe (container polled 120 s without seeing the file).
  Rejected.
- **16-bit FLAC output**: 25.5 MB vs 53.6 MB (2.1x smaller) and same encode
  time, but changes the output bit depth from 24-bit to 16-bit; not needed once
  transfer is overlapped; rejected to keep quality parity.
- **FLAC `-compression_level 8`**: 53.21 MB vs 53.59 MB (0.7% smaller), slower
  encode; not worth it. Level 0: 56.6 MB (larger, slower transfer).
- **zstd/gzip on WAV**: 48.6 MB (zstd -3) / 48.4 MB (gzip -6) vs 20.45 MB FLAC;
  zstd -9's 7.0 MB is an artifact of the 20× tiled test clip. Rejected.
- **Warmup length**: 0.25 s warmup 1.18 s (CUDA context init) vs 1 s warmup
  0.17 s after context; changing the warmup length saves ~0.02 s. Not worth it.
- **Startup**: `app.run()` (3–4 s), container boot (2–6 s), `torch`/`mamba_ssm`
  imports (2.6–2.9 s), model load (2.6–2.8 s) and CUDA context init (1.2 s) are
  fixed for ephemeral runs. A possible future ~0.5–1 s win is constructing the
  16 `mamba_ssm.Mamba` blocks on the meta device and loading weights directly
  (currently random-init on CPU then overwritten); not pursued here.

## Integration notes

- Apply `candidate.patch` to e186a4c1 (touches `cli.py`, `pipeline.py`,
  `modal_app.py`). Keep `stream=False` defaults and the `_accepts_stream`
  fallback for deployed apps.
- **Batch `gpu_s` accounting**: production's `done` event `gpu_s` includes the
  encode; streaming's `gpu_s` is file wall time and excludes the overlapped
  encode. The 8-clip eval report's `gpu_seconds` (7.10 vs 5.70 s) reflects this,
  not a faster GPU pass. Record the GPU-pass end (e.g. from the enhancing 100%
  event) or add `gpu_pass_s` so batch summaries/estimates stay comparable.
- The stereo streaming wall saving (10.1 s, 8.4%) is smaller than mono
  (14.4–22.1 s, 20–28%); see `ab_stereo_results.json` for the container-side
  split. If the encoder competes with the OLA loop on 2 vCPU, consider encoding
  after the GPU pass for multi-channel or a lower compression level (quality is
  unaffected by FLAC compression level; output bytes would differ).
- `_upload_payload` threshold is 1 MB; keep it so small files/tests stay raw.
- Tests to add in the integration PR: `_upload_payload` (lossless md5, tags,
  video extraction, MP4 raw, float/32-bit raw, threshold), `_accepts_stream`,
  `_consume_stream` restart/done/header, `stream_group` restart/done/header,
  `process_audio_stream` byte-identity (mono/stereo/overshoot/fallbacks),
  `run_stream(stream=True)` and `_batch_events(stream=True)` protocol.
