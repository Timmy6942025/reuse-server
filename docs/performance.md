# Server GPU deployment (Modal)

> **reuse-server is local-only and never meant to be deployed.** Ephemeral
> `modal run` (`reuse enhance`) is the only GPU path; `reuse web` is the local
> console (binds `127.0.0.1` only). `reuse deploy` and `modal deploy` are
> disabled unless `REUSE_ALLOW_DEPLOY=1` is set explicitly; never expose a
> public web endpoint. The deployed snapshot/console sections below are
> historical and optional; do not deploy.

Run the same RE-USE pipeline on rented NVIDIA GPUs with NVIDIA's fused
`mamba_ssm` kernel. Local side: send the compressed audio; GPU side: decode,
run the model, encode (the bundled `reuse_core` engine handles decode/encode).

```bash
modal run modal_app.py --input in.wav --output out.wav                  # L40S, 48 kHz, stereo, bf16
modal run modal_app.py --input in.wav --output out.wav --sr 0           # adaptive rate (cheaper)
modal run modal_app.py --input in.wav --output out.wav --amp bf16 --window 30 --hop 30
```

## Modal pricing (Dec 2026)

| resource | price |
|---|---|
| T4 | $0.54 / hr |
| L4 | $0.74 / hr |
| A10 | $0.99 / hr |
| L40S | $1.99 / hr |
| A100 40 GB | $2.19 / hr |
| A100 80 GB | $2.69 / hr |
| H100 SXM5 | $4.29 / hr |
| H200 | $4.99 / hr |
| B200 / B300 | $7.49 / $8.99 / hr |
| CPU | $0.047 / core / hr |
| RAM | $0.008 / GiB / hr |

Starter plan includes **$30/month free credits** (Team: $100).

## Measured on this project (48 kHz)

**Hardware: NVIDIA L40S (SM89).** Every headline number below uses the
sm_89-only custom kernels (patched selective-scan, fused LayerNorm+residual /
`mamba_pre` / `mamba_post`, fused conv-stack) when the `.so` files are present;
other GPUs fall back to the stock path - see
[Hardware portability](#hardware-portability).

**GPU-only / per-window (isolated model work):** one 30 s / 48 kHz bf16 window
takes **0.706 s** on current main (`17ad3df5`, L40S SM89; fresh-container
median 0.7059 s through the shipped bf16 path, `scan_proj` active — #100
measured 0.7932 -> 0.7104 s fresh-process A/B = 1.117x and #96 0.8414 ->
0.8024 s; the 2026-12-25 `e186a4c1` baseline was 0.907 s). GPU-only RTF for
the 600 s mono file at the default context-padded windowing is **0.033**
(19.8 s GPU pass; **0.096** stereo at 50 % overlap, `RTF_48K`).

**Current main end-to-end (`17ad3df5`, real CLI, `--sr 48000 --amp bf16
--out-ext flac`, default context-padded 30/22/4 windowing, 2 runs each):**
600 s mono 48 kHz WAV (57.6 MB): wall **39.23 / 36.01 s** (mean 37.62 s, RTF
0.063), GPU pass 19.8 / 19.7 s, cost **$0.0225 / $0.0208** (mean $0.0217,
$0.130/audio-hour end-to-end), FLAC output 53.66 MB. 600 s stereo 48 kHz WAV
(115.2 MB): wall **63.24 / 63.60 s** (mean 63.42 s, RTF 0.106), GPU pass
39.6 / 39.4 s, cost **$0.0366 / $0.0368** (mean $0.0367, $0.220/audio-hour),
FLAC output 104.97 MB. That is 5.7 s faster mono and 0.6 s faster stereo than
the Dec 25 REUS-78 default (43.3 s / $0.0242 mono, 64.05 s / $0.0344 stereo),
with the GPU pass 5.3 s (21 %) shorter mono and 6.0 s (13 %) shorter stereo;
the non-GPU wall (startup, decode, upload/transfer) now dominates mono.

**Fused post-scan kernel (REUS-76, `mamba_post` in `reuse_fused_ln.so`, L40S
SM89):** one kernel per Mamba block replaces `out_proj` (both branches) +
branch residual adds + concat + `output_proj` + LayerNorm + residual + layout
transpose/pad/flip (the old glue was 7.12 ms/block = 213 ms per 30 s window;
`mamba_post` measures 2.05 ms/call = 120.7 ms/window). On the 30 s / 48 kHz
probe (`speech30.wav`, shipped config): same-container interleaved A/B
**0.8863 -> 0.8284 s (1.070x)**; fresh-process A/B (2 runs each) base mean
0.8891 s (0.8874 / 0.8909) vs candidate mean **0.8286 s (0.8229 / 0.8344) =
1.073x (-60.5 ms)**; a second fresh-process profile run 0.886 -> 0.8141 s
(-72 ms, 1.088x). Part of the ~90 ms glue saving is eaten by `mamba_pre`
address sensitivity: the candidate holds 4 live ~378 MB buffers vs 3, and
`mamba_pre` is ~+21 ms slower (302 -> 323 ms/window). **Quality: bit-identical
to production** - real-recording suite (20 clips) candidate vs production
max abs diff 0.0 on every clip, worst-clip SI-SDR 42.69 dB vs the fp32
reference (production 42.69, gate PASS), worst LSD 0.26; 9-condition
clean-GT suite (`eval_compare.py --run --control`) candidate vs production
max abs 0.000 on all 9 clips, all metric deltas 0.000, measured container
noise floor 0.0000; 600 s mono/stereo CLI outputs byte-identical (FLAC md5
equal, max abs 0.0). **600 s e2e (real CLI, default context-padded, `--sr
48000 --amp bf16 --out-ext flac`, 2 runs each, main `83ad7e63` vs candidate):**
mono GPU pass 23.4 / 23.4 s (mean 23.4) -> 22.9 / 21.9 s (mean 22.4, **-1.0 s,
-4.3%**; `gpu_only` 22.65 -> 21.65 s); stereo GPU pass 45.7 / 46.6 s (mean
46.15) -> 43.4 / 43.1 s (mean 43.25, **-2.9 s, -6.3%**; `gpu_only` 44.85 ->
41.95 s), stereo wall 70.3 -> 64.05 s mean and cost $0.0378 -> $0.0344
(-9.0%); mono wall is startup-dominated (44.5 / 52.2 s base vs 42.4 / 88.2 s
candidate, one container-startup outlier). 9-condition suite isolated GPU
31.50 -> 28.90 s (1.09x), GPU-only RTF 0.0583 -> 0.0535, s per 30 s window
1.750 -> 1.606 s. `REUSE_MAMBA_POST=0` disables it; the new `.so` with
`REUSE_MAMBA_POST=0` is bit-identical to the previous `.so` (max abs 0.0).

**Context-padded default (REUS-74, integrated `process_audio`, L40S SM89):**
the 600 s mono 48 kHz file runs 24 windows (720 s of model input, 1.154
passes) in **21.5 / 20.5 s** of enhancer time (two runs; in-container wall
23.4 / 22.5 s, peak 6.8 GB) vs 41 windows (1200 s input) in **35.9 / 35.9 s**
for Hann 30/15 (wall 37.5 / 37.4 s, peak 8.6 GB). The 600 s stereo 48 kHz
file runs 48 windows (1440 s input) in **43.1 / 43.1 s** (wall 47.4 / 47.4 s,
peak 6.8 GB). GPU-only RTF (enhancer time / audio time): **0.036 mono /
0.072 stereo** for context chunks vs 0.060 mono for Hann 30/15.

**Balanced context edges (REUS-78, real CLI on the branch):** the 600 s mono
48 kHz WAV with the default flags (`--sr 48000`, no `--hop`: 30 s window, 4 s
context each side, 8 s crossfade, 22 s hop, 27 windows) measures **43.3 s
mean (43.7 / 42.8 s), RTF 0.072, $0.0242** per 10-min file
($0.145/audio-hour end-to-end), GPU pass 25.1 s mean (`gpu_only_seconds`
25.2 / 25.0 s; GPU-only RTF 0.042) - within noise of the REUS-74 2 s-context
default (44.6 s / $0.0232, GPU pass 23.4 s; +1.7 s / +7 % GPU pass for 27 vs
24 windows) and still 34 % below Hann 30/15's 41 windows.

**End-to-end (real CLI wall time and cost):** 10-minute file (600 s mono
48 kHz 16-bit WAV, 20× tiled 30 s speech clip, 57.6 MB), L40S (SM89), bf16,
FLAC output, ephemeral `modal run`. With an explicit `--hop 15` (Hann 30/15,
25 % overlap), production on current main `bc0351d1` measures **77.0 s wall
(RTF 0.128), $0.0447** per 10-min file ($0.268/audio-hour end-to-end, 1.05
CPU/RAM factor included). With the pipeline-efficiency integration (lossless
local upload compression + streaming the result during the GPU pass, below)
the same file measures **57.4 s mean (58.1 / 56.7 s), RTF 0.096, $0.0333** per
10-min file ($0.200/audio-hour end-to-end) - **19.6 s (25.5%) faster and
25.5% cheaper** than production on current main; against the REUS-69
production baseline (69.0 s / $0.0400 / $0.240 per audio-hour; A/B runs
70.5 / 84.0 s) the integrated mean is 11.6 s (16.8%) faster. The GPU pass is
38.6 s of the integrated wall (`gpu_pass_s` 38.5 / 38.7 s; GPU-only RTF
0.064, the documented 0.062 / 37.4 s unchanged within noise). The rest is
ephemeral `modal run` startup + the 20.45 MB FLAC upload (57.6 MB WAV
transcoded locally in 0.47 s; decoded PCM md5 identical), decode (~0.4 s),
and the overlapped FLAC encode + 53.6 MB result transfer (chunks start
arriving ~3.2 s into the pass; post-GPU tail ~0.04 s in the same-container
A/B).

**Context-padded default (REUS-74, real CLI on current main `510931a1`):**
the same 600 s mono 48 kHz WAV with the default flags (`--sr 48000`, no
`--hop`: 30 s window, 2 s context each side, 4 s crossfade, 26 s hop) measures
**44.6 s mean (48.1 / 41.2 s), RTF 0.074, $0.0232** per 10-min file
($0.140/audio-hour end-to-end) - **11.5 s (20.5%) faster and 25.6% cheaper**
than the same branch's explicit `--hop 15` run (**56.1 s mean (57.3 / 55.0 s),
RTF 0.094, $0.0312** per 10-min file, $0.188/audio-hour; REUS-73 measured
57.4 s / $0.0333). The GPU pass is 23.4 s mean (`gpu_pass_s` 23.2 / 23.6 s;
GPU-only RTF 0.039) vs 37.0 s mean for Hann 30/15 (`gpu_pass_s` 37.9 / 36.2 s;
GPU-only RTF 0.062). The rest is startup + the 20.45 MB FLAC upload + decode +
the overlapped FLAC encode/transfer.

**Non-GPU wall overhead (REUS-77, this branch):** the same 600 s mono and
stereo 48 kHz WAVs in batch mode (`--out-dir`, `--sr 48000 --amp bf16`, FLAC,
L40S SM89, ephemeral `modal run`), 4 interleaved runs each on main `60b5384a`
vs the REUS-77 commit `526d8356` (measured before REUS-78 changed the default
context to 4 s; the changes apply to both defaults): mono **44.63 s mean → 44.31 s** (median 45.72 → 44.35 s, RTF
0.074 → 0.074, $0.0239 → $0.0242), stereo **70.13 s mean → 66.19 s** (median
69.81 → 66.00 s, RTF 0.117 → 0.110, $0.0380 → $0.0364); combined mean
57.38 → 55.25 s (-2.1 s, -3.7%). Modal's upload + scheduling + container boot
varies by ±5-8 s run to run (mono pre-server overhead 16.5-27.7 s), which
swamps the ~1-3 s the change saves on a single run, so the mono wall mean is
flat within noise; the server-side elapsed time (`gpu_seconds`, which excludes
that variance) is consistently lower: mono **23.25 → 22.23 s** (-1.0 s,
-4.4%), stereo **46.52 → 44.08 s** (-2.4 s, -5.2%), with non-overlapping run
ranges (mono base 22.9-23.4 vs 22.1-22.4 s; stereo 45.7-46.9 vs 43.6-44.6 s).
The same-container A/B (no Modal variance) measures the in-container pass
22.97 → 22.32 s mono (-0.65 s) and 46.54 → 45.44 s stereo (-1.10 s), and the
CLI outputs are byte-identical (mono sha256 `c7f0627f…`, 53,680,479 bytes;
stereo `28b08e43…`, 92,144,619 bytes; same-container max abs diff 0.0).

**Default stereo 10-minute file** (600 s stereo 48 kHz 16-bit WAV, 115.2 MB,
bf16, FLAC, L40S SM89, ephemeral): with an explicit `--hop 15` (Hann 30/15),
production on current main `bc0351d1` **119.6 s (RTF 0.199), $0.0694** per
10-min file ($0.416/audio-hour); the REUS-73 integration **99.3 s mean
(99.0 / 99.7 s), RTF 0.166, $0.0577** per 10-min file ($0.346/audio-hour) -
**20.2 s (16.9%) faster and 16.9% cheaper**. Upload 115.2 MB → 40.91 MB FLAC
(2.82x, lossless); GPU pass 76.3 s mean (`gpu_pass_s` 75.3 / 77.2 s; GPU-only
RTF 0.127). With the context-padded default (`--sr 48000`, no `--hop`), the
same file measures **71.8 s mean (66.8 / 76.8 s), RTF 0.120, $0.0388** per
10-min file ($0.233/audio-hour) - **27.5 s (27.7%) faster and 32.8% cheaper**
than the Hann 30/15 mean; GPU pass 45.5 s mean (`gpu_pass_s` 44.2 / 46.7 s;
GPU-only RTF 0.076). With the automatic rate (`--amp bf16`, no `--sr`), the
band-limited benchmark picks 32 kHz: the server pass is 38.6 s mean (`gpu_s`
38.5 / 38.8 s). Before the resampled-streaming follow-up the 32 kHz → 48 kHz
output could not stream during the pass, so the 83.6 MB FLAC transferred
after it and the wall was **94.1 s mean (96.8 / 91.4 s), RTF 0.157, $0.0516**
per 10-min file ($0.310/audio-hour); `process_audio_stream` now resamples in
the streaming encoder (same ffmpeg resample/trim/pad chain as `process_audio`,
byte-identical in tests), so auto-rate output streams during the pass like the
48 kHz run (end-to-end re-measurement pending Modal credits).

**Quality:** same-container A/B on current main is **byte-identical**:
mono 53,620,718 bytes (SI-SDR 178.33 dB, max abs 0.0), stereo 107,209,971
bytes (SI-SDR 178.32 dB, max abs 0.0). Separate-container CLI outputs were
previously different (SI-SDR 48.15-48.58 dB / max abs 0.0050-0.0056) because
of cuDNN autotuning; since `cudnn.benchmark=False` (REUS-75) separate-container
outputs are byte-identical too (see Determinism across containers below). The
8-clip held-out suite (REUS-71 `eval_compare.py`) is objective parity `pass`;
listening sign-off is pending.

**Quality of the context-padded default (REUS-74):** on the 20-clip
real-recording suite (`scripts/eval_quality.py --suite real --run
--compare-production --production-config "48 kHz bf16 hann"`, 157.9 s, all
clips ≤ 8 s so both configs take the single-window flat pass) the gate passes:
worst-clip SI-SDR **42.45 dB** vs the fp32 reference (`reverb-librispeech-large`),
worst LSD 0.26 (`noisy-real-car`); candidate vs production worst-clip SI-SDR
**59.22 dB**, worst LSD 0.04 - the same output up to GPU nondeterminism. On
the 9-condition clean-ground-truth suite (60 s clips: clean, noisy, reverb,
clipped, codec, wideband, quiet_intro, stereo, 16 kHz; REUS-66 clips), the
context default vs production vs clean ground truth: SI-SDR mean delta
-0.086 dB, worst delta **-0.575 dB** on `clipped` (9.820 → 9.245 dB; within
the ±0.6 dB envelope REUS-66 documented for this candidate, 0.075 dB beyond
the harness's 0.5 dB default tolerance), PESQ worst delta -0.007 (reverb),
STOI worst delta -0.0016 (noisy), LSD worst delta -0.118 (better), hf_db
worst delta -0.268 (noisy), SNR worst delta -0.184 (clipped); all other
conditions within ±0.21 dB SI-SDR. Re-run in the same container/process
(L40S SM89, on pre-REUS-75 main `510931a1` with the then-default
`cudnn.benchmark=True`, two repeats each):
production and candidate repeats are bit-identical, and the clipped delta
persists at -0.575 dB (PESQ 0.000, STOI -0.0009, LSD -2.443 better, SNR
-0.186), so it is a deterministic windowing difference (production's 15 s
half-windows at the edges vs the candidate's full-length 30 s edge windows),
not cross-container noise; the `cudnn.benchmark=False` variant (now the
production default since REUS-75) is pending Modal credits. On a 162.9 s concatenated real-recording file (20 clips,
48 kHz, exercises multi-window blending) candidate vs production is SI-SDR
14.13 dB, LSD 6.30 dB, STOI 0.9947, hf_db -1.23 dB, max abs 0.485: the model
is not shift-equivariant, so different chunk boundaries give different
waveforms even when both are close to clean. The candidate's pre-limit RMS is
+0.54 dB vs production and the context weight sum is exactly 1.0 (min
0.99999997, max 1.00000003), so blending adds no gain; both configs peak at
84.4258 s inside the `clipped-librispeech-heavy` clip (context window 3's
kept region [78, 104] s, not a crossfade), where the candidate reaches 1.574
vs production's 1.356, so `_limit_peak` scales the candidate more (gain 0.635
vs 0.737) and the final file is ~0.76 dB quieter (RMS 0.0813 vs 0.0886).

**Quality of the balanced context edges (REUS-78):** on the 9-condition 60 s
clean-ground-truth suite vs production (`48 kHz bf16 hann`, same container,
`cudnn.benchmark=False`): SI-SDR mean delta **+0.075 dB**, worst delta
**-0.034 dB** (`clean`), `clipped` **+0.056 dB** (9.823 → 9.879 dB), `reverb`
+0.722 dB; PESQ worst -0.0077 (`reverb`), STOI worst -0.0018 (`clipped`), LSD
worst +0.068 (`codec`), hf_db worst -0.385 (`clipped`), SNR worst +0.022
(`reverb`). Every eval_compare metric tolerance passes on all 9 conditions
(SI-SDR 0.5, LSD 0.1, STOI 0.005, PESQ 0.05, HF 0.5, SNR 0.5); the old 2 s
context default's -0.575 dB clipped delta is gone. On the 20-clip
real-recording suite (`scripts/eval_quality.py --suite real --run
--compare-production --production-config "48 kHz bf16 hann"`): gate PASS,
worst-clip SI-SDR **42.69 dB** vs the fp32 reference
(`reverb-librispeech-large`), worst LSD 0.26 (`noisy-real-car`); candidate vs
production worst-clip SI-SDR **137.96 dB**, worst LSD 0.00 (identical outputs
up to GPU nondeterminism; all clips ≤ 8 s take the single-window flat pass).
That 42.69 dB figure is the 2026-12-25 measurement; on current main `17ad3df5`
the shipped block kernels measure worst-clip SI-SDR **41.96 dB**
(`reverb-librispeech-large`), worst LSD 0.26, mean 44.18, gate PASS (floor
40) — see [docs/quality.md](quality.md).

**What changed (pipeline efficiency, REUS-69/73):** (1) **lossless local
upload compression** - PCM WAV/AIFF (16/24-bit) and video audio tracks are
transcoded locally to FLAC before upload (`_upload_payload`); already-compressed
audio, float/32-bit PCM, MP4-muxing inputs and files under 1 MB are sent raw.
(2) **streaming the result during the GPU pass** - OLA regions are finalized
as soon as no future window can touch them, fed to a streaming ffmpeg encoder,
and the growing output file is tailed so chunks reach the client while the
pass is still running (`process_audio_stream`); the client patches the final
FLAC/WAV header (total samples, MD5, RIFF sizes) from the `done` event. An
overshoot (> 1.0) aborts the encoder, finishes the pass, applies `_limit_peak`
and re-encodes with a `restart` event; mp3/m4a output streams the same way
(the lossy encoder consumes finalized blocks while the GPU pass continues).
MP4 streams its AAC track during the GPU pass too and stream-copies the
picture in after the pass (no FLAC intermediate or second AAC encode); dual
mono and tagged non-MP4 sources still fall back to the existing encoder and
stream the finished file. The GPU image no longer bundles `web/index.html`
(only the deployed web endpoint image does), so editing the console does not
invalidate and rebuild the GPU image on the next run.
`stream=False` defaults and the `_accepts_stream` probe keep older deployed
apps and clients working. The old 93.3 s / RTF 0.151 headline (616 s, L40S
SM89, pre-kernel stock path) predates the patched scan, fused
LayerNorm+residual, conv-stack fixes, fused dt_proj+scan, mega-fused pre-scan
and fused conv-stack kernels, which cut one 30 s window from ~2.3 s to 0.915 s
(-60 %, see the hill-climb log; 0.907 s on current main). The old docs called
that 93.3 s "wall", but it matches GPU-only 616 s × 0.151 = 93.0 s (no startup
or result transfer), so the like-for-like GPU time per audio-second is 2.4x
lower (93.3 s for 616 s → 37.4 s for 600 s), while ~46 % of the pre-integration
end-to-end wall was startup/CPU/transfer.

**What changed (context-padded default, REUS-74; superseded by REUS-78
below):** the default windowing became context-padded overlap-save
(`reuse_core.chunking.plan_context_windows` / `run_context_ola`): a 30 s
window is fed to the model but only its central 26 s is kept (2 s of context
each side was discarded at the time; REUS-78 raised the default context to
4 s each side and the crossfade to 8 s), adjacent kept regions are blended
over a raised-cosine crossfade, and the first/last chunks are full-length
30 s windows (`full_edges`). A file that fits in one window is a single flat
pass, identical to before. An explicit `--hop` selects the legacy Hann
overlap-add (e.g. `--window 30 --hop 15` = 25 % overlap); `--preset quality`
pins 24 s context-padded windows. `batch_cost.overlap_factor` priced that
30/26/2 default at 0.577 of the 50 % table (the current 30/22 default is
0.682; see REUS-78), and the streaming path (`process_audio_stream`) uses the
same planner and weights. Resampled output (processing rate != source rate)
now streams too: `_StreamEncoder` applies the same `aresample`/`atrim`/`apad`
chain as `process_audio`, so auto-rate runs (32 kHz processing → 48 kHz
output) stream during the pass instead of transferring after it.

**What changed (balanced context edges, REUS-78):** the default context is now
4 s each side (`DEFAULT_CONTEXT_S = 4.0`, `context_seconds(window) = min(4 s,
window / 4)`), with an 8 s raised-cosine crossfade (`DEFAULT_CROSSFADE_S = 2 *
context`) and a 22 s hop (1.364 passes, 0.682 of the 50 % table).
`plan_context_windows` balances the edge keeps: the file is covered by the
minimum number of full-length 30 s windows and the extra coverage beyond the
middle 22 s keeps is split evenly between the first and last windows, so the
window grid is centered on the file (the first and last kept regions are
equal) instead of the first window keeping a full 26 s and the last only the
remainder. The old 2 s context / 4 s crossfade default had a -0.575 dB
SI-SDR delta on the clipped condition (the middle window [24, 54] was
intrinsically worse on clipped speech than the production blend of [15, 45]
and [30, 60]); 4 s context with balanced edges removes the regression
(clipped +0.056 dB, worst condition -0.034 dB) while still running 27 windows
per 600 s vs 41 for Hann 30/15 (-34 % GPU pass). `--preset quality` still pins
24 s context-padded windows (4 s context, 16 s hop).

**What changed (non-GPU wall overhead, REUS-77):** (1) **container load** -
`server_cuda._import_mamba()` imports `mamba_ssm.modules.mamba_simple.Mamba`
through a stub package with the real `__path__`, skipping `mamba_ssm`'s
top-level imports (which pull in transformers, 307 modules, ~0.6 s) and
falling back to the normal import on any unexpected layout; the fused Mamba
blocks are built on the meta device and `load_state_dict(..., assign=True)`
assigns the checkpoint weights directly instead of random-initializing them
(~1 s). Cold load in the probe: 4.45/3.48 s → 3.14/3.14 s. (2) **streaming
pass** - `reuse_core.chunking.context_weights_unity()` detects context plans
whose weights sum to exactly 1.0 in float32 (contiguous kept regions covering
the file, F <= each non-final hop; adjacent raised-cosine ramps r and 1-r sum
to 1.0 exactly), so `process_audio_stream` skips the wsum temp file, the
per-window accumulation, the division and the zero-fill, and finalize passes
the output memmap straight to the encoder (no write-back); `_StreamEncoder`
feeds ffmpeg from a writer thread with a bounded queue (maxsize 8) so the GPU
pass never blocks on the pipe (write blocking 0.66 s mono / 1.29 s stereo →
0.001 s), and `abort()` terminates ffmpeg before closing stdin so a blocked
writer cannot deadlock; `decode_to_raw` writes the raw PCM file directly from
ffmpeg when no channel mixdown is needed and computes the envelope from the
memmap with the same frame-wise accumulation (bit-identical; the pipe path
stays for mono mixdown of multichannel input). The Hann path is unchanged.
(3) **client** - the local WAV→FLAC upload transcode (`_upload_payload`,
0.46 s mono / 0.82 s stereo) runs in a daemon thread while `app.run()` sets
up the app (~3.2 s), for single-file runs and the first group of a serial
batch; unreadable inputs are still reported before any job is submitted.
Not changed: `app.run()` (~3.2 s; a minimal app is ~2.5 s, splitting the app
judged too risky), FLAC compression level, CUDA-init overlap, decode/GPU
overlap.

| GPU | kernels | config | RTF (GPU-only) | RTF (end-to-end wall) | $ per audio-minute (GPU-only) | 10-min file (wall, cost) |
|---|---|---|---|---|---|---|
| L40S (SM89) | sm_89 custom | 30 s windows, 25 % overlap, bf16 | **0.062** | **0.096** | ~$0.0021 | 57.4 s, ~$0.033 end-to-end (~$0.021 GPU-only) |
| L40S (SM89) | sm_89 custom | 30 s context chunks (22 s hop, 4 s context, balanced edges), bf16 | **0.042** | **0.072** | ~$0.0014 | 43.3 s mono, ~$0.024 end-to-end (~$0.015 GPU-only) |
| L40S (SM89) | sm_89 custom | 30 s context chunks (26 s hop, 2 s context; REUS-74), bf16 | **0.039** | **0.074** | ~$0.0013 | 44.6 s mono / 71.8 s stereo (44.3 s / 66.2 s with the REUS-77 wall-overhead changes, 4-run means), ~$0.023 / ~$0.039 end-to-end (~$0.014 / ~$0.027 GPU-only) |
| L40S (SM89) | sm_89 custom | 30 s windows, no overlap, bf16 | 0.032 | 0.083 | ~$0.0011 | 49.8 s, ~$0.029 end-to-end (~$0.011 GPU-only) |
| H100 | pre-kernel, not re-measured | 30 s windows, no overlap, bf16 | 0.130* | — | ~$0.009* | ~1.3 min, ~$0.09* |

*Dec 19 measurement on the stock path, not re-measured after the kernel work;
H100 is SM90, so the sm_89-only kernels do not load there and it runs the
stock fallback path (see [Hardware portability](#hardware-portability)). The
single-pass table below also predates the kernel work. GPU-only cost per
audio-hour (L40S SM89, sm_89 custom kernels): 25 % overlap $0.124 ≈ £0.097,
no overlap $0.064 ≈ £0.050 (L40S $1.99/GPU-hour, GBP/USD 0.78278). In the
pre-kernel measurements RTF was flat from L40S to H100 (0.151 vs 0.130
GPU-only): the workload is not GPU-bound at this model size, so H100 buys
nothing; use L40S. H100 has not been re-measured on the fallback path.

Pre-kernel single-pass measurements (L4/L40S/A100 40 GB, stock path; not
re-measured with the sm_89-only kernels):

| GPU | config | RTF (end-to-end) | $ per audio-minute | 10-min file |
|---|---|---|---|---|
| L4 (SM89, pre-kernel) | 24 s windows, 50 % overlap | 1.68 | ~$0.021 | ~17 min |
| L40S (SM89, pre-kernel) | single pass (36 s window) | 0.515 | ~$0.017 | ~5.3 min |
| L40S (SM89, pre-kernel) | + bf16 autocast | **0.461** | ~$0.015 | ~4.7 min |
| A100 40 GB (SM80, pre-kernel) | single pass (36 s window) | 0.564 | ~$0.021 | ~6 min |

Precision notes (L40S SM89, pre-kernel stock path): **bf16 autocast is safe**
(SI-SDR 44.3 dB vs the fp32 reference output, corr 0.999982) and ~10 %
faster. **fp16 autocast is not** (all-NaN output: the state recurrence
overflows fp16's range); the backend adds a non-finite fp32 fallback per
window for this reason.

(Beware RTF claims from other sources: 0.09 on L40S would be 5.7x faster
than measured here; that figure matches the iPhone 17 Pro MLX port, not a
server GPU.)

Per-audio-minute cost is nearly identical across GPUs: faster GPUs cost
proportionally more. Cheapest pre-kernel configuration measured so far: L4
(SM89, stock path) with hop = window (no overlap averaging), ≈ RTF 0.84 ≈
**$0.010/audio-min** → ~$0.10 for your 10-minute sermon. Your $30 credits ≈
1400+ minutes of audio.

Context: the HF Space (A100) runs at RTF ≈ 0.64 on short clips; the pre-kernel
A100 40 GB (SM80, stock path) single-pass config here matches that per audio
second, with the whole file in one model pass (highest quality, no chunk
seams).

### Determinism across containers

Production is deterministic across containers since REUS-75: `CudaEnhancer`
sets `torch.backends.cudnn.benchmark = False` in `__init__` and `to()`.
cuDNN autotuning (`benchmark=True`) picked different conv algorithms per
container, so production outputs varied across containers (REUS-68: 41.83 /
41.83 / 39.97 dB SI-SDR vs fp32 on clipped30, 1.86 dB spread; the fp32
reference also varied 1.27 dB on reverb30). Measured on L40S (SM89), main
`0c459137` + this branch:

| measurement | `benchmark=True` (old) | `benchmark=False` (production) |
|---|---|---|
| 30 s / 48 kHz bf16 window, median of 7 interleaved runs after warmup (clean30 / clipped30 / reverb30), one container | 0.8435 / 0.8446 / 0.8459 s | 0.8432 / 0.8482 / 0.8454 s (-0.04% / +0.43% / -0.06%, within run-to-run noise; ranges overlap). PyTorch's cuDNN plan cache is keyed by `ConvolutionParams` without the benchmark flag, so the `benchmark=False` runs reused the autotuned plan from the `benchmark=True` warmup. |
| clean deterministic-algorithm comparison: `benchmark=False + cudnn.deterministic=True` (bypasses the cache, uses cuDNN's default algorithm; same output as the fresh-container heuristic plan on the 30 s shapes) vs autotuned, median of 5 interleaved runs | 0.9305 / 0.9305 s (clipped30 / reverb30); 0.1621 / 0.2510 s (3 s mono / 2.5 s stereo) | 0.9316 / 0.9340 s (+0.12% / +0.38%); 0.1631 / 0.2515 s (+0.6% / +0.2%) |
| 600 s mono pipeline GPU pass (30 s / 15 s, bf16, FLAC), one container | 36.88 s median (37.32 / 36.44), wall 38.45 s | 36.22 s median (36.18 / 36.25), wall 37.80 s; FLAC byte-identical (same-container flag toggle, so the `benchmark=False` runs reused the autotuned plan; fresh-container pipeline timing was not completed because the Modal workspace hit its spend limit) |
| 3 fresh containers, clipped30 bf16 cross-container max_abs | 0.10635 (not bit-identical) | **0.0 (bit-identical)** |
| 3 fresh containers, clipped30 fp32 cross-container max_abs | 0.000191 (not bit-identical) | **0.0 (bit-identical)** |
| 3 fresh containers, reverb30 bf16 / fp32 cross-container max_abs | 0.00464 / 0.01297 (not bit-identical) | **0.0 / 0.0 (bit-identical)** |
| 3 fresh containers, SI-SDR vs fp32 spread (clipped30 / reverb30) | 0.55 / 0.83 dB in this sample (REUS-68: 1.86 dB clipped30, 1.27 dB fp32 reverb30) | **0.00 / 0.00 dB** (clipped30 40.00 / 40.00 / 40.00 dB, reverb30 41.14 / 41.14 / 41.14 dB) |
| 2 full real-suite runs in separate containers | — | all 20 candidate WAVs and all 20 fp32 reference WAVs byte-identical; identical per-clip SI-SDR/LSD |

`torch.use_deterministic_algorithms(True)` works (no error) but costs +24.4%
per window (1.0495-1.0518 s vs 0.8435-0.8459 s) and changes the output
(max_abs 0.106 on clipped30, SI-SDR 42.06 dB vs production), so it is not
enabled; `benchmark=False` alone is enough for bit-identical cross-container
outputs. `cudnn.deterministic=True` alone is cheap (same timing as the
autotuned plan) and gives the same output as `use_deterministic_algorithms`,
but it is not needed for cross-container determinism and changes outputs on
some shapes, so it is not enabled either. Real-suite quality with
`benchmark=False`: PASS, worst SI-SDR 42.69 dB (`reverb-librispeech-large`),
worst LSD 0.26 dB (`noisy-real-car`), REX 4.15, $0.047 (see
[docs/quality.md](quality.md)); the built-in gate is PASS at 44.85 dB worst.
On the REUS-68 30 s clips, deterministic bf16 vs fp32 is 40.00 dB (clipped30,
39.9977 exact) and 41.14 dB (reverb30); the old `benchmark=True` 3-container
sample measured 41.85 / 41.85 / 41.30 dB (clipped30) and 42.24 / 42.62 /
43.07 dB (reverb30), and REUS-68 measured 41.83 / 41.83 / 39.97 dB on
clipped30. The eval harness (`scripts/eval_compare.py --control`) can measure
the container noise floor by running production twice in separate containers
and widens tolerances by the measured floor; with deterministic production
the measured floor is 0.00 dB.

### Hardware portability

The custom kernels are compiled for **sm_89 (Ada Lovelace: L40S, L4)** only.
`server_cuda.py` gates each one on the `.so` file being present, the device
being CUDA, and `torch.cuda.get_device_capability(device) == (8, 9)`; when any
check fails it prints a `[cuda-backend] ... sm_89-only ... using stock ...`
line and falls back. The production image mounts the `reuse-kernel-builds`
volume at `/kernel`, so the files live at `/kernel/ship/`:

| kernel (`.so`) | what it replaces | gate / env override | fallback when not loaded |
|---|---|---|---|
| `selective_scan_cuda_patched.so` | `mamba_ssm`'s selective-scan extension: warp-per-row forward kernel + `fwd_dt` (fused dt_proj + B/C into the scan) | sm_89 + file present; `REUSE_SCAN_SO` overrides the path; `REUSE_FUSED_SCAN=0` disables the `fwd_dt` wrapper (and the `_mamba_fused` direct `fwd_dt` path) | stock `mamba_ssm` wheel kernel + `pad_mode=1` (or the pure-torch loop + `pad_mode=1` when `mamba_ssm` is unavailable); `pad_mode=3` is downgraded to 1 |
| `reuse_fused_ln.so` | bf16 Mamba-block LayerNorm + residual add + layout transposes (`prep_input`, `branch_add_cat`, `norm_residual`), the mega-fused `mamba_pre` (in_proj + causal_conv1d + silu + z copy + x_proj) and the fused post-scan `mamba_post` (out_proj of both branches + branch residual adds + concat + output_proj + LayerNorm + residual + layout transpose/pad/flip) | sm_89 + file present + bf16 at use time (`_fused_arg()` returns it only for `amp == "bf16"`); `REUSE_FUSED_LN_SO` overrides the path; `REUSE_MAMBA_PRE=0` disables only `mamba_pre`; `REUSE_MAMBA_POST=0` disables only `mamba_post` | stock torch LayerNorm/residual path (fp32/fp16 always use it); `mamba_pre` falls back to the stock `mamba_ssm` module when the kernel, `fwd_dt`, `REUSE_FUSED_SCAN=0` or the shape (`d_inner 256`, `d_state 16`, `dt_rank 4`, `d_conv 4`, contiguous bf16) is unsupported; `mamba_post` falls back to the stock out_proj/branch_add_cat/output_proj/norm_residual path when the kernel, `REUSE_MAMBA_POST=0`, `REUSE_FUSED_SCAN=0`, the scan pair is unavailable or the shape (`c == 64`, fp32 residual, bf16 scan outputs) is unsupported |
| `reuse_fused_conv.so` | bf16 conv-stack InstanceNorm2d + PReLU (+ DenseBlock concat, decoder final 1x1 convs + phase atan2) | sm_89 + file present + bf16/channels_last inputs; `REUSE_FUSED_CONV_SO` overrides the path | stock torch conv/norm path (fp32/fp16 always use it); `CudaFusedConv` also falls back per call to the pure-torch reference when the input is not bf16/channels_last or the channel count is unsupported |

`CudaEnhancer` loads the patched scan first; if `pad_mode=3` was requested
(the production `Enhance` class uses `amp="bf16", pad_mode=3`) and the patched
scan is not active, `pad_mode` is downgraded to 1 (the 512-slot time padding
only pays off with the patched kernel; an explicit `pad_mode=2` is left as 2).
If `mamba_ssm` fails to import, `use_fused` is set to False: the model keeps
the pure-torch `PureMamba` loop, no custom `.so` is loaded, and `pad_mode=3`
becomes 1. `to(device)` re-runs the same gates and drops extensions loaded for
a previous device when the new device is not sm_89/CUDA. The patched scan
extension is swapped in for any amp on sm_89, but its `fwd_dt` fused path is
bf16-only (`_can_fuse` checks bf16, inference, dt_rank 4 and the warp-kernel
sequence buckets); the fused LayerNorm+residual, `mamba_pre` and fused
conv-stack kernels are used only for bf16.

What other GPUs get:

- **Non-sm_89 GPUs (A100 SM80, H100 SM90, T4 SM75, A10G SM86, ...):** the
  stock `mamba_ssm` wheel selective-scan kernel + `pad_mode=1` (freq scan
  padded to 512), and the stock torch LayerNorm/residual and conv/norm paths.
  None of the three custom `.so` files loads.
- **L4 is SM89 (Ada Lovelace), not a fallback GPU:** it loads the same custom
  kernels when the `.so` files are present. Its table row above (1.68 RTF) is
  the pre-kernel measurement and has not been re-measured with the kernels.
- **H100 is SM90:** it falls back to the stock path; its 0.130 GPU-only RTF
  row is the pre-kernel measurement and has not been re-measured on the
  fallback path.
- **No `mamba_ssm`:** pure-torch `PureMamba` loop + `pad_mode=1`; not
  re-measured on current main (the pre-kernel L4 row measured the fused
  `mamba_ssm` wheel kernel at 7.3x the pure-torch loop, RTF 12.2 -> 1.68 with
  OLA).

Measured fallback numbers:

| GPU / path | measurement | result |
|---|---|---|
| A100 40 GB (SM80), current main `e186a4c1`, full fallback (stock wheel + `pad_mode=1` + stock torch conv/norm) | 30 s / 48 kHz bf16 window, median of 4 runs after warmup | **2.475 s** per window (2.475-2.479 s; GPU-only RTF 0.0825) |
| A100 40 GB (SM80), current main `e186a4c1`, full fallback | 600 s mono 48 kHz WAV, 30 s windows / hop 15 s (25 % overlap), bf16, FLAC | **101.6 s** in-container (decode + GPU pass + FLAC encode; RTF 0.169); **135.7 s** ephemeral wall (startup + 57.6 MB upload + result transfer; RTF 0.226); ~$0.062 GPU-container / ~$0.083 ephemeral wall at $2.19/hr (≈ $0.065 / $0.087 with the 1.05 CPU/RAM factor), i.e. ~$0.37 / ~$0.50 per audio-hour |
| L40S (SM89), stock wheel kernel + `pad_mode=1` (patched scan `.so` missing) | 30 s / 48 kHz bf16 window | 2.31 s (REUS-48/54 stock-wheel baseline; the patched scan kernel was 2.00 s vs 2.31 s, -13 to -15 %) |
| L40S (SM89), stock wheel kernel + `pad_mode=1` + fused LayerNorm (patched scan missing, fused LN present) | 30 s / 48 kHz bf16 window | 2.295 -> 1.886 s (1.22x) (PR #43 / REUS-55; a hybrid, not the non-sm_89 fallback) |
| L40S (SM89), stock wheel kernel + `pad_mode=1` + fused conv-stack (patched scan missing, fused conv present) | 30 s / 48 kHz bf16 window | 1.668 -> 1.484 s (1.124x) (PR #48 / REUS-59/61; a hybrid, not the non-sm_89 fallback) |
| H100 (SM90), full fallback | — | not re-measured (pre-kernel 0.130 GPU-only RTF row above) |
| L4 (SM89), custom kernels | — | not re-measured (pre-kernel 1.68 RTF row above) |
| A100 80 GB (SM80), T4 (SM75), A10G (SM86), pure-torch loop | — | not re-measured |

The A100 fallback run logged the three sm_89-only messages and
`patched_scan=False pad_mode=1 fused_ln=False fused_conv=False` (production
image, `/kernel` volume mounted, `CudaEnhancer(amp="bf16", pad_mode=3)`), so it
exercises the real non-sm_89 path. The L40S stock-wheel rows are partial
fallbacks on an sm_89 GPU (the fused kernels still load there); they isolate
the scan-kernel and conv/LN gains, not the full non-sm_89 path.

## Hill-climb log (what was tried on the server path)

| idea | result |
|---|---|
| fused `mamba_ssm` kernel (prebuilt wheels) | **7.3x vs pure-torch loop** (RTF 12.2 -> 1.68 on L4, SM89, pre-kernel stock path, with OLA) |
| bf16 autocast | **+10 %** (0.515 -> 0.461 on L40S), quality-neutral (44.3 dB SI-SDR vs the fp32 reference output) |
| fp16 autocast | **broken** (all-NaN: state overflows fp16; L40S) - fp32 fallback guard added |
| `torch.compile(mode="reduce-overhead")` | **worse** (RTF 1.62 on L40S): graph breaks at the custom scan op, no CUDA graph capture |
| batching windows | **no gain**: 693/722/919 ms per window at batch 1/2/4 (L40S; state-bound, GPU saturated at batch 1) |
| 60 s windows on L40S (48 GB) | **OOM** at 48 kHz (Mamba intermediates at T′=3000); 30 s fits |
| manual CUDA graph capture | **worse**: 4.45 s vs 2.18 s eager per 30 s window on L40S (2× slower) |
| Triton channel-blocked scan | correct (3.8e-06) but **slower**: 17.4/17.7 ms vs mamba_ssm ~13.5 ms per scan at both real shapes (L40S; same memory traffic; the CUDA kernel is already bandwidth-limited) |
| exact padding of the scan inputs (`pad_mode=1`, freq scan to 512) | **-4 %** per 30 s window on L40S (2.40 -> 2.31 s, median of 3 interleaved runs); padding the time scan too: no gain (2.35 s). PESQ 4.64 vs the unpadded output. A first single-run probe claimed -33 % - that was warmup noise |
| retuned time-scan chunk (1536 slots instead of 2048, kernel rebuilt from source) | **no measurable gain**: same-container A/B of the rebuilt extension vs the stock one on L40S, -2.4 % (79.4 vs 81.4 s median), inside the stock kernel's own ±3.5 % run-to-run spread. Not shipped |
| patched `mamba_ssm` scan kernel (warp-per-row, rebuilt from source) | **-13 to -15 %** per 30 s window: 2.00 s vs 2.31 s stock wheel in the latest same-container run (1.73 vs 2.03 s in the previous run; median of 2 runs after a full-length warmup, L40S, bf16, `pad_mode=3`). One block = 4 warps, one dim row per warp, 16 items/thread; the warps share B/C through L1 instead of every dim block reloading them. Scan-only: time 481x1501 7.30 -> 6.34 ms, freq 1501x512 3.88 -> 3.08 ms. SI-SDR 44.4 dB vs the fp32 reference (stock bf16 44.2-44.3 dB; 47.7-47.9 dB vs the stock bf16 output). Shipped: `experiments/kernel_speedup` builds `selective_scan_cuda_patched.so` into the `reuse-kernel-builds` volume (mounted at `/kernel/ship`); `CudaEnhancer` swaps it in on sm_89 (L40S) when the `.so` is present, otherwise falls back to the stock wheel kernel + `pad_mode=1` when `pad_mode=3` was requested (or the pure-torch loop + `pad_mode=1` when `mamba_ssm` is unavailable; an explicit `pad_mode=2` is left as 2) |
| `pad_mode=3` (pad both scans to the patched kernel's 512-slot chunks: freq 481->512, time 1501->1536) | **-13 %** on top of the patched kernel in the latest same-container run (L40S, 2.30 -> 2.00 s; earlier run 2.15 -> 1.98 s): the warp kernel's vectorized load path needs an even length. Padding is exact for both scan directions: the forward branch gets trailing zeros and the backward branch is flipped before padding, so its zeros are trailing in scan order too (padding the original sequence at the end would put zeros first in the backward scan, where conv1d's bias makes them nonzero and leaks state into the real positions). On the 30 s probe the padded and unpadded bf16 outputs are bitwise identical (max abs diff 0). With the stock kernel, padding the time scan to 1536 is a wash (2.32 vs 2.30 s) |
| stock kernel with `kNRows` > 1 (2/4/8 dim rows per block, with the 2.3.2 shared-memory fix) | **slower**: time scan 6.75 vs 7.70 ms but freq scan 5.96 vs 3.76 ms, end-to-end 2.39 vs 2.32 s (L40S). Not shipped |
| grid-order swap (dim on x, batch on y) | **no gain**: 2.36 vs 2.32 s; padded freq scan 5.02 vs 3.76 ms (L40S). Not shipped |
| bf16 `LayerNorm` (`F.layer_norm` on bf16, fp32 accumulation) | **-13 %** (L40S, 2.30 -> 2.00 s; 1.66 s with the patched kernel) but **~4 dB below stock bf16** (40.1 vs 44.3 dB SI-SDR against the same fp32 reference output): `nn.LayerNorm` under autocast returns fp32, so the residual add uses the unrounded norm output; rounding it to bf16 costs ~4 dB. Rounding the affine weight/bias is not the cause (fp32 norm with bf16-rounded weight/bias: 43.6 dB). Not shipped |
| fused LayerNorm + residual kernels (`experiments/kernel_speedup/fused_ln.cu`, shipped as `reuse_fused_ln.so`) | **-24 %** per 30 s window on the shipped config: 1.994 -> 1.522 s (1.31x, median of 4 interleaved runs, L40S, bf16, patched scan kernel + `pad_mode=3`; an earlier run 2.009 -> 1.536 s); on L40S with the stock wheel kernel + `pad_mode=1`: 2.295 -> 1.886 s (1.22x). **Quality parity**: SI-SDR 44.28 dB vs the fp32 reference (stock bf16 44.39 dB; 47.83 dB vs the stock bf16 output, max abs diff 0.0059); `scripts/eval_quality.py --run` worst SI-SDR 46.50 dB (mono 46.87, stereo 46.50), LSD 0.05/0.07, REX 1.84, $0.021. Keeps the stock fp32 residual stream (fp32 LayerNorm from the bf16 projection output, fp32 residual adds, bf16 rounding only where the next matmul would cast anyway) and fuses the fp32 elementwise passes into three kernels: block-0 transpose/flip/cast (`prep_input`), the branch residual adds + flips + concat (`branch_add_cat`), and LayerNorm + TFMamba residual add + layout transpose + padded bf16 copies (`norm_residual`). `CudaEnhancer` loads it on sm_89 (regardless of `amp`) and uses it only for bf16, falling back to the stock torch path otherwise |
| channels_last-preserving `InstanceNorm2d` + `SPConvTranspose2d` view reshape + decoder layout (`reuse_core/pytorch_model.py`) | **-19 %** per 30 s window on the shipped config: 1.533 -> 1.244 s (1.23x, median of 4 interleaved runs, L40S, bf16, patched scan + `pad_mode=3` + fused LayerNorm); encoder 325 -> 132 ms, decoders 191 -> 95 ms, blocks ~1.00 s, STFT/iSTFT ~1.3 ms, post 0.9 ms. On the non-fused path (stock torch blocks, L40S): 2.006 -> 1.705 s (1.18x). **Quality parity**: SI-SDR 44.79 dB vs the fp32 reference (shipped 44.34; 43.80 dB vs the shipped bf16 output, max abs 0.0081); `scripts/eval_quality.py --run` worst SI-SDR 46.33 dB (mono 46.84, stereo 46.33; shipped 46.50), LSD 0.05/0.07, REX 1.63, $0.021. Three fixes: (1) `InstanceNorm2d` views channels_last as `[N, H*W, C]` (NCHW as `[N, C, H*W]`), computes per-(N,C) mean/var in fp32 and applies the affine as one `addcmul` in the input dtype, keeping channels_last (`nn.InstanceNorm2d` returns NCHW and under autocast runs cast -> batch-norm -> cast; on channels_last it took 31 ms vs 8.5 ms); (2) `SPConvTranspose2d` drops `.contiguous()`: for a channels_last conv output the sub-pixel interleave is a pure re-stride view (up2 reshape 24.5 -> 0 ms; NCHW inputs still copy as before); (3) decoders keep `[B, C, F', T']` (no permute back) and `SEMamba.forward` slices `[:, :F, :T]`, so the final 1x1 convs run on contiguous/channels_last input (mask final conv 13.4 -> 1.2 ms; phase convs + atan2 26.8 -> ~4 ms), and `_DecoderBase._up` casts an fp32 decoder input to the autocast dtype once (same conv inputs, bf16 cats instead of fp32; no-op on the fused path, which already hands the decoders bf16) |
| `torch.compile` on the encoder + decoders only (no scan op inside) | **0 graph breaks** (each module compiles to one graph; L40S). On the pre-change path: 1.997 -> 1.602 s static (1.25x, -20 %) / 1.624 s dynamic (1.23x, -19 %), SI-SDR 44.82 / 44.70 dB vs the fp32 reference output (base 44.39). On top of the shipped conv-stack fixes: 1.198 -> 1.098 s static (1.09x, -8 %) / 1.150 s dynamic (1.04x, -4 %), SI-SDR 44.79 / 44.75 dB (new 44.52). **Not shipped**: warmup is 20.6 s static / 50.9 s dynamic cold (first call, 30 s shape), 11.5 s with the Inductor+Triton cache on the `reuse-kernel-builds` volume (`/kernel/inductor`, `/kernel/triton`); static recompiles on a new shape (14.8 s for a 3 s window) and on amp changes (16.0 s for fp32), dynamic recompiles on amp changes (54.0 s for fp32); `mode="reduce-overhead"` (CUDA graphs) fails with "accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run" when several compiled modules run in one forward. The per-window gain (48-100 ms) does not repay the 11-51 s warmup on ephemeral `modal run` (a 10-min file at 50 % overlap is 39 windows -> 2-4 s saved), and the deployed snapshot would pay 20-51 s extra creation time for a 4-8 % steady-state gain |
| mega-fused pre-scan kernel (`mamba_pre` in `reuse_fused_ln.so`, `reuse_core/fused_ln.py`, `MambaBlock._mamba_fused`) | **-7 %** per 30 s window on the shipped config: 1.112 -> 1.033 s (1.077x, median of 4 interleaved runs, L40S, bf16, patched scan + `pad_mode=3` + fused LayerNorm + conv-stack fixes + fused dt_proj+scan); blocks 0.881 -> 0.805 s. **Quality parity**: SI-SDR 44.90 dB vs the fp32 reference (base 44.73; 47.19 dB vs the base bf16 output, max abs diff 0.0051); `scripts/eval_quality.py --run` worst SI-SDR 45.46 dB (mono 46.53, stereo 45.46; base 45.66), LSD 0.06/0.08, REX 1.73, $0.021, PASS. One kernel per Mamba branch replaces in_proj (WMMA bf16 GEMM, fp32 accumulate, 64×64 tiles), causal_conv1d + silu (fp32 conv weights/bias, fp32 accumulate, one bf16 output rounding, matching stock causal_conv1d), the z copy and x_proj, emitting the compact `x_dbl` [B, 36, L] that `fwd_dt` consumes (delta and B/C are computed inside the scan kernel, so neither is materialized). Kernel 2.30 ms (time 481x1536) / 2.40 ms (freq 1501x512; fp32 conv weights, +0.05 ms vs the bf16-conv-weight build) vs in_proj 1.37/1.48 + conv 0.67 + x_proj ~0.9 ms; branch 6.30 -> 5.46 ms (time) and 6.62 -> 5.65 ms (freq). Audit follow-up on the current stack (L40S): e2e 0.979 -> 0.907 s (1.080x), blocks 0.890 -> 0.820 s, SI-SDR 44.72 vs the fp32 reference output (base 44.89), checkpoint-weight conv_out max_abs 0.002 (1/35840 diff). `REUSE_MAMBA_PRE=0` disables it; falls back to the stock module when the kernel, `fwd_dt` or the shape (d_inner 256, d_state 16, dt_rank 4, d_conv 4, in_proj bias None, conv1d bias present, contiguous bf16) is unsupported, or when `REUSE_FUSED_SCAN=0` disables the fused dt path. Measured dead ends: pre_scan-only fusion (conv + x_proj + dt + B/C, no in_proj) ~4 % e2e; 512-thread variant slower (3.97 vs 3.16 ms); split-channel conv variant slower; unpadded WMMA shared strides (64) hit an 8-way ldmatrix bank conflict (GEMM 1.0 -> 0.45 ms with stride 80); scalar x_proj loop 2.36 -> 2.25 ms with vectorized bf16x2 loads |
| scan-kernel scheduling sweep on the warp kernel (grid-order swap, shared-memory B/C staging, next-state prefetch, streaming cache hints, late C conversion, `launch_bounds` 5 blocks/SM, `cp.async` double-buffered u/delta tile loop, register-prefetch tile loop, z-early load, coalesced x write, single `__syncwarp`, recomputing `delta*u` per state, `kNRows`/items configs) | **all neutral or slower** (same-container interleaved A/B, L40S, bf16, `pad_mode=3` + fused LayerNorm): e2e 1.531-1.590 s vs 1.537 s base (best: coalesced x write -0.4 %); scan-only 2.67-3.47 ms vs 2.48/2.58 ms base (grid swap 3.23/3.35, smem B/C 2.67/2.73, prefetch 2.69/3.02, streaming 2.71/3.01, late C 2.91/3.16, lb5 3.24/3.47, cp.async tile 2.99/3.57, register-prefetch tile 3.20-3.91; old w4i8/w8i8/w8i16/w2i16 configs 2.59-3.19 ms). Diagnosis: the state loop is ~257 SASS instructions/state (16 states/chunk, 114 regs, 0 spills) and the kernel runs at ~578 GB/s vs 853 GB/s for the same streaming loads with the state loop skipped; the state loop's issue time (~1.1 ms) does not overlap the streaming memory because the 4 blocks/SM are phase-synchronized, and every overlap attempt (smem/cp.async/register prefetch) either shrinks L1 for B/C or pushes registers to the 128 cap. Not shipped |
| fast softplus `logf(1+expf(x))` instead of `log1pf(expf(x))` in the scan kernel | **-1 %** e2e (L40S, 1.530 -> 1.515 s, median of 3) and SI-SDR 44.31 vs 44.28 dB against the fp32 reference output; the stock `log1pf` compiles to a ~25-instruction polynomial per item, about 9 % of the kernel's instructions. Shipped inside the fused dt_proj kernel |
| fused dt_proj + selective scan (`fwd_dt` in `selective_scan_cuda_patched.so`, `reuse_core/fused_scan.py`) | **-10 %** per 30 s window on the shipped config: 1.245 -> 1.118 s (1.114x, median of 4 interleaved runs, L40S, bf16, patched scan + `pad_mode=3` + fused LayerNorm + conv-stack fixes; an earlier run 1.244 -> 1.135 s). **Quality parity**: SI-SDR 44.72 dB vs the fp32 reference (base 44.73; 47.52 dB vs the base bf16 output, max abs 0.0050); `scripts/eval_quality.py --run` worst SI-SDR 45.66 dB (mono 46.51, stereo 45.66; full-stereo SI-SDR), LSD 0.06/0.07, REX 1.63, $0.021, PASS (the eval clips are 3 s / 2.5 s; the mega-fused pre-scan path calls `fwd_dt` directly for all bf16 shapes, so they exercise the fused path too, and the 30 s probe is the full-window check). The stock `mamba_inner_fn` materializes `delta = dt_proj(x_proj(conv(x)))` as a [B, 256, L] bf16 tensor (369 MB per scan at 30 s / 48 kHz), transposes conv1d_out before x_proj (369 MB copy), copies B/C into contiguous [B, 1, 16, L] tensors, and the scan kernel reads delta back. The fused path computes `x_dbl = x_proj_weight @ conv1d_out` directly in the [B, dt_rank + 2*d_state, L] layout (no transpose copy), passes `x_dbl[:, :4]`, `x_dbl[:, 4:20]`, `x_dbl[:, 20:36]` as views to the new `fwd_dt` extension entry, and the scan kernel computes delta = x_dbl[:, :4] @ dt_proj_weight^T + delta_bias (dt_rank 4, fp32 accumulation) and softplus in registers, reads B/C directly from the x_dbl layout, and skips writing the scan-intermediate `x` tensor. `CudaEnhancer` installs the wrapper when the patched extension exposes `fwd_dt` and the call is bf16 inference with dt_rank 4 and the warp-kernel sequence buckets; everything else (fp32/fp16, training/backward, other shapes) falls back to the stock `mamba_inner_fn` (`REUSE_FUSED_SCAN=0` disables both the wrapper and the `_mamba_fused` direct `fwd_dt` path). Padded vs unpadded bf16 outputs stay bitwise identical (max abs diff 0); backward gradients match the stock kernel (max abs diff <= 3e-5) |
| conv-stack torch path: drop the conv bias where InstanceNorm2d cancels it, SPConvTranspose2d conv padding instead of the pad copy, channels_last across the decoder H/W permute, skip the dead last DenseBlock concat (`reuse_core/pytorch_model.py`) | **-9 %** per 30 s window on the shipped config: 1.100 -> 0.999 s (1.102x, median of 4 interleaved runs, L40S, bf16, patched scan + `pad_mode=3` + fused LayerNorm + fused dt_proj+scan + mega-fused pre-scan kernel; earlier runs on 7bc48ff2 1.170 -> 1.067 s, 1.097x and 1.154 -> 1.051 s). Encoder 134 -> 106 ms, decoders 137 -> 62 ms. **Quality**: SI-SDR 44.77 dB vs the fp32 reference (base 44.71; 44.68 dB vs the base bf16 output, max abs 0.0072; on 7bc48ff2 44.89 vs 44.73); on the eval clips (mono-mix SI-SDR) mono 47.42 vs 46.84 dB, stereo 42.62 vs 42.82 dB. Four fixes: (1) `_NormConv2d` passes bias=None: every dense/encoder conv is followed by InstanceNorm2d, which subtracts the per-channel mean and cancels a constant bias, so PyTorch's separate bias-add kernel over the full conv output (18.6 ms of the 227 ms conv-stack profile) is skipped; the bias parameter stays for checkpoint compatibility. SPConvTranspose2d keeps its bias because the sub-pixel interleave alternates r conv channels along W. (2) `SPConvTranspose2d` folds the upstream ConstantPad2d((1,1,0,0)) into the conv's padding=(0,1): same zero-padded conv without the pad fill+copy, and the conv input stays channels_last. (3) `_DecoderBase._up` makes the H/W permute channels_last (`contiguous(memory_format=channels_last)`) so up_conv2's conv output stays channels_last and the sub-pixel reshape is a view instead of a 740 MB NCHW copy; the norm then runs on channels_last. (4) `DenseBlock` skips the last `torch.cat`: its output was never used (the loop returns x), saving the largest cat (320 channels, 16.5 ms in the encoder) |
| fused InstanceNorm2d + PReLU (+ DenseBlock concat, decoder final 1x1 convs + phase atan2) kernels (`experiments/kernel_speedup/fused_conv.cu`, shipped as `reuse_fused_conv.so`) | **-17 %** per 30 s window on the shipped config: 1.100 -> 0.915 s (1.202x, median of 4 interleaved runs, L40S, bf16, patched scan + `pad_mode=3` + fused LayerNorm + fused dt_proj+scan + mega-fused pre-scan kernel; earlier runs on 7bc48ff2 1.170 -> 0.985 s, 1.188x and 1.001 -> 0.858 s, 1.167x). Encoder 134 -> 60 ms, decoders 137 -> 25 ms; the non-scan stages drop from 271 ms (base: encoder 134 + decoders 137) to 168 ms (torch-only: 106 + 62) to 85 ms (fused: 60 + 25); 227 ms before the conv-stack fixes (REUS-57: encoder 132 + decoders 95). **Quality parity**: SI-SDR 44.72 dB vs the fp32 reference (base 44.71; 44.68 dB vs base, max abs 0.0074; identical to the torch-only path above; on 7bc48ff2 44.89 vs 44.73); `scripts/eval_quality.py --run` worst SI-SDR 45.08 dB (mono 46.98, stereo 45.08; full-stereo SI-SDR), LSD 0.05/0.07, REX 1.63, $0.021, PASS (PR #48's bf16-conv-weight build scored 45.64; the fp32 conv weights are 0.56 dB lower on the stereo eval clip but improve the model-level stereo eval clip 43.94 vs 41.86 full-stereo SI-SDR); on the eval clips (mono-mix SI-SDR) mono 46.87 vs 46.81 dB, stereo 43.80 vs 42.45 dB. Three kernels per norm: a stats pass reads the bf16 conv output once (per-block fp32 partials, fp64 finalize) and folds the InstanceNorm affine into bf16-rounded scale/shift; an apply pass computes prelu(bf16(x*scale+shift)) with the stock bf16 rounding and either writes the tensor, writes the normalized channels into the first C channels of the concatenated output while copying the skip tensor into the rest (DenseBlock), or computes the decoder's final 1x1 conv (and atan2 for the phase decoder) in a warp reduction. SPConvTranspose2d's conv bias (which the norm does not cancel) is added per output column w % r inside the same kernels, matching the stock CUDA bf16 rounding (cuDNN conv output rounded to bf16, then bf16 bias added in a separate `add_`; verified bitwise on L40S with real fp32 checkpoint weights; CPU autocast conv adds bias in fp32 before rounding, so CPU references differ by up to ~1 bf16 ulp). Kernel checks vs the pure-torch reference are bitwise identical (C=64/8, B=1/2, cat/bias_map/conv/phase), deterministic, channels_last-preserving; CUDA-graph capture matches eager bitwise (max abs 0); on L40S, the stock wheel scan kernel + `pad_mode=1` fallback also gains 1.124x (1.668 -> 1.484 s, SI-SDR 44.76 vs base); fp32 path matches the base within 1.6e-4 (SI-SDR 79.2 dB). The 0.915 s is the bf16-conv-weight build; current main `e186a4c1` (fp32 conv weights, #50) measures 0.907 s per window. `CudaEnhancer` loads it on sm_89 (regardless of `amp`) and uses it only for bf16, falling back to the stock torch path otherwise (`REUSE_FUSED_CONV_SO` overrides the path) |
| fused post-scan kernel (`mamba_post` in `reuse_fused_ln.so`, `reuse_core/fused_ln.py`, `MambaBlock._mamba_scan_pair` / `TFMambaBlock.forward_fused`) | **-7 %** per 30 s window on the shipped config: same-container interleaved A/B 0.8863 -> 0.8284 s (1.070x); fresh-process A/B (2 runs each) base mean 0.8891 s (0.8874 / 0.8909) vs candidate mean 0.8286 s (0.8229 / 0.8344) = 1.073x (-60.5 ms); a second fresh-process profile run 0.886 -> 0.8141 s (-72 ms, 1.088x). **Quality: bit-identical to production** - real-recording suite (20 clips) candidate vs production max abs diff 0.0 on every clip, worst-clip SI-SDR 42.69 dB vs the fp32 reference (production 42.69, gate PASS), worst LSD 0.26; 9-condition clean-GT suite (`eval_compare.py --run --control`) candidate vs production max abs 0.000 on all 9 clips, all metric deltas 0.000, measured container noise floor 0.0000; 600 s mono/stereo CLI outputs byte-identical (FLAC md5 equal, max abs 0.0). 600 s e2e (real CLI, default context-padded, `--sr 48000 --amp bf16 --out-ext flac`, 2 runs each, main `83ad7e63` vs candidate): mono GPU pass 23.4 / 23.4 s -> 22.9 / 21.9 s (mean 23.4 -> 22.4, -1.0 s, -4.3%; `gpu_only` 22.65 -> 21.65 s); stereo GPU pass 45.7 / 46.6 s -> 43.4 / 43.1 s (mean 46.15 -> 43.25, -2.9 s, -6.3%; `gpu_only` 44.85 -> 41.95 s), stereo wall 70.3 -> 64.05 s mean and cost $0.0378 -> $0.0344 (-9.0%); mono wall is startup-dominated (44.5 / 52.2 s base vs 42.4 / 88.2 s candidate, one container-startup outlier). 9-condition suite isolated GPU 31.50 -> 28.90 s (1.09x), GPU-only RTF 0.0583 -> 0.0535, s per 30 s window 1.750 -> 1.606 s. One kernel per Mamba block replaces `out_proj` of both branches (WMMA bf16, fp32 accumulate, 64×64 tiles), the branch residual adds + flip + concat, `output_proj` (WMMA), LayerNorm + residual and the layout transpose/pad/flip: the old glue was 7.12 ms/block = 213 ms per 30 s window (out_proj 2.62 + branch_add_cat 1.55 + output_proj 0.87 + norm_residual 2.08), `mamba_post` measures 2.05 ms/call = 120.7 ms/window (2 calls per block: time + freq). Block tile (scan batch row j, 64-step sequence tile), 256 threads, 128 regs, 0 spills, 44032 B smem; handles plain mode (last block) and zero-padding rows jp in [J, Lp_next). Rounding matches stock autocast `F.linear` per layout: `out_proj`'s strided transposed input double-rounds the bias (bf16 GEMM result rounded to bf16, then the bf16 bias added in fp32 opmath and rounded again), `output_proj`'s contiguous input fuses the bf16 bias into the fp32 epilogue (single rounding); `out_proj` bias None is supported. Kernel checks vs stock on L40S: y_bf16 765 / 49M diffs (0.0016%, max abs 0.015625 = 1 ulp, mean abs 1.8e-8), y_fp32 max abs 9.5e-7 (fp32 accumulation order only), small case bit-identical, all shapes (time 1501×481, freq 481×1501, plain, small) pass. The new `.so` with `REUSE_MAMBA_POST=0` is bit-identical to the previous `.so` (SI-SDR 165.28 dB, max abs 0.0). `REUSE_MAMBA_POST=0` disables it; falls back to the stock path when the kernel, `REUSE_MAMBA_POST=0`, `REUSE_FUSED_SCAN=0`, the scan pair or the shape (`c == 64`, fp32 residual, bf16 scan outputs) is unsupported. Part of the ~90 ms glue saving is eaten by `mamba_pre` address sensitivity: the candidate holds 4 live ~378 MB buffers vs 3, and `mamba_pre` is ~+21 ms slower (302 -> 323 ms/window). Follow-ups not shipped: eliminate `y_flip` (flip flag in `mamba_pre`, ~17-25 ms/window) and WMMA `x_proj` in `mamba_pre` (~36 ms/window) |

Fresh profile of one 30 s window at 48 kHz, bf16 on the shipped path (L40S
SM89; patched scan + `pad_mode=3` + fused LayerNorm + conv-stack fixes + fused
dt_proj+scan + mega-fused pre-scan kernel + fused conv-stack kernels, Dec
2026): 0.915 s end to end in the same-container A/B (1.100 s before the fused
conv kernels; 1.03 s before them in the REUS-58 container; 0.907 s on current
main `e186a4c1` after the fp32 conv-weight rebuild in #50) - encoder 60 ms,
30 blocks ~830 ms (0.915 s minus the other stages; the older glue_probe
measured 15.9/16.6 ms per block before the mamba_pre and conv-stack kernels,
30 × 32.5 = 975 ms), decoders 25 ms, STFT/iSTFT ~1.3 ms, post 0.9 ms. The
blocks are ~91 % of the window and the scans are most of each block; the
non-scan stages dropped from 516 ms (encoder 325 + decoders 191) to 227 ms
(REUS-57) to 85 ms. One MambaBlock (two scans) at the padded 1536-slot time
length takes 15.9 ms and the freq block 16.6 ms (glue_probe, same-container
before/after: 17.96/18.69 ms -> 15.87/16.62 ms, -12 %; these are older PR #43
measurements, before the mamba_pre and conv-stack kernels). With the fused
post-scan kernel (REUS-76) the same 30 s probe measures 0.8286 s mean
fresh-process (base 0.8891 s, 1.073x; same-container 0.8863 -> 0.8284 s,
1.070x), blocks ~0.72 s.

The remaining structural idea is converting Mamba-1 to the Mamba-2/SSD
(matmul/tensor-core) form, which requires weight conversion + short
distillation (the ONNX port achieved PESQ parity this way). It trades a
small quality risk for potentially large speedups.

Rank candidate configs with `experiments/hillclimb/rex.py`: REX = Q ×
audio-hours / dollar, where Q discounts any quality loss (SI-SDR against the
fp32 reference output, gated at 40 dB). Because REX = Q / (RTF × price), a
change that loses 10 % quality has to save more than 10 % GPU time to pay for
itself. `experiments/eval/evaluate.py` produces the REX rows: it enhances a
fixed benchmark set per config, scores each output against the fp32 reference
output and prints them ready for the metric.

### Benchmark sweep (REX)

All rows in this subsection are pre-kernel L40S (SM89) measurements (stock
path). Every SI-SDR, LSD, PESQ and STOI number here compares the candidate
output against the **fp32 reference output** (48 kHz, 50 % overlap, `--amp
none`), not against clean ground truth; the 40 dB SI-SDR gate is a floor, not
proof of quality parity.

`evaluate.py --run --repeat 3`: 70 s of real speech (two band-limited sermon
clips), one batch per config, each run 3× - the table shows the median wall
time and the worst repeat's score, against the fp32 48 kHz 50 %-overlap
reference.

| config | wall | spend | SI-SDR | high band | REX |
|---|---|---|---|---|---|
| no overlap (30/30) | 26.4 s | $0.045 | 30.92 dB | -2.5 dB | 1.03 |
| 32 kHz bf16 | 29.9 s | $0.053 | 33.77 dB | -2.8 dB | 0.99 |
| default (adaptive, bf16) | 34.9 s | $0.058 | 33.75 dB | -2.8 dB | 0.85 |
| 48 kHz bf16 | 42.1 s | $0.070 | 44.09 dB | +0.0 dB | 0.84 |
| preset fast | 32.4 s | $0.054 | 27.22 dB | -2.4 dB | 0.74 |
| fp32 48 kHz | 54.2 s | $0.092 | 82.53 dB | -0.0 dB | 0.65 |

What it says:

- **bf16 is the right default**: fp32 halves REX for a difference nobody heard.
- **`--sr 0` is not free**: it analyzes each file in the container first
  (`reuse analyze` of the same clips takes 6.6 s locally), which is the
  ~5 s gap to an explicit `--sr 32000` with identical output on band-limited
  content. Be explicit when the content class is known.
- **`--preset fast` is the weakest speed option**: its 12/6 s windows cost more
  SI-SDR (27.2 dB) than the 32 kHz rate alone (33.8 dB) - the preset now keeps
  auto windows (up to 30 s) for exactly that reason: window size does not
  change the pass count at 50 % overlap, so the small windows only cost quality.
- **No overlap tops REX but sits below the 40 dB gate** (30.9 dB): the linear
  quality ramp is lenient down there, so read it as "fastest, needs a
  listening test", not as free.
- **Rate is the known blind spot**: 32 kHz scores 0.84, yet A/B against
  48 kHz on the same material was indistinguishable - the difference is above
  16 kHz, where this content has nothing.

Caveats: two band-limited clips, 70 s of audio per config, one reference;
the wall column still includes ~16 s of container startup. RE-USE is a
universal enhancer (noise, reverb, clipping, codec artifacts, 8-48 kHz,
multilingual - see its model card), so these rankings are proven only for
clean-ish band-limited speech: noisy, reverberant or wideband material may
rank differently, and the benchmark set should gain such clips before its
numbers are treated as general.

A perceptual cross-check of the same outputs (PESQ-WB at 16 kHz and STOI at
10 kHz against the fp32 reference output; no extra GPU time) agrees with the ranking and
is kinder than the 40 dB gate: fp32 and 48 kHz bf16 sit at PESQ's ceiling
(4.64, STOI 1.0000), 32 kHz and the adaptive default at 4.61 / 0.9994, no
overlap at 4.57 / 0.9987, the fast preset at 4.56 / 0.9990. No overlap's worst
error frame (0.04x the reference energy) is no larger than the default's
(0.03x) and is not at a window boundary - so its 30.9 dB SI-SDR is strictness,
not an audible seam. PESQ was designed for codec degradations, not enhancement
artifacts, so treat it as corroboration: a 0.07 MOS spread is well under the
~0.2 MOS usually cited as noticeable.

Harder material (one run each, the same six configs over 230 s: the two
sermons plus noisy, reverberant, clipped and 16 kbps-codec variants of the
40 s clip) reorders the top and vindicates the content caveat: 48 kHz bf16
leads at REX 1.00, then 32 kHz 0.76, the fast preset 0.72, the adaptive
default 0.64, fp32 0.59 and no overlap last at 0.50 - SI-SDR 38.0 / 20.1 /
20.1 / 20.1 / 84.8 / 10.1 dB (worst clip). Two reads: overlap matters far
more on degraded audio (no overlap scores ~28 dB below 48 kHz bf16, versus
~13 dB on the clean set), and the fast preset now scores exactly like
explicit 32 kHz - the auto-window fix - so its remaining gap is the rate
itself. The 32 kHz rate is the content-dependent one: free on band-limited
speech, a real high-band loss once the input has content up to 10-15 kHz.

Real multilingual material (Wikimedia Commons spoken articles - English
44.1 kHz mono, Russian and Chinese 48 kHz stereo, 170 s; one run each):
32 kHz bf16 tops REX at 1.26, then 48 kHz 1.16, the fast preset 1.07, no
overlap 1.02, fp32 0.70 and the adaptive default last at 0.69 (SI-SDR 32.0 /
45.0 / 32.0 / 24.9 / 84.2 / 25.8 dB). The default is the surprise: it is
slower than explicit 48 kHz (the per-file analysis pass) and scores below
explicit 32 kHz - on the 44.1 kHz clip it processes at 44.1 kHz, a different
path from the 48 kHz reference. Explicit rates win on both axes; adaptive is
for when the content is unknown. 32 kHz loses 4 dB above 12 kHz here - a real
loss on wideband material - yet still bought the best value.

## What "under one minute" would take

For a 10-minute file on L40S (SM89, sm_89 custom kernels) the GPU pass is
already under a minute: **37.4 s** (GPU-only RTF 0.062, 30 s / 25 %),
**25.1 s** with the balanced context default (GPU-only RTF 0.042, 30 s / 22 s
hop, 1.364 passes; 23.4 s with the REUS-74 2 s context) and **19.4 s** with no
overlap (hop = window, GPU-only RTF 0.032). End-to-end wall on ephemeral
`modal run` is now **43.3 s** (RTF 0.072) for the balanced context mono file
(44.6 s / RTF 0.074 with the REUS-74 2 s context on current main `510931a1`;
stereo 71.8 s, RTF 0.120; with the REUS-77 wall-overhead changes the
REUS-74 config measures 44.3 s mono / 66.2 s stereo, 4-run means), **57.4 s** (RTF 0.096) for the 25 %-overlap mono
file with the pipeline-efficiency integration (production on current main
`bc0351d1`: 77.0 s, RTF 0.128; pre-integration baseline 69.0 s, RTF 0.115) and
**49.8 s** (RTF 0.083) with no overlap (pre-integration). The remaining ~18 s
of the context-padded mono wall is Modal startup + the 20.45 MB FLAC upload
(the 57.6 MB WAV transcode is overlapped with `app.run()` since REUS-77),
decode (~0.3 s) and the overlapped encode + result transfer (chunks start ~3.2 s into the pass; post-GPU tail ~0.04 s). A
snapshot-restored deployed app (4 s startup) would put the context-padded run
at ~31 s end-to-end, the no-overlap run at ~31 s and the 25 %-overlap run at
~38 s. For 1-minute inputs it is already comfortably achieved. (The 600 s runs
were measured on `bcb68882` / `bc0351d1` at 0.915 / 0.907 s per window; the
integrated same-container A/B on `bc0351d1` measures 0.899-0.918 s per
window.)

## Batches and GPU choice

A batch of N files in one container pays the startup once: measured on L40S,
2 files (30 s + 12 s of audio) took 25 s end to end versus ~55-60 s as two
separate runs. Steady-state GPU cost per audio second is unchanged, so bulk is
strictly cheaper than N runs - and quality is identical (same model and
settings per file). The shipped CLI packs files into groups bounded by
`REUSE_BATCH_MB` (default 256 MB of input per container call; 0 = one file per
call) and sends each group to one `run_batch` call, so the container stays
warm across the files it holds. Results stream back in 8 MB chunks from disk
on the container.

`--parallel N` runs each file as its own streamed `run_stream` call on a
bounded thread pool of N workers (`max_containers=N`, capped at 10 - Modal's
Starter plan allows 10 concurrent GPUs). A slow file never blocks the others
and memory stays bounded by N files, but every extra container pays its own
startup, so parallel is faster, not cheaper per file. The wall-time gain
depends on how even the durations are: measured on L40S about 1.0x-1.5x on
skewed durations, better on uniform batches - not N-fold.

GPU choice does not change with batching. Cost per audio-hour at the measured
configs: L40S (SM89, sm_89 custom kernels) $0.124 (mono, 25 % overlap, Dec 25
kernels; ≈ £0.097), H100 $0.56, L4 $1.24, A100-40GB $1.24 (the H100/L4/A100
rows predate the kernel work and are not re-measured; H100 SM90 and A100 SM80
fall back to the stock path, L4 is SM89 and loads the custom kernels); the
default stereo 48 kHz context-padded config is 0.096 × 0.682 × $1.99 ≈
$0.13/audio-hour GPU-only (≈$0.14 with the 1.05 CPU/RAM factor, calibrated
`RTF_48K` constant; the 50 % overlap config is 0.096 × $1.99 ≈
$0.19/audio-hour). L40S stays the value pick; H100 costs ~2x as much and falls
back to the stock path (the sm_89-only kernels do not load on sm_90).

## Startup / cold start

What the container does before it can enhance anything: import torch + mamba_ssm,
load the 38 MB checkpoint, initialize CUDA, JIT the fused kernels, select cuDNN
plans (heuristic; `benchmark=False` since REUS-75).
Changes made to cut that down:

| change | why |
|---|---|
| one enhancer for all precisions (`amp` is per-call, not per-model) | the bf16 path used to load a **second** copy of the model |
| memory snapshot: load imports + weights in `@modal.enter(snap=True)` | imports + weight load are skipped on most boots |
| weights `copy=True` in the image | no per-boot upload of the checkpoint |
| `cpu=2.0` on the GPU class | default grant is 0.125 cores; ffmpeg decode/encode + OLA run on CPU |
| `scaledown_window=10` | the default 60 s idle window bills an L40S at full rate between requests |
| `_import_mamba()` stub package + meta-device Mamba init (REUS-77) | skips `mamba_ssm`'s top-level imports (transformers, 307 modules, ~0.6 s) and the random init of the Mamba blocks the checkpoint overwrites (~1 s); cold load in the probe 4.45/3.48 s → 3.14/3.14 s |
| one meta Mamba prototype per shape + `copy.deepcopy` (REUS-103) | constructing all 120 fused Mamba modules spent ~0.5-1 s in Python/meta dispatch; `CudaEnhancer` init on ephemeral L40S 1.96 s → 1.50 s (two runs 1.494 / 1.496 s) |
| `_import_mamba()` reuses its stub package on repeat calls (REUS-103) | a second `CudaEnhancer` in the same process used to hit `from mamba_ssm import Mamba` on the stub and silently fall back to the pure-torch loop (~100x slower); it now gets the same fused kernels |

Measured on L40S (SM89, pre-kernel stock path), 30 s stereo clip at 48 kHz,
fp32:

| path | wall | of which startup |
|---|---|---|
| `modal run` before (two-model load) | 32.2 s | ~20 s |
| `modal run` after (single enhancer; snapshots off for ephemeral apps) | 29.4 s | ~17 s |
| deployed, CPU snapshot only: first hit | 36.1 s | ~20.5 s |
| deployed, CPU snapshot only: restored hits | 26.9 / 25.7 s | ~11-12 s |
| deployed, **GPU snapshot** (alpha): first hit | 31.5 s | ~21 s |
| deployed, GPU snapshot: restored hits | 14.6 / 14.6 s | ~7 s |

GPU memory snapshots capture the CUDA context and compiled kernels as well, so
restored containers start much faster - and the first window itself is faster
too (cuDNN plan selection and kernel JIT already happened inside the snapshot): the
30 s clip's job time dropped from ~15 s to ~7.8 s. Memory snapshots only apply
to deployed apps: `modal deploy modal_app.py`, not `modal run` (deploying is
disabled by default: reuse-server is local-only). The jobs Dict
and the results Volume expire entries older than 7 days on each run.

Direct measurement (Dec 2026, L40S, 2 s / 384 KB file, `run_stream` call ->
first container event; the ~7 s figure above was inferred from wall minus job
time):

| path | call -> first event | notes |
|---|---|---|
| ephemeral `modal run` | 8.76 s | process launch -> first event 12.39 s including `app.run()` 3.51 s; 3 MB CLI batches imply ~10-11 s |
| deployed GPU snapshot: first hit | 10.50 s | creates the snapshot; call -> end 11.66 s |
| deployed GPU snapshot: restored hits | 1.77 s / 3.92 s | total calls 2.89 s / 5.11 s; deploy 2.96 s cached |

Profile on ephemeral `modal run` (REUS-102, L40S SM89, 600 s mono 48 kHz
FLAC, `--sr 48000`, 30 s / 22 s / 4 s context = 27 windows): the container's
module import + enhancer init (`CudaEnhancer`, 38 MB checkpoint, fused kernel
load) is 2.15 s and the 1 s warmup call 1.09 s on top of the Modal boot /
dispatch (~3 s for a trivial call); the job is 23.7 s = 0.6 s input
write + ffprobe + decode, `gpu_pass_s` 23.1 s (enhancer calls 22.7 s -> 0.38 s
pipeline overhead) and a 0.06 s encode tail, with the output streamed during
the pass (first chunk at 2.3 s). The auto-rate default (`--sr 0`) also ran
`analyze(src)` with its default `speech=True`, which cost 6.55-7.75 s of CPU
locally on the 600 s file versus 2.75-3.10 s with `speech=False`; the
pipeline only uses `sample_rate` / `bandwidth_hz` from it, so both
`process_audio` and `process_audio_stream` now pass `speech=False` (same
chosen rate, identical output). Fewer passes than 27 windows would need a
hop above 22 s, i.e. context below 4 s, which REUS-78 measured failing the
LSD tolerance (wideband/reverb +0.168..+0.358), so the 30 / 22 / 4 default
is unchanged. The remaining auto-rate cost in `analyze()` was the 60-band
density loop (one boolean-mask pass over the whole 2.88M-bin spectrum per
band, ~55 ms of the ~207 ms wall on that 600 s file); each band is a
contiguous rfft-bin range, so it now sums one slice per band using the same
bin boundaries as the digitized `rfftfreq` grid (bit-identical bandwidth on
the 9-condition clips and the real 20-clip suite): median on the same 600 s
file dropped from **206.7 ms wall / 156.0 ms CPU** to **143.0 ms / 91.7 ms**
(idle M-series, `speech=False`).

Follow-up init trim (REUS-103, `CudaEnhancer` on ephemeral L40S, same probe
shape): `CudaEnhancer` init **1.96 s → 1.494 / 1.496 s** (deepcopying one
meta-device Mamba prototype per shape instead of building 120 modules; the
isolated loop cost 1.0 s vs 0.039 s for 119 deepcopies, and a deterministic
4 s probe output hash is byte-identical before and after). A second `CudaEnhancer`
in the same process now reuses the `mamba_ssm` stub and stays on the fused
path (`use_fused`/`patched_scan` True, init 0.24 s, identical output hash);
previously it fell back to the pure-torch loop. The 1 s `load()` warmup was
kept: removing it only moves its ~0.8 s process-global cuDNN/kernel setup to
the job's first window (net saving ~0.1-0.2 s) and the deployed snapshot needs
it. Weight loading (38 MB safetensors: 0.034 s CPU read + 0.034 s `.to(cuda)`)
is faster via CPU than `load_file(..., device="cuda")` (0.158 s), so it stays.

`STARTUP_S = 16` stays a conservative upper bound for `modal run` (REUS-14's
21.3 s included a 55 MB upload); the deployed snapshot constant is 4 s.
`scaledown_window=10` idle billing is not in the model: the deployed app's 3
calls were active ~19.4 s but billed L40S-equivalent 52.6 s (two ~10 s idle
periods plus stop overhead).

### Deployed snapshot path (`reuse deploy` + `--deployed`) - disabled by default

reuse-server is local-only and never meant to be deployed. `reuse deploy`
refuses unless `REUSE_ALLOW_DEPLOY=1` is set explicitly; `modal deploy` is
blocked the same way. `reuse deploy --stop` still stops an existing deployment.
If a deployment already exists, `reuse deploy` runs `modal deploy modal_app.py`
(prints the app id and URL; `reuse deploy --stop` stops it). With `--deployed`
or `REUSE_DEPLOYED=1` the CLI calls `modal.Cls.from_name("reuse-server",
"Enhance")` instead of the ephemeral `with app.run()` context, so the GPU
memory snapshot applies to single-file runs, serial batches and `--parallel`.
L40S single/serial runs use the base class (one shared snapshot); `--parallel`
and `--gpu H100` use a `with_options` variant. If the app is not deployed or
unreachable (NotFound/connection error), the run prints one note and falls back
to the ephemeral path. The cost model uses the deployed snapshot startup
constant (4 s) instead of `STARTUP_S` (16 s) for deployed dry runs and batch
summaries, and both note that a deployed app also bills up to 10 s scaledown
idle after its last call.

### Deployed web console (`reuse deploy --web`) - disabled by default

The deployed console is disabled by default and not intended for use;
reuse-server is local-only. Use `reuse web` on `127.0.0.1` instead. If you
explicitly opt in with `REUSE_ALLOW_DEPLOY=1`, `reuse deploy --web --token
TOKEN` (or `REUSE_WEB_TOKEN=... reuse deploy --web`) deploys the same
`web/index.html` console as a Modal web endpoint alongside the GPU snapshot
app. The `web` function is CPU-only (FastAPI ASGI) and requires the token on
every route except `/health`: the token is compared in constant time (`SHA-256`
+ `hmac.compare_digest`), accepted via `X-Reuse-Token`, `Authorization:
Bearer`, `?token=` or the `reuse_token` cookie, and the server refuses to serve
(`503`) when `REUSE_WEB_TOKEN` is not configured. Plain `reuse deploy` without
a token leaves the console disabled. The endpoint is public - keep the token
secret and stop the app with `reuse deploy --stop`.

Single jobs write `/results/{job_id}.{ext}`; deployed batches upload inputs to
`/results/batches/{batch_id}/in/`, run one `Enhance.run_web_batch` call on one
GPU container, and write outputs to `/results/batches/{batch_id}/out/`,
committing the `reuse-results` Volume after each file. YouTube downloads run
in a CPU `yt_fetch` function into `/results/yt/{ingest_id}/` via
the shared `youtube.py` adapter (yt-dlp is installed in the image). Job/batch/download
records live in Modal Dicts (`reuse-jobs`, `reuse-batches`, `reuse-ingests`),
so results and status survive web or GPU container restarts. See
[`docs/web-console.md`](web-console.md) for the API, security notes and
verification.

Measured deploy check (Dec 2026, L40S, 1 s mono 16 kHz WAV): deploy 37.7 s
first (new yt-dlp image layer) and 4.6 s redeploy; unauthenticated requests
`401`, `/health` `200`, authenticated page/status `200`; single job 1.5 s
container elapsed (12.5 s wall, cold start) and one-file batch 1.4 s container
elapsed (7.0 s wall, warm container), both 8,456-byte FLAC results; old job and
batch results still served after redeploy; app stopped with `reuse deploy
--stop`. Actual Modal billing report: $0.01889847 for the deploy-check app
plus $0.00005151 for the CPU-only redeploy verification (total $0.01894998,
within the $0.03 budget).

Measured on a fresh deployment (Dec 2026, 2 s / 384 KB files, L40S): deploy
3.53 s (cached image); a single-file call took 11.7 s wall (10.4 s call ->
first event), a serial batch of two files 12.7 s wall (11.0 s to first event),
a repeat batch 15.8 s wall (13.6 s to first event), and a base-class call
18.5 s wall (17.2 s to first event). All four calls logged "Creating GPU
memory snapshot" - Modal snapshots are per worker type, so the first few
invocations of a fresh deployment can each create one; the 4 calls plus stop
billed $0.064 (including scaledown idle). REUS-29's run on a deployment whose
worker type already had a snapshot restored in 1.77 s / 3.92 s call -> first
event, and its 3 calls plus stop billed $0.029 (including two ~10 s idle
periods) versus $0.0049 for one ephemeral startup call.

## Quality notes for the server path

- Whole-file single pass when it fits in VRAM → exactly the HF Space behaviour.
- Same STFT scaling, mean downmix, sweep-artifact fix, and overlap-add engine
  as the offline engine (shared `reuse_core` package).
- The port is numerically verified against NVIDIA's ONNX export output
  (100 dB waveform SI-SDR); on CUDA the original fused kernel is used directly.
- Defaults: per-channel stereo (`mono=False`), bf16 compute, context-padded
  chunks (30 s window, 4 s context each side, 8 s crossfade, balanced edge
  keeps; an explicit `--hop` selects Hann overlap-add), output restored to the
  source rate.
  `--amp none` switches to exact fp32
  (~12 % slower; the bf16 and fp32 outputs are 44.3 dB SI-SDR apart, measured
  on L40S SM89 pre-kernel; listening tests on the sermon found no difference),
  `--mono`/`--window`/`--hop` override the rest.
- Quality metrics in this doc compare against the **fp32 reference output**
  (48 kHz, 50 % overlap, `--amp none`) unless stated otherwise; "vs base bf16"
  / "vs stock bf16 output" numbers compare against the previous production
  bf16 output. The 40 dB SI-SDR gate is a floor, not proof of quality parity.

### Estimate model

The constants below are L40S (SM89) measurements calibrated to the Dec 26-27
sm_89 kernels (#96 + #100, see the headline table); the old pre-kernel
stock-path numbers were more than 2x slower. The dry run, the batch summary
and the audit script share `batch_cost.py`:

    gpu_s  = audio_s * rtf_at(rate) * passes * amp_factor * overlap_factor(window, hop, duration)
    cpu_s  = files * 1.2 + audio_s * CPU_S_PER_AUDIO_S[ext]
    cost   = price_seconds(gpu_s + cpu_s + STARTUP_S * containers, gpu)
    wall   = sum over groups of STARTUP_S + max(longest file, group work / min(parallel, group size))

- `RTF_48K = {48000: 0.096, 32000: 0.070, 24000: 0.051, 16000: 0.033}` GPU
  seconds per stereo audio-second at L40S (SM89), bf16, 50 % overlap,
  calibrated to the Dec 26-27 sm_89 kernels. Measured production on current
  main `17ad3df5`: 600 s stereo at the default context-padded 30/22 windowing
  takes a 39.5 s GPU pass (0.066 GPU-only RTF = 0.682 of the 50 % table ->
  0.096 stereo at 50 % overlap); 600 s mono takes a 19.8 s GPU pass (0.033
  GPU-only, matching `MONO_FACTOR = 0.5`). The old pre-kernel measurement on
  a warm container (48 kHz stereo, auto 30/15 s windows, two FLAC items) was
  **0.317** steady state (0.314 from progress events), **0.327** including
  per-file decode + FLAC encode. The other rates keep the ~0.73 / 0.53 /
  0.34 ratios of 48 kHz.
- Channels run sequentially (`pipeline.py` loops per channel), so per-channel
  cost is linear: `passes = 0.5` for a mono output, a mono file or identical
  channels (`MONO_FACTOR`), else `channels / 2` stereo passes (the table is
  stereo). A 5.1 file is 3x stereo unless its channels are identical.
- `--amp none` is `AMP_FACTOR_NONE = 1.12` (measured 0.515 -> 0.461 single
  pass, ~12 %). With no explicit hop the default is context-padded chunks
  (window W, context C = min(4 s, W/4) each side, hop W - 2C): a 30 s window
  has a 22 s hop, 1.364 passes = 0.682 of the 50 % table. An explicit hop
  selects Hann overlap-add and scales linearly with `(window / hop) / 2`
  relative to the measured 50 % overlap (floor 0.1). A file whose duration
  fits in one window (including the automatic window for files up to 30 s)
  runs one exact pass, so its overlap factor is 0.5.
- Per-file CPU/encode: `FIXED_FILE_S = 1.2` s + `CPU_S_PER_AUDIO_S` per
  audio-second - wav 0.0015, flac 0.0025, mp3 0.010, m4a 0.013, mp4 0.010,
  opus 0.010, ogg 0.0025. Measured: 1.5 s for a 30 s FLAC file, 2.5 s for
  240 s (~1.2 s fixed + ~2.5 ms/audio-s); m4a/mp3 encodes are ~3-4x slower
  than FLAC.
- `STARTUP_S = 16` s per container call (`modal run`; a conservative upper
  bound). Measured call -> first container event: 8.76 s ephemeral with a
  384 KB upload (12.39 s from process launch including `app.run()` 3.51 s;
  3 MB CLI batches imply ~10-11 s), and 21.3 s in REUS-14 including the
  54.9 MB upload. A deployed app with GPU snapshots restores in 1.77-3.92 s
  call -> first event (first hit 10.50 s while creating the snapshot; deploy
  2.96 s cached); the deployed snapshot constant is 4 s. The model keeps 16 s
  as the container constant and prices upload through the container count.
  With `--deployed` / `REUSE_DEPLOYED=1` the dry run and the batch summary
  use the 4 s deployed constant instead of 16 s (and note the 10 s scaledown
  idle). A container is reused for the files it holds in a group, so startup
  is billed per container (`STARTUP_S * sum(min(parallel, group size))`), not
  per file. `scaledown_window=10` idle billing is not in the model: a
  deployed app stays billed for up to 10 s after its last call (measured 3
  calls active ~19.4 s, billed L40S-equivalent 52.6 s).
- `price_seconds(container_s, gpu) = container_s / 3600 * GPU_PRICE[gpu] *
  CPU_RAM_FACTOR` with `GPU_PRICE = {"L40S": 1.99, "H100": 4.29}` and
  `CPU_RAM_FACTOR = 1.05` (CPU/RAM while the container is up).
- Output size: `GB_PER_HOUR` for 2-channel 48 kHz - wav 1.38, flac 0.38,
  mp3 0.06, m4a 0.06, mp4 0.09, opus 0.06, ogg 0.06 - scaled by `channels / 2`
  and, for wav/flac/ogg, `rate / 48000`; a warning fires above
  `OUTPUT_WARN_GB = 20` GB.
- The batch runner prices measured container-seconds instead of the model:
  serial is each call's wall (at least its last server `elapsed` +
  `STARTUP_S`), parallel is each call's spawn-to-result wall (at least server
  `elapsed`/`gpu_s` + `STARTUP_S`); a parallel call that reuses an idle
  container within `SCALEDOWN_S = 10` s is billed its measured wall instead of
  a second startup. Retries add their own call. `containers` counts container
  calls; `distinct_containers` counts containers started (cold starts,
  matching the dry-run's `containers`).
- **Not in the model**: a cold single-file run also pays a one-off kernel JIT
  (the old ~5-8 s figure included cuDNN autotuning, which is disabled since
  REUS-75; kernel JIT remains), which disappears once the kernels are warm -
  batch runs and later files don't pay it. The estimate is a steady-state
  figure, so the very first file of a cold run can take that much longer.

Check against the measurement (pre-kernel L40S): the 30 s + 240 s FLAC run
predicts `270 * 0.31 + (2 * 1.2 + 270 * 0.0025) + 16 = 102.8 s` versus 108.89 s
measured (+5.9 %, the residual is the 55 MB upload and 36 MB download).

### Calibration from real runs

Every finished `.reuse-batch.json` entry records the measured per-file `gpu_s`
and `audio_s` alongside the bucket it ran in (`rate`, effective `channels`,
`amp`, `overlap`, `cpu_s`; additive fields, old manifests still read). The
batch `--json` summary adds `estimated_gpu_seconds` (the model's prediction
for the files in the run, GPU + CPU/encode seconds so it matches measured
`gpu_seconds`), `estimated_model_gpu_seconds`, `estimated_cpu_seconds`,
`estimate_ratio` (measured `gpu_seconds` / `estimated_gpu_seconds`, 0 when
unknown), `gpu_only_seconds` (measured `gpu_seconds` minus recorded per-file
`cpu_s`), `cpu_seconds` (measured CPU/encode seconds), `rtf_gpu`
(`gpu_only_seconds` / `audio_seconds`) and `distinct_containers` (containers
started; `containers` counts calls). Separating GPU-only time from per-file
CPU/encode time keeps short clips honest: startup and CPU work dominate a
few-second clip, so `rtf` (which includes them) is much higher than the
steady-state RTF table while `rtf_gpu` and `estimate_ratio` show the model's
accuracy. `--loudness` / `--true-peak` are local post-processing after the GPU
pass and are not part of the GPU cost estimate.

`reuse calibrate [DIR] [--json]` is the offline feedback loop: it scans
`.reuse-batch.json` manifests under DIR (default `./enhanced` if it exists,
else cwd), aggregates actual `gpu_s` / `audio_s` by bucket, compares actual RTF
with `batch_cost.rtf_at` (scaled by `channels / 2` or `MONO_FACTOR`, by
`AMP_FACTOR_NONE`, and by the recorded `overlap`; the recorded `cpu_s` is
subtracted from the server's per-file `gpu_s` when present so actual RTF is
GPU-only), and prints a table (bucket, files, audio hours, actual RTF, model
RTF, ratio, suggested RTF) plus suggested `RTF_48K` constants normalized to
stereo bf16 and weighted by audio-seconds. It needs no GPU or network; old
manifests without actuals are skipped and counted, and no usable data prints
"no data" and exits 0 (a missing DIR exits 2). It never edits `batch_cost.py`
automatically - update `RTF_48K` by hand after reviewing the suggestion.

### Cost of the default settings (from the measured RTF table)

All rows are L40S (SM89) with the Dec 26-27 sm_89-only custom kernels (#96 +
#100); the `RTF_48K` baseline is calibrated to the measured production runs
(600 s stereo GPU pass 39.5 s at the default context-padded 30/22 windowing =
0.066 GPU-only RTF, 0.682 of the 50 % table -> 0.096 stereo at 50 % overlap;
600 s mono GPU pass 19.8 s = 0.033 GPU-only, matching `MONO_FACTOR = 0.5`). The
other baseline rows apply the measured factors from `batch_cost.py`:
mono/identical channels 0.5x (channels run sequentially), 32 kHz 0.73x
(0.070 / 0.096), `--amp none` 1.12x. The context-padded default (30 s window,
4 s context each side, 22 s hop) prices at 0.682 of the 50 % table (0.065
stereo 48 kHz, 0.033 mono) and is measured on current main `17ad3df5`: 37.62 s
/ $0.0217 mono, 63.42 s / $0.0367 stereo (real CLI, 2 runs each; GPU pass
19.8 s mono, 39.5 s stereo). Wall and cost include 16 s startup and per-file
CPU (1.2 s + 2.5 ms/audio-s for FLAC) for a single 10-min file. The 16 s startup is conservative: measured
ephemeral startup is 8.8-11 s and a snapshot-restored deployed app is 1.8-3.9 s
call -> first event (plus up to 10 s scaledown idle billing after the last
call); with `--deployed` / `REUSE_DEPLOYED=1` the estimate uses the 4 s
deployed snapshot constant instead.

| config | RTF | 10-min file | cost |
|---|---|---|---|
| context-padded default (balanced edges, 4 s context), mono, 48 k, bf16 | 0.033 GPU-only / 0.063 wall (measured Dec 27, L40S SM89 custom kernels, real CLI on current main `17ad3df5`) | 19.8 s GPU / 37.62 s wall | $0.012 GPU-only / $0.0217 end-to-end |
| context-padded default (balanced edges, 4 s context), stereo, 48 k, bf16 | 0.066 GPU-only / 0.106 wall (measured Dec 27, L40S SM89 custom kernels, real CLI on current main `17ad3df5`) | 39.5 s GPU / 63.42 s wall | $0.023 GPU-only / $0.0367 end-to-end |
| old default: mono, 48 k, bf16, 25 % overlap | 0.062 GPU-only / 0.096 wall (measured Dec 25, L40S SM89 custom kernels, integrated pipeline on `bc0351d1`; production 0.128 wall) | 37 s GPU / 57.4 s wall (production 77.0 s) | $0.021 GPU-only / $0.033 end-to-end (production $0.045) |
| context-padded default (balanced edges, 4 s context), mono, 48 k, bf16 - Dec 25 | 0.042 GPU-only / 0.072 wall (measured Dec 25, L40S SM89 custom kernels, real CLI on the REUS-78 branch) | 25.1 s GPU / 43.3 s wall | $0.015 GPU-only / $0.024 end-to-end |
| context-padded default (balanced edges, 4 s context), stereo, 48 k, bf16 - Dec 25 | 0.076 GPU-only / 0.107 wall (measured Dec 25, L40S SM89 custom kernels, mamba_post + REUS-78) | 45.5 s GPU / 64.05 s wall | $0.027 GPU-only / $0.034 end-to-end |
| context-padded default (REUS-74, 2 s context), mono, 48 k, bf16 | 0.039 GPU-only / 0.074 wall (measured Dec 25, L40S SM89 custom kernels, integrated pipeline on `510931a1`) | 23.4 s GPU / 44.6 s wall | $0.014 GPU-only / $0.023 end-to-end |
| context-padded default (REUS-74, 2 s context), stereo, 48 k, bf16 | 0.076 GPU-only / 0.120 wall (measured Dec 25, L40S SM89 custom kernels, integrated pipeline on `510931a1`) | 45.5 s GPU / 71.8 s wall | $0.027 GPU-only / $0.039 end-to-end |
| `RTF_48K` baseline: stereo, 48 k, bf16, 50 % overlap | 0.096 (calibrated to the Dec 26-27 kernels) | ~58 s GPU / ~76 s wall | ~$0.045 |
| `RTF_48K` baseline, mono source | 0.048 (model) | ~29 s GPU / ~48 s wall | ~$0.028 |
| `RTF_48K` baseline + `--sr 0` (32 k for band-limited input) | 0.070 | ~42 s GPU / ~61 s wall | ~$0.035 |
| same, mono source | 0.035 | ~21 s GPU / ~40 s wall | ~$0.024 |
| 24 kHz stereo | 0.051 | ~31 s GPU / ~50 s wall | ~$0.029 |
| 16 kHz stereo | 0.033 | ~20 s GPU / ~39 s wall | ~$0.023 |
| exact fp32 (`--amp none`), stereo, 48 k, 50 % | 0.108 | ~65 s GPU / ~83 s wall | ~$0.048 |

`--sr 0` sends band-limited input to 32 kHz (`recommend_sr`), which the BWE
analysis showed is not audibly different from 48 kHz - so it is the cheapest
configuration with no audible loss.

## Quality eval harness (`scripts/eval_quality.py`)

`scripts/eval_quality.py` is the first-class quality gate for changes to the
enhancement path (kernels, autocast, overlap, rates). It wraps
`experiments/eval/evaluate.py` (metrics and the Modal batch call) and
`experiments/hillclimb/rex.py` (REX) without modifying either:

```bash
python scripts/eval_quality.py --list       # reference set, configs, gate (free)
python scripts/eval_quality.py --selftest   # metric math, manifest and gate logic (free)
python scripts/eval_quality.py --run        # real Modal GPU run (spends GPU time)

python scripts/fetch_eval_suite.py          # fetch/build the real-recording suite (free)
python scripts/eval_quality.py --suite real --list   # 20 real clips, sources, licenses (free)
python scripts/eval_quality.py --suite real --run    # real-recording gate on Modal (~$0.05)
```

`--run` enhances a small fixed reference set twice on Modal: once with the fp32
reference config (`--sr 48000 --amp none --window 30 --hop 15`) and once with
the candidate config (default `48 kHz bf16`, i.e. `--sr 48000`). Each output
is scored against the **fp32 reference output** with SI-SDR (higher is better)
and log-spectral distance, LSD (lower is better; mean over frames of the RMS dB
difference between the 20*log10 magnitude spectra of the mono mixes, each frame
floored 60 dB below its own peak). Every SI-SDR/LSD/REX number compares the
candidate output against the fp32 reference output (48 kHz, 50 % overlap,
`--amp none`), not against clean ground truth; the 40 dB gate is a floor, not
proof of quality parity. The worst clip's SI-SDR is the gate value: the script
prints the REX table and exits non-zero when it is below the 40 dB gate
(`--gate` overrides it). `--json` prints one machine-readable object with the
per-clip scores, worst SI-SDR/LSD, REX, the candidate run's measured
`gpu_seconds` (used for REX, not wall `seconds`), total wall `seconds` and
spend.

The built-in reference set is generated deterministically (two short clips: a
mono speech-like harmonic/formant signal and a stereo wideband speech-like
clip with high-band hiss), so the gate works in a fresh checkout without the
gitignored benchmark MP3s. Pass `--clips FILE...` to score real speech instead
- e.g. the `experiments/eval/evaluate.py` benchmark clips or a noisy/wideband
set. REX on the tiny built-in set is dominated by container startup (a few
seconds of audio against a full container call), so use longer `--clips` when
comparing REX between configs. A built-in-set run makes two small Modal calls
and cost ~$0.02 in the Dec 2026 measurement on L40S (SM89) (48 kHz bf16 vs
fp32 reference output: 46.6 dB mono, 46.2 dB stereo, LSD 0.05 / 0.07 dB).

The gate is a fidelity check against the fp32 reference output, not an
absolute quality score: a candidate that changes the bandwidth (32 kHz on
band-limited speech) or the adaptive default can score below 40 dB even when
the difference is inaudible above 16 kHz - use `experiments/eval/evaluate.py`
and a listening test for those. For speed knobs (bf16, overlap, kernels)
48 kHz bf16 measures ~44 dB against the fp32 reference output, comfortably
above the gate.

### Real-recording suite (`--suite real`)

The built-in set is two generated clips; the held-out real-recording suite in
[`scripts/eval_suite.json`](../scripts/eval_suite.json) is the broader gate
Timmy asked for: 20 real recordings, 157.9 s, covering clean (3), noisy (4,
including a real in-car recording), reverberant (3, real OpenSLR 28 RIRs),
clipped (2), multilingual (6: French, German, Spanish, Italian, Hindi,
Japanese) and wideband (2: 48 kHz Commons spoken Wikipedia and 44.1 kHz
LibriVox) speech. Sources are license-clean public recordings (LibriSpeech
CC BY 4.0, DNS-Challenge CC BY 4.0, LibriVox public domain, Wikimedia Commons
CC BY-SA 4.0, OpenSLR 28 RIR/noise Apache 2.0) with SHA-256 checksums;
`scripts/fetch_eval_suite.py` downloads and verifies them and applies the
deterministic transforms into the gitignored `eval_clips/`. Full provenance,
licenses, the measured per-clip table and the held-out policy are in
[docs/quality.md](quality.md).

Measured 2026-12-25 on L40S (SM89), main `6a2bf5e2` plus the suite branch,
candidate = production `48 kHz bf16` vs the fp32 reference output: **PASS**,
worst-clip SI-SDR **42.46 dB** (`reverb-librispeech-large`, reverberant
condition), worst LSD **0.26 dB** (`noisy-real-car`), REX **4.34** (Q 1.00,
18.3 s GPU for 157.9 s audio), **$0.0538** total (reference $0.0337 +
candidate $0.0201). Worst by condition: reverberant 42.46 dB, clean 43.71,
clipped 43.72, multilingual 43.93, wideband 44.45, noisy 44.93. All 20 clips
passed the 40 dB gate; the far-field RIR clips are the closest to it.
`--compare-production` runs production alongside a different candidate and
scores candidate vs production directly; `--save-samples DIR` saves input,
fp32 reference, candidate and production WAVs plus `listening.md` for a
listening comparison. Every SI-SDR/LSD number compares outputs against the
fp32 reference output (or production output for the vs-production columns),
not against clean ground truth; the 40 dB gate is a floor, not proof of
parity.

## Comprehensive quality and performance comparison (`scripts/eval_compare.py`)

`scripts/eval_quality.py` is the fast fp32-vs-candidate gate. The
comprehensive harness (`scripts/eval_metrics.py` + `scripts/eval_compare.py`,
documented in [docs/quality-evaluation.md](quality-evaluation.md)) compares a
candidate directly against the current production implementation on the same
held-out recordings, conditions and settings: SI-SDR, LSD, STOI, PESQ,
high-band delta, max abs diff and SNR, each labelled with the reference it
compares against (clean ground truth, fp32 reference output or production
output), with worst-case clips, per-condition breakdowns, listening samples
(production vs candidate WAVs, notes template and an A/B player) and a parity
verdict. The 40 dB SI-SDR guardrail against fp32 is a floor, not proof of
parity; the overall verdict is `pass` only when objective parity passes and
the listening notes are signed off.

Isolated GPU/window numbers (`gpu_seconds`, GPU-only RTF, s per 30 s window)
are reported separately from real end-to-end CLI time and cost (wall seconds,
startup/upload/decode/encode/transfer overhead, $ per audio-minute/hour).

Validation runs on L40S, Dec 25 2026, main e186a4c1 (8 clips x 4 s synthetic
TTS speech: en/it x clean/noisy/reverb/clipped, 48 kHz mono, with clean ground
truth; ~$0.13 total Modal spend across the validation and control runs):

| run | GPU pass | GPU-only RTF | CLI wall | cost | $/audio-min | $/audio-hour |
|---|---|---|---|---|---|---|
| production (`--sr 48000`) | 6.4 s | 0.200 | 24.2 s | $0.0128 | $0.024 | $1.44 |
| candidate (`--sr 32000`) | 5.8 s | 0.181 | 41.8 s | $0.0215 | $0.040 | $2.42 |
| fp32 reference (`--amp none --sr 48000`) | 9.9 s | 0.309 | 23.7 s | $0.0150 | $0.028 | $1.69 |

The 32 kHz candidate is 1.10x faster on the isolated GPU pass but slower
end-to-end on this short suite (cold-start variance dominates: 73.6 % vs
86.1 % of wall outside the GPU pass), which is why the harness reports both.
Quality: the 32 kHz candidate fails parity against production - SI-SDR vs fp32
mean -10.98 dB (worst -15.71 dB on `en-clipped`; worst candidate 27.15 dB on
`it-reverb`, below the 40 dB floor), high-band delta vs fp32 -3.16 dB mean
(lost highs), PESQ vs fp32 worst -0.103 on `it-reverb`, LSD vs fp32 +2.58 dB
mean; vs clean, LSD regressed on 3 clips (worst +0.84 dB on `it-clean`) and
PESQ on `it-clipped` (-0.052). The built-in control run (production vs an
identical candidate on the 2-clip synthetic set, 5.5 s) passes objective
parity (worst SI-SDR vs fp32 45.00 dB, no regressions) and stays
`pending_listening` until the listening notes are signed off.

Full reports, JSON results and listening samples are kept in the swarm
handoff (not committed).
