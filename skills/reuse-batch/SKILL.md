---
name: reuse-batch
description: How to audit, split, cost-estimate and safely run multi-file or folder batches with reuse-server (the `reuse` CLI on Modal GPUs) without wasting GPU money or wall-clock time. Use this whenever a user points at a directory, an archive of recordings, a playlist of sermons/podcasts/interviews, or any long file list to enhance or clean up; whenever they ask how much a batch will cost or how long it will take; whenever they want it faster or cheaper; and before any `reuse enhance` with `--out-dir`, `--parallel`, `--preserve-tree` or more than a couple of files. Also use it for questions about dual-mono detection, `--mono`, `--sr 0`, `--preset fast`, band-limited input, `REUSE_BATCH_MB` streaming.
---

# Running RE-USE on folders and file lists

This builds on the `reuse` skill: same setup (Modal account, install, the basic
`reuse enhance` forms), so read that first if anything here is unfamiliar.
What follows is the batch part: what to check for free before spending
anything, how to split a mixed archive, what it will cost, and how to launch it
so an interruption is not a disaster.

## Audit first (free and local)

Never start a batch blind. Run the bundled audit over the target:

```bash
python skills/reuse-batch/scripts/audit.py recordings/ [more/ ...] [--json]
```

It needs only ffprobe and ffmpeg, and per bucket of files sharing the same
(rate, channels, codec, dual-mono) it reports the file count, audio hours, the
rate/channel/codec spread, and unreadable files (which would otherwise burn a
GPU startup before failing). `--json` gives the same data for scripting.

Then run `reuse analyze` on one or two representative files per bucket (it
takes whole folders too and prints a per-bucket summary; `--json` for
scripting). It is also local and free, and it is the only thing that measures
the content edge (bandwidth), which is what decides the sample rate. The audit
gives the shape; analyze gives the bandwidth.

### What the audit decides

- **Dual mono** (2 channels carrying the same signal): the pipeline detects
  it and processes the signal once, keeping the layout, so `--mono` is only
  for when you want a mono deliverable (it also halves the output size). That
  saves ~40 % of GPU time (measured 13.6 s vs 23.0 s for the same 60 s file)
  with zero quality loss. The audit still flags files whose L-R difference
  peaks below -50 dB; on real files the margin is huge (dual-mono MP3s measure
  around -91 dB, true stereo well above -20), but spot-check music.
- **Band-limited speech** (content edge below ~7 kHz: phones, old recordings,
  speech MP3s): `--sr 0` picks 32 kHz. That is 0.71x the GPU time of 48 kHz
  (measured) and loses nothing audible: the model restores the missing band
  from what is there, and above ~12 kHz nothing is audible. `--preset fast` is
  simply 32 kHz with auto windows - the same work, not fewer passes.
- **Genuinely wideband** (music, modern field recordings, true stereo
  ambience): keep 48 kHz and per-channel processing.

## Split mixed folders

Do not force one worst-case setting across an archive that mixes true stereo
music with dual-mono sermon MP3s. Group files by what the audit found and run
one batch per group, each with its own flags and output folder:

```bash
reuse enhance recordings/sermons/ --out-dir enhanced/sermons/ --mono --sr 0
reuse enhance recordings/music/   --out-dir enhanced/music/
```

The rule is simple: same flags means same batch. Different channel counts,
rates or bandwidth classes want different settings, and a shared setting either
wastes money or costs quality on part of the archive.

## Estimate, show, confirm

The CLI can do the arithmetic for you without launching anything:

```bash
reuse enhance recordings/ --out-dir enhanced/ --mono --sr 0 --dry-run
```

It prints the file count, audio hours, the settings it would use, the estimated
GPU minutes, dollars and wall time - and exits. Show that output to the user
and get a yes before dropping `--dry-run`.

Convert audio hours to GPU hours with the RTF (GPU seconds per audio second),
then to dollars at $1.99/h for L40S:

    GPU hours = audio hours x RTF          cost = GPU hours x $1.99

| settings | RTF | 10 h audio | 50 h audio |
|---|---|---|---|
| wideband, stereo, 48 kHz, 50 % overlap | ~0.38 | ~3.8 GPU-h, ~$8 | ~19 GPU-h, ~$38 |
| `--mono` | ~0.23 | ~2.3 GPU-h, ~$5 | ~11.5 GPU-h, ~$23 |
| band-limited (`--sr 0` picks 32 kHz) or `--preset fast`, stereo | ~0.27 | ~2.7 GPU-h, ~$5 | ~14 GPU-h, ~$27 |
| `--mono --sr 0` (typical speech archive) | ~0.16 | ~1.6 GPU-h, ~$3 | ~8 GPU-h, ~$16 |
| `--amp none` (fp32), stereo | ~0.43 | ~4.3 GPU-h, ~$9 | ~21.5 GPU-h, ~$43 |

These come from the measured rows in `docs/performance.md`: stereo 48 kHz is
the baseline, 32 kHz is 0.71x, fp32 is 1.12x, and mono is ~0.6x of stereo (13.6 s
vs 23.0 s measured on the same file; the dry-run estimator is slightly
conservative at 0.55x). `--sr 0` is the default - the rate comes from the
content, so wideband files run at their own rate (the estimate assumes 48 kHz)
and band-limited ones at 32 kHz. H100 is not faster for this model and costs
about twice as much, so stay on the L40S default.

Wall-clock time is not the GPU time. Add the startup (about 16 s per container
on `modal run`) plus about 2.5 s per file, and divide the GPU time by
`--parallel N` only if you use it.

The GPU line is most of the bill, but not all of it: Modal also bills CPU and
RAM while the container runs, and egress when results are downloaded (roughly
$0.06-$0.10/h and $0.04/GiB at list prices; check modal.com/pricing). That is
noise for a normal run and worth mentioning for multi-dozen-hour lossless
archives.

The Starter plan includes $30/month of compute, about 15 L40S GPU hours. If
the estimate approaches or exceeds that, say so before launching.

Always show the estimate (GPU hours, wall time, dollars) and get a yes before
starting the full batch.

## Canary, then launch

Run one file first, preferably the hardest one (longest, noisiest, oddest
format), and ask the user to A/B it before the full run. One file costs cents;
a bad setting across 50 hours costs the whole archive.

Then launch the batch with the hygiene flags:

```bash
reuse enhance recordings/ --out-dir enhanced/ --skip-existing --parallel 4 --preserve-tree
```

- `--skip-existing` is not optional for big batches. The `.reuse-batch.json`
  manifest records each file's settings and size, so an interrupted run
  resumes, and a changed setting re-runs instead of silently keeping stale
  output.
- `--parallel N` fans out to N containers: wall time drops roughly N-fold,
  while total GPU work stays the same plus N startups. Use 4-8 for multi-hour
  archives; skip it for small ones, where startup dominates.
  `REUSE_BATCH_MB` (default 256) bounds each worker's streaming chunks.
- `--out-ext`: FLAC is the lossless default. For many-dozen-hour speech
  archives, m4a or mp3 keeps disk and egress sane unless the user asked for
  lossless.
- `--preserve-tree` mirrors nested input folders so same-named files from
  different subfolders do not collide.

## Verify the run

- The batch summary reports throughput and cost (e.g. `2.0 audio-min in 65 s
  (1.8x realtime) · L40S ~$0.04`). Compare it with the estimate. `--json` gives
  the summary as one JSON object on stdout (`out_dir`, `done`, `failed`,
  `seconds`, `gpu`, `cost_usd`) - use it when an agent drives the batch.
- `ffprobe` a couple of outputs: duration, rate and channels should match the
  inputs (cropped length when `--start/--end` was used).
- A/B at least the canary file again. Enhancement is not gain-invariant, so
  also make sure the level matches the input.

## Cost that is free, and cost that is not

Only three savings cost nothing: batching (startup paid once), one pass on
dual mono (identical channels - now automatic), and `--sr 0` on band-limited
speech
(the restored band fits below 16 kHz, measured as not audibly different).
Everything else trades something: `--parallel` buys wall time with extra
startups, m4a/mp3 buys disk and egress with lossy encoding, `--amp none` buys
exact fp32 with ~12 % more time. If a saving is not in that list, do not
invent it.

Two format cases deserve a look before launching:

- More than two channels are processed per channel by default, so a 5.1 file
  costs 6x. If the user only needs a mono deliverable, `--mono`; otherwise
  check whether the extra channels carry anything before paying for them.
- Video inputs in a batch produce audio-only outputs, because batch
  `--out-ext` has no mp4. Use single-file mode with an mp4 output when the
  picture has to survive.

## Pitfalls

- Exactly two paths mean IN OUT. Two files without `--out-dir` are not a
  batch.
- `--mono` mean-mixes channels. On true stereo it destroys the image. Use it
  when the audit says dual mono, or when the user explicitly wants mono.
- `--parallel` on a single file does nothing useful. It is a batch flag.
- `--sr 0` can pick 32 kHz on band-limited music. That is the point for
  speech, but not a default you should force on music.
- One bad file does not stop a batch, but one bad setting applies to all of
  it.
- Never lower quality to save money silently. If you suggest 32 kHz or m4a,
  say what is lost (nothing audible for band-limited speech, a small loss for
  AAC) and let the user decide.
