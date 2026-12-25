# Architecture alternatives and distillation feasibility (REUS-72)

Zero-shot architecture variants of the production RE-USE checkpoint, a held-out
evaluation harness that compares every candidate directly against production,
and a small distillation feasibility runner. Nothing here changes production
code; all experiments are ephemeral Modal L40S jobs.

## Files

- `arch.py` — derives smaller/faster variants from the production state dict by
  slicing/dropping weights: block pruning (`blocks24`, `blocks20`, `blocks15`,
  `blocks10`, `blocks6`, importance-ranked `blocks24_low` / `blocks20_low` /
  `blocks15_low` / `blocks10_low`, even/last subsets), block repetition
  (`tied15x2`, `tied10x3`), width pruning (`dinner128`, `dinner64`, `dstate8`,
  `dstate4`, `hid48`, `hid32`, combos). `python experiments/distill/arch.py`
  prints parameter counts and relative scan/projection work.
- `make_eval_set.py` — builds the held-out evaluation set: 8 multilingual TTS
  voices + 2 real recordings, each degraded under 10 conditions (clean, white
  noise 5 dB, pink noise 10 dB, babble 5 dB, reverb RT60 0.5 s, clipping at 0.5,
  MP3 32 kbps, 8 kHz / 16 kHz band-limit, mic EQ). Deterministic seeds; TTS
  clips have clean ground truth, real clips do not.
- `metrics.py` — SI-SDR, LSD, PESQ-WB (16 kHz), STOI (16 kHz).
- `modal_eval.py` — Modal harness: `eval_candidates` runs production and
  candidates on the same held-out files (48 kHz, bf16, single pass), times a
  30 s window and the model blocks, and saves outputs; `score_run` computes
  metrics vs clean ground truth and vs production output with worst-case clips;
  `block_importance` ranks blocks by relative contribution on calibration
  clips; `profile_ops` gives the operator-level CUDA breakdown; `e2e_run` runs
  the real `pipeline.process_audio` path on a 600 s file; `eval_checkpoint`
  evaluates a distilled checkpoint on the full held-out set.
- `modal_distill.py` — distillation feasibility: teacher = production
  checkpoint, student = pruned checkpoint (or random init), on-the-fly
  augmentation from disjoint TTS voices, output distillation loss (compressed
  magnitude + complex + waveform L1), bf16 autocast, AdamW with warmup+cosine,
  non-finite step skipping. `throughput` measures forward+backward throughput
  for training-plan estimates.
- `analyze.py` — prints the markdown tables used in the report from the JSON
  files downloaded from the `reus72-eval` Modal volume.

## Reproduce

```bash
# 1. evaluation set (local, deterministic)
python experiments/distill/make_eval_set.py --out ~/.capy/work/reus-72/eval_set
python -m modal volume create reus72-eval
python -m modal volume put reus72-eval ~/.capy/work/reus-72/eval_set /eval_set

# 2. zero-shot sweep + scoring (L40S + CPU)
python -m modal run experiments/distill/modal_eval.py::eval_main \
    --candidates prod,blocks24_low,blocks20_low,dstate8,blocks15 --run sweep
python -m modal run experiments/distill/modal_eval.py::score_main \
    --run sweep --candidates prod,blocks24_low,blocks20_low,dstate8,blocks15

# 3. operator breakdown / block importance / end-to-end timing
python -m modal run experiments/distill/modal_eval.py::profile_main
python -m modal run experiments/distill/modal_eval.py::importance_main
python -m modal run experiments/distill/modal_eval.py::e2e_main \
    --candidate blocks20_low --wav ~/.capy/work/reus-72/bench600.wav

# 4. distillation feasibility (small, <= ~$0.2 per run)
python -m modal run experiments/distill/modal_distill.py::distill_main \
    --student blocks20_low --steps 200 --batch-size 2 --clip-s 3.0 --lr 1e-4 \
    --eval-every 100 --run s_b20_48k --train-sr 48000
```

Notes:
- Width-pruned variants (`dinner*`, `dstate*`, `hid*`) need rebuilt fused
  kernels for production speed; the harness measures them on the stock
  `mamba_ssm` path, so compare them against the stock production timing
  (`--stock --no-save-outputs`), not the fused production baseline.
- Training in bf16 with lr 3e-4–5e-4 and no warmup diverged to NaN after
  ~20–120 steps; lr 1e-4 with warmup+cosine and non-finite step skipping is
  stable and matches fp32 training (loss within 0.0003).
