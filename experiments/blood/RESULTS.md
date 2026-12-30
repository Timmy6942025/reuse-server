# Blood 0.0.22 native audio front-end / metrics prototype — comparison

- Platform: Darwin arm64 (local device, not the Modal L40S container)
- Clip: `~/reus70-bench/clip600-mono16.wav` — 48000 Hz, 1 ch, 28800000 frames, 600.000 s; WAV 57600044 bytes; FLAC 19099662 bytes
- Repeats: 3 (median reported)

## Isolated operations (same clip, same machine)

| operation | audio s | Blood ms | production ms | production tool | Blood vs production |
|---|---:|---:|---:|---|---|
| wav_decode | 600.0 | 57.15 | 96.89 | ffmpeg -f f32le | 1.70x faster |
| wav_decode | 600.0 | 57.15 | 43.45 | soundfile.read | 0.76x faster |
| wav_encode_pcm16 | 600.0 | 30.26 | 113.99 | soundfile.write PCM_16 | 3.77x faster |
| wav_encode_pcm24 | 600.0 | 87.23 | 141.56 | soundfile.write PCM_24 | 1.62x faster |
| wav_encode_f32 | 600.0 | 54.91 | 33.99 | soundfile.write FLOAT | 0.62x faster |
| flac_decode | 600.0 | 214.68 | 123.96 | ffmpeg -f f32le | 0.58x faster |
| flac_decode | 600.0 | 214.68 | 207.53 | soundfile.read | 0.97x faster |
| flac_encode | 600.0 | 142.25 | 423.47 | ffmpeg -c:a flac | 2.98x faster |
| flac_encode | 600.0 | 142.25 | 297.94 | soundfile.write FLAC | 2.09x faster |
| qa_analyze | 600.0 | 1438.26 | 1200.77 | ffmpeg ebur128=peak=true | 0.83x faster |
| si_sdr | 600.0 | 36.87 | 32.06 | evaluate.si_sdr (numpy) | 0.87x faster |
| lsd | 600.0 | 1756.87 | 995.88 | eval_quality.lsd (numpy) | 0.57x faster |
| frame_si_sdr | 600.0 | 104.86 | 68.60 | evaluate.si_sdr loop | 0.65x faster |

## Real CLI front-end (startup + decode + encode + write)

| path | median s | min s | max s |
|---|---:|---:|---:|
| blood_wav_to_flac | 0.287 | 0.284 | 0.311 |
| ffmpeg_wav_to_flac | 0.435 | 0.409 | 0.443 |
| soundfile_wav_to_flac | 0.424 | 0.391 | 0.428 |
| blood_flac_to_wav_f32 | 0.333 | 0.331 | 0.375 |
| ffmpeg_flac_to_wav_f32 | 0.112 | 0.112 | 0.142 |
| soundfile_flac_to_wav_f32 | 0.303 | 0.302 | 0.328 |

## Lossless parity (exact PCM equality, not a 40 dB floor)

- blood_flac_vs_original_pcm16: exact=True, frames=28800000, max_abs_diff=0
- ffmpeg_flac_vs_original_pcm16: exact=True, frames=28800000, max_abs_diff=0
- soundfile_flac_vs_original_pcm16: exact=True, frames=28800000, max_abs_diff=0
- blood_flac_decode_f32_vs_soundfile: exact=True, frames=28800000, max_abs_diff=0.0
- FLAC sizes: Blood 18764801 bytes, ffmpeg 19099662 bytes, soundfile 19112384 bytes

## Metric agreement: blood-eval vs Python/ffmpeg reference

Pair: ref `~/reus50-eval/reference/eval-speech-mono.enhanced.wav`, cand `~/reus50-eval/48-khz-bf16/eval-speech-mono.enhanced.wav`

| metric (reference stated) | blood-eval | Python/ffmpeg | delta |
|---|---:|---:|---:|
| SI-SDR (cand vs ref, dB) | 46.8718 | 46.8718 | -0.0000 |
| LSD (cand vs ref, dB) | 0.0507 | 0.0507 | +0.0000 |
| worst 1 s frame SI-SDR (cand vs ref, dB) | 46.7406 | 46.7406 | -0.0000 |
| worst frame at (s) | 0.0000 | 0.0000 | +0.0000 |
| LUFS ref (absolute, BS.1770-4) | -23.9303 | -23.9000 | -0.0303 |
| LUFS cand (absolute, BS.1770-4) | -23.9103 | -23.9000 | -0.0103 |
| true peak ref (dBTP) | -10.8400 | -10.8000 | -0.0400 |
| true peak cand (dBTP) | -10.8300 | -10.8000 | -0.0300 |

- CLI wall time (startup + decode + metrics): blood-eval 97.9 ms vs Python/ffmpeg 221.5 ms

## Real end-to-end CLI runs (production CLI unchanged; same 600 s audio, L40S, 30 s / 25% overlap, bf16)

| run | input bytes | wall s | container s | GPU-only s | GPU-only $/audio-h | e2e $/audio-min | e2e $/audio-h | CLI cost $/audio-h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wav-input-1 | 57600044 | 70.35 | 66.2 | 37.3 | 0.1237 | 0.00389 | 0.2333 | 0.2304 |
| ffmpeg-flac-input-1 | 19099662 | 62.31 | 58.1 | 36.6 | 0.1214 | 0.00344 | 0.2067 | 0.2022 |
| wav-input-2 | 57600044 | 68.42 | 63.9 | 36.4 | 0.1207 | 0.00378 | 0.2269 | 0.2226 |
| blood-flac-input-1 | 18764801 | 60.25 | 56.3 | 35.7 | 0.1184 | 0.00333 | 0.1998 | 0.1962 |

- WAV input (median of 2) vs FLAC input (median of 2): wall saved 8.10 s (11.7%), input bytes saved 38667812.5 (67.1%), GPU-only time saved 0.70 s, e2e cost saved $0.0269/audio-h

Note: GPU-only seconds are the model pass; container seconds include startup, decode, encode and transfer; e2e cost = wall × $1.99/GPU-h. Run-to-run GPU variance is ~±1.5 s.

## Documented baseline (docs/performance.md, main e186a4c1)

- 600 s mono 48 kHz WAV, 25% overlap, bf16, L40S: wall 69.0 s (startup+upload 22.7 s, decode 0.4 s, peak 0.1 s, GPU 37.4 s, encode+transfer 8.6 s)
- GPU-only $0.1240/audio-h; end-to-end $0.2288/audio-h (wall × $1.99/GPU-h)

## Caveats

- Local device timings (macOS arm64) are not the Modal Linux container; the container's CPU and the network transfer dominate the end-to-end wall.
- The 40 dB SI-SDR guardrail against fp32 is a floor, not proof of quality parity; this prototype's lossless paths are verified by exact PCM equality, and listening samples are saved separately.
- Isolated kernel/operation timings are not end-to-end improvements; judge on the real CLI wall time and $/audio-minute above.

## 0.0.23 re-check (2026-12-25)

Both Blood packages were upgraded to `v0.0.23` (commit `f3fc22c`). `pkg/flac`
is unchanged between 0.0.22 and 0.0.23 (same `blake3` hash `5a656833...`), and
`pkg/audio` only made `Chord.notes` public and added `Chord.count` (no QA/FFT
changes). Re-ran `blood-eval bench` on a fresh 600 s mono 16-bit synthetic clip
(48 kHz, 28.8 M frames, 57,600,044-byte WAV, 42,712,644-byte ffmpeg FLAC;
local arm64, median of 3):

| operation | audio s | Blood ms | production ms | production tool | Blood vs production |
|---|---:|---:|---:|---|---|
| flac_encode | 600.0 | 474.81 | 1111.0 | ffmpeg -c:a flac | 2.34x faster |
| flac_encode | 600.0 | 474.81 | 579.9 | soundfile.write FLAC | 1.22x faster |
| flac_decode | 600.0 | 525.61 | 275.0 | ffmpeg -f f32le | 0.52x faster |
| flac_decode | 600.0 | 525.61 | 445.9 | soundfile.read | 0.85x faster |

Blood FLAC output 42,625,350 bytes vs ffmpeg 42,712,644 bytes; WAV -> FLAC ->
WAV round-trip is bit-exact (max_abs_diff 0 over 28.8 M frames). The ratio
differs from the 0.0.22 speech clip (2.98x vs ffmpeg) because this synthetic
clip is noisier and compresses less (42.7 MB vs 19.1 MB FLAC); `pkg/flac` code
is identical, so there is no regression.

## 0.0.27 re-check (2026-12-30)

Both Blood packages were upgraded from `v0.0.23` to `v0.0.27` (commit
`635fdfc3b31d`). `pkg/flac`'s locked hash changed (`5a656833...` ->
`4c9b314e...`, 0.0.24 ownership/visibility rewrite; the API used here is
unchanged), and 0.0.26 dropped `pkg/audio`'s filesystem WAV writers and moved
it to `caps: []` (the in-memory `decode_wav`/`encode_wav_*` functions are
unchanged; 0.0.27 added no `pkg/audio` API). Re-ran `blood-eval bench` on a
fresh 600 s mono 16-bit synthetic clip (48 kHz, 28.8 M frames, 57,600,044-byte
WAV, 47,729,536-byte ffmpeg FLAC; local arm64, median of 3):

| operation | audio s | Blood ms | production ms | production tool | Blood vs production |
|---|---:|---:|---:|---|---|
| flac_encode | 600.0 | 138.05 | 406.98 | ffmpeg -c:a flac | 2.95x faster |
| flac_encode | 600.0 | 138.05 | 254.36 | soundfile.write FLAC | 1.84x faster |
| flac_decode | 600.0 | 200.26 | 111.74 | ffmpeg -f f32le | 0.56x faster |
| flac_decode | 600.0 | 200.26 | 197.51 | soundfile.read | 0.99x faster |

Blood FLAC output 47,743,835 bytes vs ffmpeg 47,729,536 bytes (+0.03%); WAV ->
FLAC -> WAV round-trip is bit-exact (max_abs_diff 0 over 28.8 M frames).
Other bench ops on the same clip: WAV decode 49.82 ms, WAV encode PCM16 18.01
ms, PCM24 76.94 ms, f32 16.27 ms, QA analyze 1040.26 ms, SI-SDR 32.87 ms, LSD
1668.22 ms, frame SI-SDR 94.04 ms. The encode/decode ratios differ from the
0.0.23 re-check because the synthetic clip differs (47.7 MB vs 42.7 MB FLAC)
and 0.0.24-0.0.27 rebuilt `pkg/flac`; there is no regression signal.
