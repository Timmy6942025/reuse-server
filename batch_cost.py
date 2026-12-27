"""Shared cost model for batch mode (CLI estimate, batch summary, audit).

The dry-run estimate, the batch summary and the pre-flight audit script all
price work from these constants, so the three can not drift apart. The batch
runner imports `price_seconds` and `STARTUP_S` to price measured
container-seconds instead of wall time.

Every rate here is L40S (SM89), bf16, 50 % overlap, 2 channels unless the name
says otherwise. The table is calibrated to the Dec 26-27 sm_89 kernels
(fused block kernels #96 + scan-output fusion #100) from the measured
production runs: 600 s stereo at the default context-padded windowing (30 s
window, 22 s hop = 0.682 of the 50 % table) takes a 39.5 s GPU pass, i.e.
0.096 stereo per audio-second at 50 % overlap; 600 s mono takes a 19.8 s GPU
pass, matching `MONO_FACTOR = 0.5`. The other rates keep the ~0.73 / 0.53 /
0.34 ratios of 48 kHz. A file whose duration fits in one window (including the automatic
window for files up to 30 s) runs one exact pass, so `overlap_factor` is 0.5
for it.

With no explicit hop the server uses context-padded chunks: window W, context
C = min(4 s, W/4) each side, hop W - 2C (30 s window -> 22 s hop -> 1.364
passes, 0.682 of the 50 % table). An explicit hop selects Hann overlap-add
with (W / hop) / 2.
"""
from __future__ import annotations

GPU_PRICE = {"L40S": 1.99, "H100": 4.29}
STARTUP_S = 16.0          # per container call (cold start on `modal run`; conservative)
DEPLOYED_STARTUP_S = 4.0  # snapshot-restored deployed app (measured 1.8-3.9 s call -> first event)
SCALEDOWN_S = 10.0        # modal_app.py scaledown_window: idle billing after the last call
CPU_RAM_FACTOR = 1.05     # CPU/RAM while the container runs (~5%)
RTF_48K = {48000: 0.096, 32000: 0.070, 24000: 0.051, 16000: 0.033}

MONO_FACTOR = 0.5         # channels run sequentially: one pass is half a stereo pass
AMP_FACTOR_NONE = 1.12    # bf16 off costs ~12 %
FIXED_FILE_S = 1.2        # per file: decode setup, encode, mux (30 s file ~1.5 s total)
CPU_S_PER_AUDIO_S = {"wav": 0.0015, "flac": 0.0025, "mp3": 0.010,
                     "m4a": 0.013, "mp4": 0.010, "opus": 0.010, "ogg": 0.0025}
# gigabytes per hour of audio as 2-channel 48 kHz output (the sizes measured in
# the audit: wav 230 MB, flac 63 MB, mp3 9.6 MB, m4a 9.7 MB per 600 s stereo)
GB_PER_HOUR = {"wav": 1.38, "flac": 0.38, "mp3": 0.06, "m4a": 0.06,
               "mp4": 0.09, "opus": 0.06, "ogg": 0.06}
OUTPUT_WARN_GB = 20.0     # a laptop folder this large is worth a warning


def price_seconds(container_s: float, gpu: str = "L40S") -> float:
    """Dollar cost of `container_s` of container time on `gpu` (GPU + CPU/RAM)."""
    name = str(gpu).strip().upper()  # Modal uppercases GPU names: --gpu h100 runs on H100
    return container_s / 3600.0 * GPU_PRICE.get(name, 1.99) * CPU_RAM_FACTOR


def rtf_at(rate: int) -> float:
    """GPU seconds per 2-channel audio-second at `rate` (nearest tabulated)."""
    return RTF_48K[min(RTF_48K, key=lambda r: abs(r - rate))]


def model_rtf(rate: int, channels: int = 2, amp: str = "bf16") -> float:
    """Model GPU seconds per audio-second for a bucket (rate, channels, amp).

    `channels` is the effective processed channel count: 1 for a mono output,
    a mono file or identical channels (one pass), else the source channels.
    """
    passes = MONO_FACTOR if channels <= 1 else channels / 2.0
    amp_factor = AMP_FACTOR_NONE if amp == "none" else 1.0
    return rtf_at(rate) * passes * amp_factor


def file_gpu_seconds(audio_s: float, rate: int, channels: int = 2, amp: str = "bf16",
                     window: float = 0.0, hop: float = 0.0) -> float:
    """Model GPU seconds for one file with `channels` effective processed channels."""
    return (audio_s * model_rtf(rate, channels, amp)
            * overlap_factor(window, hop, audio_s))


def context_seconds(window: float) -> float:
    """Context per side for the default context-padded windowing (4 s, scaled
    down for short windows so the hop stays at least half the window)."""
    return min(4.0, float(window) / 4.0)


def window_hop(window: float, hop: float, duration_s: float) -> tuple[float, float]:
    """The window/hop the server will actually use (0 = auto up to 30 s).

    No explicit hop means context-padded chunks (hop = W - 2C); an explicit
    hop means Hann overlap-add with that hop.
    """
    if window <= 0:
        w = min(max(6.0, float(duration_s)), 30.0)
        if hop > 0:
            return w, hop
        return w, w - 2 * context_seconds(w)
    if hop > 0:
        return window, hop
    return window, window - 2 * context_seconds(window)


def overlap_factor(window: float, hop: float, duration_s: float) -> float:
    """Pass count relative to the 50 % overlap the GPU rates were measured at."""
    w, h = window_hop(window, hop, duration_s)
    if duration_s <= w:
        return 0.5  # the whole file fits in one window: one exact pass
    return max(0.1, (w / h) / 2.0)


def cpu_seconds(audio_s: float, files: int, ext: str = "flac") -> float:
    """Decode/encode CPU time for `files` files holding `audio_s` seconds."""
    return files * FIXED_FILE_S + audio_s * CPU_S_PER_AUDIO_S.get(ext, 0.0025)


def output_gb(audio_s: float, channels: int = 2, rate: int = 48000, ext: str = "flac") -> float:
    """Rough output size: channel count and (for lossless) sample rate scale it."""
    per_hour = GB_PER_HOUR.get(ext, GB_PER_HOUR["flac"]) * (max(1, channels) / 2)
    if ext in ("wav", "flac", "ogg"):  # lossless sizes follow the sample rate
        per_hour *= rate / 48000
    return per_hour * audio_s / 3600.0
