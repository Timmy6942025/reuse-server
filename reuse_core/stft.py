"""Sample-rate-scaled STFT/iSTFT (port of upstream `models/stfts.py`, torch + numpy).

The upstream model is "sampling-rate independent" (sfi=True): n_fft/hop/win are
scaled linearly with the signal sample rate from the 8 kHz training base, which
keeps the frame rate at exactly 200 fps for every supported sr.
"""
from __future__ import annotations

import numpy as np
import torch

BASE_SR = 8000
BASE_N_FFT = 320
BASE_HOP = 40
BASE_WIN = 320


def _even(v: int) -> int:
    v = int(round(v))
    return v if v % 2 == 0 else v + 1


def scaled_stft_cfg(sr: int) -> tuple[int, int, int]:
    """(n_fft, hop, win) for a given sample rate, upstream-compatible scaling."""
    return (
        _even(BASE_N_FFT * sr / BASE_SR),
        _even(BASE_HOP * sr / BASE_SR),
        _even(BASE_WIN * sr / BASE_SR),
    )


def mag_phase_stft(y: torch.Tensor, sr: int):
    """y: [B, T] float -> (mag [B,F,T], pha [B,F,T]) with relu_log1p compression done by model-side convention.

    Upstream compresses magnitude with log1p before feeding the model; the
    decoder output is decompressed with expm1(relu(x)) in iSTFT. We mirror that.
    """
    n_fft, hop, win = scaled_stft_cfg(sr)
    window = torch.hann_window(win, device=y.device, dtype=y.dtype)
    spec = torch.stft(
        y, n_fft, hop_length=hop, win_length=win, window=window,
        # torch refuses reflect padding when the input is shorter than n_fft // 2
        # (the last OLA window can be that short)
        center=True, pad_mode="reflect" if y.shape[-1] > n_fft // 2 else "constant",
        normalized=False, return_complex=True,
    )
    mag = torch.log1p(torch.abs(spec))
    pha = torch.angle(spec)
    return mag, pha


def mag_phase_istft(mag: torch.Tensor, pha: torch.Tensor, sr: int, length: int | None = None) -> torch.Tensor:
    """mag is the raw model output (compressed domain); decompress like upstream."""
    n_fft, hop, win = scaled_stft_cfg(sr)
    mag = torch.expm1(torch.relu(mag))
    com = torch.complex((mag * torch.cos(pha)).float(), (mag * torch.sin(pha)).float())
    window = torch.hann_window(win, device=com.device, dtype=torch.float32)
    wav = torch.istft(
        com, n_fft, hop_length=hop, win_length=win, window=window,
        center=True, length=length,
    )
    return wav


# ---------------------------------------------------------------- numpy STFT
def _periodic_hann(win: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)).astype(np.float32)


def mag_phase_stft_np(y: np.ndarray, sr: int):
    """Numpy STFT with identical scaling."""
    n_fft, hop, win = scaled_stft_cfg(sr)
    if len(y) == 0:
        return np.zeros((n_fft // 2 + 1, 0), np.float32), np.zeros((n_fft // 2 + 1, 0), np.float32)
    window = _periodic_hann(win)  # torch.hann_window is periodic, np.hanning is symmetric
    # center=True via reflect padding of win//2 on both sides (torch semantics)
    ypad = np.pad(y, win // 2, mode="reflect") if len(y) > win // 2 else np.pad(y, win // 2, mode="constant")
    n_frames = 1 + (len(ypad) - win) // hop if len(ypad) >= win else 0
    frames = np.lib.stride_tricks.as_strided(
        ypad, shape=(n_frames, win), strides=(ypad.strides[0] * hop, ypad.strides[0])
    ).copy()
    spec = np.fft.rfft(frames * window, n=n_fft, axis=-1).T  # [F, T]
    mag = np.log1p(np.abs(spec)).astype(np.float32)
    pha = np.angle(spec).astype(np.float32)
    return mag, pha


def mag_phase_istft_np(mag: np.ndarray, pha: np.ndarray, sr: int, length: int | None = None) -> np.ndarray:
    n_fft, hop, win = scaled_stft_cfg(sr)
    mag = np.expm1(np.maximum(mag, 0.0))
    com = mag * np.exp(1j * pha)
    frames = np.fft.irfft(com.T, n=n_fft, axis=-1)[:, :win]  # [T, win]
    window = _periodic_hann(win)
    frames = frames * window
    total = (frames.shape[0] - 1) * hop + win
    out = np.zeros(total, dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)
    w2 = window ** 2
    for i in range(frames.shape[0]):
        s = i * hop
        out[s:s + win] += frames[i]
        norm[s:s + win] += w2
    out = np.divide(out, np.maximum(norm, 1e-10))
    out = out[win // 2:]
    if length is None:  # torch.istft(center=True, length=None) semantics
        out = out[:max((frames.shape[0] - 1) * hop, 0)]
    if length is not None:
        if len(out) < length:
            out = np.pad(out, (0, length - len(out)))
        else:
            out = out[:length]
    return out.astype(np.float32)
