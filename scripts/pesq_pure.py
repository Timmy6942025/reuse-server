#!/usr/bin/env python3
"""Pure-NumPy implementation of ITU-T P.862 (PESQ) and P.862.2 (wideband PESQ).

The repository's test environment has no compiled PESQ package, so the
evaluation harness carries this implementation as a fallback. When the
``pesq`` package (the C reference wrapped in Python) is installed,
``scripts/eval_metrics.py`` prefers it and labels the engine accordingly; this
module is validated against that reference in ``tests/test_pesq_pure.py``.

The algorithm follows ITU-T Recommendations P.862 (narrowband, 8 kHz) and
P.862.2 (wideband, 16 kHz): level alignment, input filtering, voice activity
detection, crude and fine time alignment, utterance splitting, the
psychoacoustic model (bark-band power densities, frequency and gain
compensation, Zwicker loudness, asymmetry, bad-interval realignment) and the
MOS-LQO mapping. Scores are MOS-LQO in [1.0, 4.5] (higher is better).

    score = pesq(ref, deg, sr, mode="wb")   # sr in {8000, 16000}

``ref`` is the clean reference signal and ``deg`` the degraded (processed)
signal, both mono float arrays in [-1, 1] at ``sr`` Hz and the same length.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

INIIR_HSOS_8K = [0.885535424, -0.885535424, 0.0, -0.771070709, 0.0, 0.895092588, 1.292907193, 0.449260174, 1.268869037, 0.442025372, 4.04952794, -7.865190042, 3.815662102, -1.746859852, 0.786305963, 0.500002353, -0.500002353, 0.0, 0.0, 0.0, 0.565002834, -0.241585934, -0.306009671, 0.259688659, 0.249979657, 2.115237288, 0.919935084, 1.141240051, -1.587313419, 0.665935315, 0.912224584, -0.224397719, -0.641121413, -0.246029464, -0.55672059, 0.444617727, -0.307589321, 0.141638062, -0.996391149, 0.502251622]
INIIR_HSOS_16K = [0.325631521, -0.08678286, -0.238848661, -1.07941649, 0.434583902, 0.403961804, -0.556985881, 0.153024077, -0.415115835, 0.696590244, 4.736162769, 3.287251046, 1.753289019, -1.859599046, 0.876284034, 0.365373469, 0.0, 0.0, -0.634626531, 0.0, 0.884811506, 0.0, 0.0, -0.256725271, 0.141536777, 0.723593055, -1.447186099, 0.723593044, -1.129587469, 0.657232737, 1.644910855, -1.817280902, 1.249658063, -1.778403899, 0.801724355, 0.633692689, -0.284644314, -0.319789663, 0.0, 0.0, 1.032763031, 0.268428979, 0.602913323, 0.0, 0.0, 1.001616361, -0.823749013, 0.439731942, -0.885778255, 0.0, 0.752472096, -0.37538899, 0.188977609, -0.077258216, 0.247230734, 1.023700575, 0.001661628, 0.52128424, -0.183867259, 0.354324187]
NR_OF_HZ_BANDS_PER_BARK_BAND_8K = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 3.0, 4.0, 5.0, 4.0, 5.0, 6.0, 6.0, 7.0, 8.0, 9.0, 9.0, 11.0]
NR_OF_HZ_BANDS_PER_BARK_BAND_16K = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 3.0, 4.0, 5.0, 4.0, 5.0, 6.0, 6.0, 7.0, 8.0, 9.0, 9.0, 12.0, 12.0, 15.0, 16.0, 18.0, 21.0, 25.0, 20.0]
CENTRE_OF_BAND_BARK_8K = [0.078672, 0.316341, 0.636559, 0.961246, 1.29045, 1.624217, 1.962597, 2.305636, 2.653383, 3.005889, 3.363201, 3.725371, 4.092449, 4.464486, 4.841533, 5.223642, 5.610866, 6.003256, 6.400869, 6.803755, 7.211971, 7.625571, 8.044611, 8.469146, 8.899232, 9.334927, 9.776288, 10.223374, 10.676242, 11.134952, 11.599563, 12.070135, 12.546731, 13.029408, 13.518232, 14.013264, 14.514566, 15.022202, 15.536238, 16.056736, 16.583761, 17.117382]
CENTRE_OF_BAND_BARK_16K = [0.078672, 0.316341, 0.636559, 0.961246, 1.29045, 1.624217, 1.962597, 2.305636, 2.653383, 3.005889, 3.363201, 3.725371, 4.092449, 4.464486, 4.841533, 5.223642, 5.610866, 6.003256, 6.400869, 6.803755, 7.211971, 7.625571, 8.044611, 8.469146, 8.899232, 9.334927, 9.776288, 10.223374, 10.676242, 11.134952, 11.599563, 12.070135, 12.546731, 13.029408, 13.518232, 14.013264, 14.514566, 15.022202, 15.536238, 16.056736, 16.583761, 17.117382, 17.657663, 18.204674, 18.758478, 19.319147, 19.886751, 20.461355, 21.043034]
CENTRE_OF_BAND_HZ_8K = [7.867213, 31.634144, 63.655895, 96.124611, 129.044968, 162.421738, 196.259659, 230.563568, 265.338348, 300.588867, 336.320129, 372.53714, 409.244934, 446.448578, 484.568604, 526.600586, 570.303833, 619.42334, 672.121643, 728.525696, 785.675964, 846.835693, 909.69165, 977.063293, 1049.861694, 1129.635986, 1217.257568, 1312.109497, 1412.501465, 1517.99939, 1628.894165, 1746.194336, 1871.568848, 2008.776123, 2158.979248, 2326.743164, 2513.787109, 2722.48877, 2952.58667, 3205.835449, 3492.679932, 3820.219238]
CENTRE_OF_BAND_HZ_16K = [7.867213, 31.634144, 63.655895, 96.124611, 129.044968, 162.421738, 196.259659, 230.563568, 265.338348, 300.588867, 336.320129, 372.53714, 409.244934, 446.448578, 484.568604, 526.600586, 570.303833, 619.42334, 672.121643, 728.525696, 785.675964, 846.835693, 909.69165, 977.063293, 1049.861694, 1129.635986, 1217.257568, 1312.109497, 1412.501465, 1517.99939, 1628.894165, 1746.194336, 1871.568848, 2008.776123, 2158.979248, 2326.743164, 2513.787109, 2722.48877, 2952.58667, 3205.835449, 3492.679932, 3820.219238, 4193.938477, 4619.846191, 5100.437012, 5636.199219, 6234.313477, 6946.734863, 7796.473633]
WIDTH_OF_BAND_BARK_8K = [0.157344, 0.317994, 0.322441, 0.326934, 0.331474, 0.336061, 0.340697, 0.345381, 0.350114, 0.354897, 0.359729, 0.364611, 0.369544, 0.374529, 0.379565, 0.384653, 0.389794, 0.394989, 0.400236, 0.405538, 0.410894, 0.416306, 0.421773, 0.427297, 0.432877, 0.438514, 0.444209, 0.449962, 0.455774, 0.461645, 0.467577, 0.473569, 0.479621, 0.485736, 0.491912, 0.498151, 0.504454, 0.510819, 0.51725, 0.523745, 0.530308, 0.536934]
WIDTH_OF_BAND_BARK_16K = [0.157344, 0.317994, 0.322441, 0.326934, 0.331474, 0.336061, 0.340697, 0.345381, 0.350114, 0.354897, 0.359729, 0.364611, 0.369544, 0.374529, 0.379565, 0.384653, 0.389794, 0.394989, 0.400236, 0.405538, 0.410894, 0.416306, 0.421773, 0.427297, 0.432877, 0.438514, 0.444209, 0.449962, 0.455774, 0.461645, 0.467577, 0.473569, 0.479621, 0.485736, 0.491912, 0.498151, 0.504454, 0.510819, 0.51725, 0.523745, 0.530308, 0.536934, 0.543629, 0.55039, 0.55722, 0.564119, 0.571085, 0.578125, 0.585232]
WIDTH_OF_BAND_HZ_8K = [15.734426, 31.799433, 32.244064, 32.693359, 33.147385, 33.60614, 34.069702, 34.538116, 35.011429, 35.489655, 35.97287, 36.461121, 36.954407, 37.452911, 40.269653, 42.311859, 45.992554, 51.348511, 55.040527, 56.775208, 58.699402, 62.445862, 64.820923, 69.195374, 76.745667, 84.016235, 90.825684, 97.931152, 103.348877, 107.80188, 113.552246, 121.490601, 130.42041, 143.431763, 158.486816, 176.872803, 198.314697, 219.549561, 240.600098, 268.702393, 306.060059, 349.937012]
WIDTH_OF_BAND_HZ_16K = [15.734426, 31.799433, 32.244064, 32.693359, 33.147385, 33.60614, 34.069702, 34.538116, 35.011429, 35.489655, 35.97287, 36.461121, 36.954407, 37.452911, 40.269653, 42.311859, 45.992554, 51.348511, 55.040527, 56.775208, 58.699402, 62.445862, 64.820923, 69.195374, 76.745667, 84.016235, 90.825684, 97.931152, 103.348877, 107.80188, 113.552246, 121.490601, 130.42041, 143.431763, 158.486816, 176.872803, 198.314697, 219.549561, 240.600098, 268.702393, 306.060059, 349.937012, 398.686279, 454.713867, 506.841797, 564.86377, 637.26123, 794.717285, 931.068359]
POW_DENS_CORRECTION_FACTOR_8K = [100.0, 99.999992, 100.0, 100.000008, 100.000008, 100.000015, 99.999992, 99.999969, 50.000027, 100.0, 99.999969, 100.000015, 99.999947, 100.000061, 53.047077, 110.000046, 117.991989, 65.0, 68.760147, 69.999931, 71.428818, 75.000038, 76.843384, 80.968781, 88.646126, 63.864388, 68.15535, 72.547775, 75.584831, 58.379192, 80.950836, 64.135651, 54.384785, 73.821884, 64.437073, 59.176456, 65.521278, 61.399822, 58.144047, 57.004543, 64.126297, 59.248363]
POW_DENS_CORRECTION_FACTOR_16K = [100.0, 99.999992, 100.0, 100.000008, 100.000008, 100.000015, 99.999992, 99.999969, 50.000027, 100.0, 99.999969, 100.000015, 99.999947, 100.000061, 53.047077, 110.000046, 117.991989, 65.0, 68.760147, 69.999931, 71.428818, 75.000038, 76.843384, 80.968781, 88.646126, 63.864388, 68.15535, 72.547775, 75.584831, 58.379192, 80.950836, 64.135651, 54.384785, 73.821884, 64.437073, 59.176456, 65.521278, 61.399822, 58.144047, 57.004543, 64.126297, 54.311001, 61.114979, 55.077751, 56.849335, 55.628868, 53.137054, 54.985844, 79.546974]
ABS_THRESH_POWER_8K = [51286152.0, 2454709.5, 70794.59375, 4897.788574, 1174.897705, 389.045166, 104.71286, 45.70882, 17.782795, 9.772372, 4.897789, 3.090296, 1.905461, 1.258925, 0.977237, 0.724436, 0.562341, 0.457088, 0.389045, 0.331131, 0.295121, 0.269153, 0.25704, 0.251189, 0.251189, 0.251189, 0.251189, 0.263027, 0.288403, 0.30903, 0.338844, 0.371535, 0.398107, 0.436516, 0.467735, 0.489779, 0.501187, 0.501187, 0.512861, 0.524807, 0.524807, 0.524807]
ABS_THRESH_POWER_16K = [51286152.0, 2454709.5, 70794.59375, 4897.788574, 1174.897705, 389.045166, 104.71286, 45.70882, 17.782795, 9.772372, 4.897789, 3.090296, 1.905461, 1.258925, 0.977237, 0.724436, 0.562341, 0.457088, 0.389045, 0.331131, 0.295121, 0.269153, 0.25704, 0.251189, 0.251189, 0.251189, 0.251189, 0.263027, 0.288403, 0.30903, 0.338844, 0.371535, 0.398107, 0.436516, 0.467735, 0.489779, 0.501187, 0.501187, 0.512861, 0.524807, 0.524807, 0.524807, 0.512861, 0.47863, 0.42658, 0.371535, 0.363078, 0.416869, 0.537032]
ALIGN_FILTER_DB = [(0.0, -500.0), (50.0, -500.0), (100.0, -500.0), (125.0, -500.0), (160.0, -500.0), (200.0, -500.0), (250.0, -500.0), (300.0, -500.0), (350.0, 0.0), (400.0, 0.0), (500.0, 0.0), (600.0, 0.0), (630.0, 0.0), (800.0, 0.0), (1000.0, 0.0), (1250.0, 0.0), (1600.0, 0.0), (2000.0, 0.0), (2500.0, 0.0), (3000.0, 0.0), (3250.0, 0.0), (3500.0, -500.0), (4000.0, -500.0), (5000.0, -500.0), (6300.0, -500.0), (8000.0, -500.0)]
STANDARD_IRS_FILTER_DB = [(0.0, -200.0), (50.0, -40.0), (100.0, -20.0), (125.0, -12.0), (160.0, -6.0), (200.0, 0.0), (250.0, 4.0), (300.0, 6.0), (350.0, 8.0), (400.0, 10.0), (500.0, 11.0), (600.0, 12.0), (700.0, 12.0), (800.0, 12.0), (1000.0, 12.0), (1300.0, 12.0), (1600.0, 12.0), (2000.0, 12.0), (2500.0, 12.0), (3000.0, 12.0), (3250.0, 12.0), (3500.0, 4.0), (4000.0, -200.0), (5000.0, -200.0), (6300.0, -200.0), (8000.0, -200.0)]

SEARCHBUFFER = 75
DATAPADDING_MSECS = 320
TARGET_AVG_POWER = 1e7
MINSPEECHLGTH = 4
JOINSPEECHLGTH = 50
MINUTTLENGTH = 50
MAXNUTTERANCES = 50
WHOLE_SIGNAL = -1
ZWICKER_POWER = 0.23
D_POW_F = 2
D_POW_S = 6
D_POW_T = 2
A_POW_F = 1
A_POW_S = 6
A_POW_T = 2
D_WEIGHT = 0.1
A_WEIGHT = 0.0309
THRESHOLD_BAD_FRAMES = 30
CRITERIUM_FOR_SILENCE_OF_5_SAMPLES = 500.0
SMEAR_RANGE = 2
MINIMUM_NUMBER_OF_BAD_FRAMES_IN_BAD_INTERVAL = 5
SEARCH_RANGE_IN_TRANSFORM_LENGTH = 4
NUMBER_OF_PSQM_FRAMES_PER_SYLLABE = 20
TWOPI = 6.283185307179586

WB_INIIR_HSOS_8K = [2.6657628, -5.3315255, 2.6657628, -1.8890331, 0.89487434]
WB_INIIR_HSOS_16K = [2.740826, -5.4816519, 2.740826, -1.9444777, 0.94597794]


class PesqError(ValueError):
    """Raised when PESQ cannot score the inputs (too short, no utterances)."""


def _cdiv(a: int, b: int) -> int:
    """C-style integer division (truncates toward zero)."""
    return int(a / b)


def _nextpow2(x: int) -> int:
    c = 1
    while c < x:
        c <<= 1
    return c


def _interp_curve(freqs: np.ndarray, curve: list[tuple[float, float]]) -> np.ndarray:
    xs = np.array([c[0] for c in curve], dtype=np.float64)
    ys = np.array([c[1] for c in curve], dtype=np.float64)
    out = np.interp(freqs, xs, ys)
    lo = freqs < xs[0]
    if np.any(lo):
        out[lo] = ys[0] + (freqs[lo] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    hi = freqs > xs[-1]
    if np.any(hi):
        out[hi] = ys[-1] + (freqs[hi] - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return out


class _Params:
    def __init__(self, fs: int, mode: str):
        if fs not in (8000, 16000):
            raise PesqError("PESQ supports 8000 or 16000 Hz")
        if mode not in ("nb", "wb"):
            raise PesqError("mode must be 'nb' or 'wb'")
        if fs == 8000 and mode == "wb":
            raise PesqError("wideband PESQ requires 16000 Hz")
        self.fs = fs
        self.mode = mode
        self.downsample = 64 if fs == 16000 else 32
        self.align_nfft = 1024 if fs == 16000 else 512
        self.pad = DATAPADDING_MSECS * (fs // 1000)
        self.sb = SEARCHBUFFER * self.downsample
        if fs == 16000:
            self.nb = 49
            self.sl = 1.866055e-1
            self.sp = 6.910853e-006
            self.in_iir = np.array(INIIR_HSOS_16K, dtype=np.float64).reshape(-1, 5)
            self.wb_iir = np.array(WB_INIIR_HSOS_16K, dtype=np.float64)
            self.hz_per_bark = [int(v) for v in NR_OF_HZ_BANDS_PER_BARK_BAND_16K]
            self.centre_bark = np.array(CENTRE_OF_BAND_BARK_16K, dtype=np.float64)
            self.centre_hz = np.array(CENTRE_OF_BAND_HZ_16K, dtype=np.float64)
            self.width_bark = np.array(WIDTH_OF_BAND_BARK_16K, dtype=np.float64)
            self.width_hz = np.array(WIDTH_OF_BAND_HZ_16K, dtype=np.float64)
            self.pow_corr = np.array(POW_DENS_CORRECTION_FACTOR_16K, dtype=np.float64)
            self.abs_thresh = np.array(ABS_THRESH_POWER_16K, dtype=np.float64)
        else:
            self.nb = 42
            self.sl = 1.866055e-1
            self.sp = 2.764344e-5
            self.in_iir = np.array(INIIR_HSOS_8K, dtype=np.float64).reshape(-1, 5)
            self.wb_iir = np.array(WB_INIIR_HSOS_8K, dtype=np.float64)
            self.hz_per_bark = [int(v) for v in NR_OF_HZ_BANDS_PER_BARK_BAND_8K]
            self.centre_bark = np.array(CENTRE_OF_BAND_BARK_8K, dtype=np.float64)
            self.centre_hz = np.array(CENTRE_OF_BAND_HZ_8K, dtype=np.float64)
            self.width_bark = np.array(WIDTH_OF_BAND_BARK_8K, dtype=np.float64)
            self.width_hz = np.array(WIDTH_OF_BAND_HZ_8K, dtype=np.float64)
            self.pow_corr = np.array(POW_DENS_CORRECTION_FACTOR_8K, dtype=np.float64)
            self.abs_thresh = np.array(ABS_THRESH_POWER_8K, dtype=np.float64)


def _new_signal(x: np.ndarray, p: _Params) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    n = len(x)
    nsamples = n + 2 * p.sb
    data = np.zeros(nsamples + p.pad, dtype=np.float64)
    data[p.sb:p.sb + n] = x
    return {"data": data, "Nsamples": nsamples, "VAD": None, "logVAD": None}


def _new_error(mode: str) -> dict:
    return {
        "Nutterances": 0,
        "Largest_uttsize": 0,
        "Crude_DelayEst": 0,
        "Crude_DelayConf": 0.0,
        "UttSearch_Start": [0] * MAXNUTTERANCES,
        "UttSearch_End": [0] * MAXNUTTERANCES,
        "Utt_DelayEst": [0] * MAXNUTTERANCES,
        "Utt_Delay": [0] * MAXNUTTERANCES,
        "Utt_DelayConf": [0.0] * MAXNUTTERANCES,
        "Utt_Start": [0] * MAXNUTTERANCES,
        "Utt_End": [0] * MAXNUTTERANCES,
        "pesq_mos": 0.0,
        "mapped_mos": 0.0,
        "mode": mode,
    }


def _pow_of(x: np.ndarray, start: int, stop: int, divisor: int) -> float:
    seg = x[start:stop]
    return float(np.dot(seg, seg) / divisor)


def _apply_filter(data: np.ndarray, max_nsamples: int, curve, p: _Params) -> None:
    n = max_nsamples - 2 * p.sb + p.pad
    pow2 = _nextpow2(n)
    x = np.zeros(pow2, dtype=np.float64)
    x[:n] = data[p.sb:p.sb + n]
    spec = np.fft.rfft(x)
    freqs = np.arange(pow2 // 2 + 1, dtype=np.float64) * (p.fs / pow2)
    overall = float(_interp_curve(np.array([1000.0]), curve)[0])
    factor_db = _interp_curve(freqs, curve) - overall
    spec *= 10.0 ** (factor_db / 20.0)
    y = np.fft.irfft(spec, pow2)
    data[p.sb:p.sb + n] = y[:n]


def _fix_power_level(info: dict, max_nsamples: int, p: _Params) -> None:
    n = info["Nsamples"]
    align_filtered = info["data"][:n + p.pad].copy()
    _apply_filter(align_filtered, n, ALIGN_FILTER_DB, p)
    power = _pow_of(align_filtered, p.sb, n - p.sb + p.pad,
                    max_nsamples - 2 * p.sb + p.pad)
    if power <= 0.0:
        raise PesqError("silent signal: cannot normalise power")
    scale = math.sqrt(TARGET_AVG_POWER / power)
    info["data"][:n] *= scale


def _iir_sos(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    b0, b1, b2, a1, a2 = (float(c) for c in coeffs)
    return lfilter([b0, b1, b2], [1.0, a1, a2], x)


def _iir_filt(hsos: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = x
    for row in hsos:
        y = _iir_sos(y, row)
    return y


def _dc_block(data: np.ndarray, nsamples: int, p: _Params) -> None:
    ofs = p.sb
    facc = float(data[ofs:nsamples - ofs].sum() / (nsamples - 2 * ofs))
    data[ofs:nsamples - ofs] -= facc
    for count in range(p.downsample):
        w = (0.5 + count) / p.downsample
        data[ofs + count] *= w
        data[nsamples - ofs - 1 - count] *= w


def _input_filter(ref: dict, deg: dict, p: _Params) -> None:
    for info in (ref, deg):
        data = info["data"]
        nsamples = info["Nsamples"]
        _dc_block(data, nsamples, p)
        data[:nsamples + p.pad] = _iir_filt(p.in_iir, data[:nsamples + p.pad])


def _apply_vad(info: dict, p: _Params) -> None:
    data = info["data"]
    nsamples = info["Nsamples"]
    ds = p.downsample
    nwindows = nsamples // ds
    seg = data[:nwindows * ds].reshape(nwindows, ds)
    vad = np.mean(seg * seg, axis=1)
    level_thresh = float(vad.sum() / nwindows)
    level_min = float(vad.max())
    if level_min > 0.0:
        level_min *= 1.0e-4
    else:
        level_min = 1.0
    vad[vad < level_min] = level_min
    for _ in range(12):
        mask = vad <= level_thresh
        length = int(mask.sum())
        level_noise = 0.0
        std_noise = 0.0
        if length > 0:
            level_noise = float(vad[mask].mean())
            g = vad[mask] - level_noise
            std_noise = math.sqrt(float((g * g).sum()) / length)
        level_thresh = 1.001 * (level_noise + 2.0 * std_noise)
    level_noise = 0.0
    level_sig = 0.0
    length = 0
    for count in range(nwindows):
        if vad[count] > level_thresh:
            level_sig += vad[count]
            length += 1
        else:
            level_noise += vad[count]
    if length > 0:
        level_sig /= length
    else:
        level_thresh = -1.0
    if length < nwindows:
        level_noise /= (nwindows - length)
    else:
        level_noise = 1.0
    neg = vad <= level_thresh
    vad[neg] = -vad[neg]
    vad[0] = -level_min
    vad[nwindows - 1] = -level_min
    start = 0
    finish = 0
    for count in range(1, nwindows):
        if vad[count] > 0.0 and vad[count - 1] <= 0.0:
            start = count
        if vad[count] <= 0.0 and vad[count - 1] > 0.0:
            finish = count
            if (finish - start) <= MINSPEECHLGTH:
                vad[start:finish] = -vad[start:finish]
    if level_sig >= (level_noise * 1000.0):
        for count in range(1, nwindows):
            if vad[count] > 0.0 and vad[count - 1] <= 0.0:
                start = count
            if vad[count] <= 0.0 and vad[count - 1] > 0.0:
                finish = count
                g = float(vad[start:finish].sum())
                if g < 3.0 * level_thresh * (finish - start):
                    vad[start:finish] = -vad[start:finish]
    start = 0
    finish = 0
    for count in range(1, nwindows):
        if vad[count] > 0.0 and vad[count - 1] <= 0.0:
            start = count
            if finish > 0 and (start - finish) <= JOINSPEECHLGTH:
                vad[finish:start] = level_min
        if vad[count] <= 0.0 and vad[count - 1] > 0.0:
            finish = count
    start = 0
    for count in range(1, nwindows):
        if vad[count] > 0.0 and vad[count - 1] <= 0.0:
            start = count
    if start == 0:
        vad[:] = np.abs(vad)
        vad[0] = -level_min
        vad[nwindows - 1] = -level_min
    count = 3
    while count < (nwindows - 2):
        if vad[count] > 0.0 and vad[count - 2] <= 0.0:
            vad[count - 2] = vad[count] * 0.1
            vad[count - 1] = vad[count] * 0.3
            count += 1
        if vad[count] <= 0.0 and vad[count - 1] > 0.0:
            vad[count] = vad[count - 1] * 0.3
            vad[count + 1] = vad[count - 1] * 0.1
            count += 3
        count += 1
    vad[vad < 0.0] = 0.0
    if level_thresh <= 0.0:
        level_thresh = level_min
    log_vad = np.zeros(nwindows, dtype=np.float64)
    mask = vad > level_thresh
    log_vad[mask] = np.log(vad[mask] / level_thresh)
    info["VAD"] = vad
    info["logVAD"] = log_vad


def _fft_nxcorr(x1: np.ndarray, n1: int, x2: np.ndarray, n2: int) -> np.ndarray:
    nx = _nextpow2(max(n1, n2))
    tmp1 = np.zeros(2 * nx, dtype=np.float64)
    tmp1[:n1] = x1[:n1][::-1]
    tmp2 = np.zeros(2 * nx, dtype=np.float64)
    tmp2[:n2] = x2[:n2]
    y = np.fft.irfft(np.fft.rfft(tmp1) * np.fft.rfft(tmp2), 2 * nx)
    return y[:n1 + n2 - 1]


def _crude_align(ref: dict, deg: dict, err: dict, utt_id: int, p: _Params) -> None:
    ds = p.downsample
    ref_vad = ref["logVAD"]
    deg_vad = deg["logVAD"]
    if utt_id == WHOLE_SIGNAL:
        nr = ref["Nsamples"] // ds
        nd = deg["Nsamples"] // ds
        startr = 0
        startd = 0
    elif utt_id == MAXNUTTERANCES:
        startr = err["UttSearch_Start"][MAXNUTTERANCES - 1]
        startd = startr + _cdiv(err["Utt_DelayEst"][MAXNUTTERANCES - 1], ds)
        if startd < 0:
            startr = _cdiv(-err["Utt_DelayEst"][MAXNUTTERANCES - 1], ds)
            startd = 0
        nr = err["UttSearch_End"][MAXNUTTERANCES - 1] - startr
        nd = nr
        if startd + nd > deg["Nsamples"] // ds:
            nd = deg["Nsamples"] // ds - startd
    else:
        startr = err["UttSearch_Start"][utt_id]
        startd = startr + _cdiv(err["Crude_DelayEst"], ds)
        if startd < 0:
            startr = _cdiv(-err["Crude_DelayEst"], ds)
            startd = 0
        nr = err["UttSearch_End"][utt_id] - startr
        nd = nr
        if startd + nd > deg["Nsamples"] // ds:
            nd = deg["Nsamples"] // ds - startd
    if nr > 1 and nd > 1:
        y = _fft_nxcorr(ref_vad[startr:startr + nr], nr, deg_vad[startd:startd + nd], nd)
        i_max = int(np.argmax(y)) if float(np.max(y)) > 0.0 else nr - 1
        if float(np.max(y)) <= 0.0:
            i_max = nr - 1
    else:
        i_max = nr - 1
    if utt_id == WHOLE_SIGNAL:
        err["Crude_DelayEst"] = (i_max - nr + 1) * ds
        err["Crude_DelayConf"] = 0.0
    elif utt_id == MAXNUTTERANCES:
        err["Utt_Delay"][MAXNUTTERANCES - 1] = (
            (i_max - nr + 1) * ds + err["Utt_DelayEst"][MAXNUTTERANCES - 1])
    else:
        err["Utt_DelayEst"][utt_id] = (
            (i_max - nr + 1) * ds + err["Crude_DelayEst"])


def _time_align(ref: dict, deg: dict, err: dict, utt_id: int, p: _Params) -> None:
    ds = p.downsample
    n = p.align_nfft
    estdelay = err["Utt_DelayEst"][utt_id]
    window = 0.5 * (1.0 - np.cos(TWOPI * np.arange(n) / n))
    startr = err["UttSearch_Start"][utt_id] * ds
    startd = startr + estdelay
    if startd < 0:
        startr = -estdelay
        startd = 0
    h = np.zeros(n, dtype=np.float64)
    ref_data = ref["data"]
    deg_data = deg["data"]
    endr = err["UttSearch_End"][utt_id] * ds
    while (startd + n) <= deg["Nsamples"] and (startr + n) <= endr:
        x1 = np.fft.rfft(ref_data[startr:startr + n] * window)
        x2 = np.fft.rfft(deg_data[startd:startd + n] * window)
        y = np.fft.irfft(np.conj(x1) * x2, n)
        ay = np.abs(y)
        v_max = float(ay.max()) * 0.99
        h[ay > v_max] += v_max ** 0.125
        startr += n // 4
        startd += n // 4
    hsum = float(h.sum())
    x2 = np.zeros(n, dtype=np.float64)
    x2[0] = 1.0
    kernel = n // 64
    for count in range(1, kernel):
        v = 1.0 - count / kernel
        x2[count] = v
        x2[n - count] = v
    y = np.fft.irfft(np.fft.rfft(h) * np.fft.rfft(x2), n)
    if hsum > 0.0:
        h = np.abs(y) / hsum
    else:
        h = np.zeros(n, dtype=np.float64)
    i_max = int(np.argmax(h))
    v_max = float(h[i_max])
    if i_max >= n // 2:
        i_max -= n
    err["Utt_Delay"][utt_id] = estdelay + i_max
    err["Utt_DelayConf"][utt_id] = v_max


def _split_align(ref: dict, deg: dict, err: dict, p: _Params,
                 utt_start: int, utt_speech_start: int, utt_speech_end: int,
                 utt_end: int, utt_delay_est: int, utt_delay_conf: float):
    ds = p.downsample
    n = p.align_nfft
    kernel = n // 64
    utt_len = utt_speech_end - utt_speech_start
    utt_test = MAXNUTTERANCES - 1
    window = 0.5 * (1.0 - np.cos(TWOPI * np.arange(n) / n))
    ref_data = ref["data"]
    deg_data = deg["data"]
    delta = n // (4 * ds)
    step = int((0.801 * utt_len + 40 * delta - 1) / (40 * delta))
    step *= delta
    pad = utt_len // 10
    if pad < 75:
        pad = 75
    utt_bps = [utt_speech_start + pad]
    n_bps = 0
    while True:
        n_bps += 1
        utt_bps.append(utt_bps[n_bps - 1] + step)
        if not (utt_bps[n_bps] <= (utt_speech_end - pad) and n_bps < 40):
            break
    if n_bps <= 0:
        return None
    utt_ed1 = [0] * 41
    utt_ed2 = [0] * 41
    utt_d1 = [0] * 41
    utt_d2 = [0] * 41
    utt_dc1 = [0.0] * 41
    utt_dc2 = [0.0] * 41
    for bp in range(n_bps):
        err["Utt_DelayEst"][utt_test] = utt_delay_est
        err["UttSearch_Start"][utt_test] = utt_start
        err["UttSearch_End"][utt_test] = utt_bps[bp]
        _crude_align(ref, deg, err, MAXNUTTERANCES, p)
        utt_ed1[bp] = err["Utt_Delay"][utt_test]
        err["Utt_DelayEst"][utt_test] = utt_delay_est
        err["UttSearch_Start"][utt_test] = utt_bps[bp]
        err["UttSearch_End"][utt_test] = utt_end
        _crude_align(ref, deg, err, MAXNUTTERANCES, p)
        utt_ed2[bp] = err["Utt_Delay"][utt_test]
    for bp in range(n_bps):
        utt_dc1[bp] = -2.0
    while True:
        bp = 0
        while bp < n_bps and utt_dc1[bp] > -2.0:
            bp += 1
        if bp >= n_bps:
            break
        estdelay = utt_ed1[bp]
        h = np.zeros(n, dtype=np.float64)
        hsum = 0.0
        startr = utt_start * ds
        startd = startr + estdelay
        if startd < 0:
            startr = -estdelay
            startd = 0
        while (startd + n) <= deg["Nsamples"] and (startr + n) <= (utt_bps[bp] * ds):
            x1 = np.fft.rfft(ref_data[startr:startr + n] * window)
            x2 = np.fft.rfft(deg_data[startd:startd + n] * window)
            y = np.fft.irfft(np.conj(x1) * x2, n)
            ay = np.abs(y)
            v_max = float(ay.max()) * 0.99
            n_max = (v_max ** 0.125) / kernel
            for count in np.nonzero(ay > v_max)[0]:
                hsum += n_max * kernel
                for k in range(1 - kernel, kernel):
                    h[(count + k + n) % n] += n_max * (kernel - abs(k))
            startr += n // 4
            startd += n // 4
        i_max = int(np.argmax(h))
        v_max = float(h[i_max])
        if i_max >= n // 2:
            i_max -= n
        utt_d1[bp] = estdelay + i_max
        utt_dc1[bp] = v_max / hsum if hsum > 0.0 else 0.0
        while bp < (n_bps - 1):
            bp += 1
            if utt_ed1[bp] == estdelay and utt_dc1[bp] <= -2.0:
                while (startd + n) <= deg["Nsamples"] and (startr + n) <= (utt_bps[bp] * ds):
                    x1 = np.fft.rfft(ref_data[startr:startr + n] * window)
                    x2 = np.fft.rfft(deg_data[startd:startd + n] * window)
                    y = np.fft.irfft(np.conj(x1) * x2, n)
                    ay = np.abs(y)
                    v_max = float(ay.max()) * 0.99
                    n_max = (v_max ** 0.125) / kernel
                    for count in np.nonzero(ay > v_max)[0]:
                        hsum += n_max * kernel
                        for k in range(1 - kernel, kernel):
                            h[(count + k + n) % n] += n_max * (kernel - abs(k))
                    startr += n // 4
                    startd += n // 4
                i_max = int(np.argmax(h))
                v_max = float(h[i_max])
                if i_max >= n // 2:
                    i_max -= n
                utt_d1[bp] = estdelay + i_max
                utt_dc1[bp] = v_max / hsum if hsum > 0.0 else 0.0
    for bp in range(n_bps):
        utt_dc2[bp] = -2.0 if utt_dc1[bp] > utt_delay_conf else 0.0
    while True:
        bp = n_bps - 1
        while bp >= 0 and utt_dc2[bp] > -2.0:
            bp -= 1
        if bp < 0:
            break
        estdelay = utt_ed2[bp]
        h = np.zeros(n, dtype=np.float64)
        hsum = 0.0
        startr = utt_end * ds - n
        startd = startr + estdelay
        if (startd + n) > deg["Nsamples"]:
            startd = deg["Nsamples"] - n
            startr = startd - estdelay
        while startd >= 0 and startr >= (utt_bps[bp] * ds):
            x1 = np.fft.rfft(ref_data[startr:startr + n] * window)
            x2 = np.fft.rfft(deg_data[startd:startd + n] * window)
            y = np.fft.irfft(np.conj(x1) * x2, n)
            ay = np.abs(y)
            v_max = float(ay.max()) * 0.99
            n_max = (v_max ** 0.125) / kernel
            for count in np.nonzero(ay > v_max)[0]:
                hsum += n_max * kernel
                for k in range(1 - kernel, kernel):
                    h[(count + k + n) % n] += n_max * (kernel - abs(k))
            startr -= n // 4
            startd -= n // 4
        i_max = int(np.argmax(h))
        v_max = float(h[i_max])
        if i_max >= n // 2:
            i_max -= n
        utt_d2[bp] = estdelay + i_max
        utt_dc2[bp] = v_max / hsum if hsum > 0.0 else 0.0
        while bp > 0:
            bp -= 1
            if utt_ed2[bp] == estdelay and utt_dc2[bp] <= -2.0:
                while startd >= 0 and startr >= (utt_bps[bp] * ds):
                    x1 = np.fft.rfft(ref_data[startr:startr + n] * window)
                    x2 = np.fft.rfft(deg_data[startd:startd + n] * window)
                    y = np.fft.irfft(np.conj(x1) * x2, n)
                    ay = np.abs(y)
                    v_max = float(ay.max()) * 0.99
                    n_max = (v_max ** 0.125) / kernel
                    for count in np.nonzero(ay > v_max)[0]:
                        hsum += n_max * kernel
                        for k in range(1 - kernel, kernel):
                            h[(count + k + n) % n] += n_max * (kernel - abs(k))
                    startr -= n // 4
                    startd -= n // 4
                i_max = int(np.argmax(h))
                v_max = float(h[i_max])
                if i_max >= n // 2:
                    i_max -= n
                utt_d2[bp] = estdelay + i_max
                utt_dc2[bp] = v_max / hsum if hsum > 0.0 else 0.0
    best = {"DC1": 0.0, "DC2": 0.0}
    for bp in range(n_bps):
        if (abs(utt_d2[bp] - utt_d1[bp]) >= ds
                and (utt_dc1[bp] + utt_dc2[bp]) > (best["DC1"] + best["DC2"])
                and utt_dc1[bp] > utt_delay_conf and utt_dc2[bp] > utt_delay_conf):
            best = {"ED1": utt_ed1[bp], "D1": utt_d1[bp], "DC1": utt_dc1[bp],
                    "ED2": utt_ed2[bp], "D2": utt_d2[bp], "DC2": utt_dc2[bp],
                    "BP": utt_bps[bp]}
    return best


def _id_searchwindows(ref: dict, deg: dict, err: dict, p: _Params) -> int:
    ds = p.downsample
    utt_num = 0
    speech_flag = 0
    vad_length = ref["Nsamples"] // ds
    del_deg_start = MINUTTLENGTH - _cdiv(err["Crude_DelayEst"], ds)
    del_deg_end = _cdiv(deg["Nsamples"] - err["Crude_DelayEst"], ds) - MINUTTLENGTH
    this_start = 0
    for count in range(vad_length):
        vad_value = ref["VAD"][count]
        if vad_value > 0.0 and speech_flag == 0:
            speech_flag = 1
            this_start = count
            err["UttSearch_Start"][utt_num] = count - SEARCHBUFFER
            if err["UttSearch_Start"][utt_num] < 0:
                err["UttSearch_Start"][utt_num] = 0
        if (vad_value == 0.0 or count == (vad_length - 1)) and speech_flag == 1:
            speech_flag = 0
            err["UttSearch_End"][utt_num] = count + SEARCHBUFFER
            if err["UttSearch_End"][utt_num] > vad_length - 1:
                err["UttSearch_End"][utt_num] = vad_length - 1
            if ((count - this_start) >= MINUTTLENGTH
                    and this_start < del_deg_end and count > del_deg_start):
                utt_num += 1
    err["Nutterances"] = utt_num
    return utt_num


def _id_utterances(ref: dict, deg: dict, err: dict, p: _Params) -> None:
    ds = p.downsample
    utt_num = 0
    largest = 0
    speech_flag = 0
    vad_length = ref["Nsamples"] // ds
    del_deg_start = MINUTTLENGTH - _cdiv(err["Crude_DelayEst"], ds)
    del_deg_end = _cdiv(deg["Nsamples"] - err["Crude_DelayEst"], ds) - MINUTTLENGTH
    this_start = 0
    for count in range(vad_length):
        vad_value = ref["VAD"][count]
        if vad_value > 0.0 and speech_flag == 0:
            speech_flag = 1
            this_start = count
            err["Utt_Start"][utt_num] = count
        if (vad_value == 0.0 or count == (vad_length - 1)) and speech_flag == 1:
            speech_flag = 0
            err["Utt_End"][utt_num] = count
            if ((count - this_start) >= MINUTTLENGTH
                    and this_start < del_deg_end and count > del_deg_start):
                utt_num += 1
    err["Nutterances"] = utt_num
    if utt_num == 0:
        return
    err["Utt_Start"][0] = SEARCHBUFFER
    err["Utt_End"][utt_num - 1] = vad_length - SEARCHBUFFER
    for u in range(1, utt_num):
        this_start = err["Utt_Start"][u]
        last_end = err["Utt_End"][u - 1]
        count = (this_start + last_end) // 2
        err["Utt_Start"][u] = count
        err["Utt_End"][u - 1] = count
    this_start = (err["Utt_Start"][0] * ds) + err["Utt_Delay"][0]
    if this_start < p.sb:
        count = SEARCHBUFFER + _cdiv(ds - 1 - err["Utt_Delay"][0], ds)
        err["Utt_Start"][0] = count
    last_end = (err["Utt_End"][utt_num - 1] * ds) + err["Utt_Delay"][utt_num - 1]
    if last_end > (deg["Nsamples"] - p.sb):
        count = _cdiv(deg["Nsamples"] - err["Utt_Delay"][utt_num - 1], ds) - SEARCHBUFFER
        err["Utt_End"][utt_num - 1] = count
    for u in range(1, utt_num):
        this_start = (err["Utt_Start"][u] * ds) + err["Utt_Delay"][u]
        last_end = (err["Utt_End"][u - 1] * ds) + err["Utt_Delay"][u - 1]
        if this_start < last_end:
            count = (this_start + last_end) // 2
            this_start = _cdiv(ds - 1 + count - err["Utt_Delay"][u], ds)
            last_end = _cdiv(count - err["Utt_Delay"][u - 1], ds)
            err["Utt_Start"][u] = this_start
            err["Utt_End"][u - 1] = last_end
    for u in range(utt_num):
        size = err["Utt_End"][u] - err["Utt_Start"][u]
        if size > largest:
            largest = size
    err["Largest_uttsize"] = largest


def _utterance_split(ref: dict, deg: dict, err: dict, p: _Params) -> None:
    ds = p.downsample
    utt_id = 0
    largest = 0
    while utt_id < err["Nutterances"] and err["Nutterances"] < MAXNUTTERANCES:
        utt_delay_est = err["Utt_DelayEst"][utt_id]
        utt_delay = err["Utt_Delay"][utt_id]
        utt_delay_conf = err["Utt_DelayConf"][utt_id]
        utt_start = err["Utt_Start"][utt_id]
        utt_end = err["Utt_End"][utt_id]
        speech_start = utt_start
        while speech_start < utt_end and ref["VAD"][speech_start] <= 0.0:
            speech_start += 1
        speech_end = utt_end
        while speech_end > utt_start and ref["VAD"][speech_end] <= 0.0:
            speech_end -= 1
        speech_end += 1
        utt_len = speech_end - speech_start
        if utt_len >= 200:
            best = _split_align(ref, deg, err, p, utt_start, speech_start,
                                speech_end, utt_end, utt_delay_est, utt_delay_conf)
            if best and best["DC1"] > utt_delay_conf and best["DC2"] > utt_delay_conf:
                for step in range(err["Nutterances"] - 1, utt_id, -1):
                    err["Utt_DelayEst"][step + 1] = err["Utt_DelayEst"][step]
                    err["Utt_Delay"][step + 1] = err["Utt_Delay"][step]
                    err["Utt_DelayConf"][step + 1] = err["Utt_DelayConf"][step]
                    err["Utt_Start"][step + 1] = err["Utt_Start"][step]
                    err["Utt_End"][step + 1] = err["Utt_End"][step]
                    err["UttSearch_Start"][step + 1] = err["Utt_Start"][step]
                    err["UttSearch_End"][step + 1] = err["Utt_End"][step]
                err["Nutterances"] += 1
                err["Utt_DelayEst"][utt_id] = best["ED1"]
                err["Utt_Delay"][utt_id] = best["D1"]
                err["Utt_DelayConf"][utt_id] = best["DC1"]
                err["Utt_DelayEst"][utt_id + 1] = best["ED2"]
                err["Utt_Delay"][utt_id + 1] = best["D2"]
                err["Utt_DelayConf"][utt_id + 1] = best["DC2"]
                err["UttSearch_Start"][utt_id + 1] = err["UttSearch_Start"][utt_id]
                err["UttSearch_End"][utt_id + 1] = err["UttSearch_End"][utt_id]
                if best["D2"] < best["D1"]:
                    err["Utt_Start"][utt_id] = utt_start
                    err["Utt_End"][utt_id] = best["BP"]
                    err["Utt_Start"][utt_id + 1] = best["BP"]
                    err["Utt_End"][utt_id + 1] = utt_end
                else:
                    err["Utt_Start"][utt_id] = utt_start
                    err["Utt_End"][utt_id] = best["BP"] + _cdiv(best["D2"] - best["D1"], 2 * ds)
                    err["Utt_Start"][utt_id + 1] = best["BP"] - _cdiv(best["D2"] - best["D1"], 2 * ds)
                    err["Utt_End"][utt_id + 1] = utt_end
                if (err["Utt_Start"][utt_id] - SEARCHBUFFER) * ds + best["D1"] < 0:
                    err["Utt_Start"][utt_id] = SEARCHBUFFER + _cdiv(ds - 1 - best["D1"], ds)
                if (err["Utt_End"][utt_id + 1] * ds + best["D2"]) > (deg["Nsamples"] - p.sb):
                    err["Utt_End"][utt_id + 1] = _cdiv(deg["Nsamples"] - best["D2"], ds) - SEARCHBUFFER
            else:
                utt_id += 1
        else:
            utt_id += 1
    for u in range(err["Nutterances"]):
        size = err["Utt_End"][u] - err["Utt_Start"][u]
        if size > largest:
            largest = size
    err["Largest_uttsize"] = largest


def _utterance_locate(ref: dict, deg: dict, err: dict, p: _Params) -> None:
    _id_searchwindows(ref, deg, err, p)
    for utt_id in range(err["Nutterances"]):
        _crude_align(ref, deg, err, utt_id, p)
        _time_align(ref, deg, err, utt_id, p)
    _id_utterances(ref, deg, err, p)
    _utterance_split(ref, deg, err, p)


def _short_term_fft(nf: int, info: dict, window: np.ndarray, start_sample: int) -> np.ndarray:
    seg = info["data"][start_sample:start_sample + nf] * window
    spec = np.fft.rfft(seg, nf)
    hz = (spec.real ** 2 + spec.imag ** 2)[:nf // 2]
    hz[0] = 0.0
    return hz


def _freq_warping(hz_spectrum: np.ndarray, pitch_pow_dens: np.ndarray,
                  frame: int, p: _Params) -> None:
    hz_band = 0
    for bark_band in range(p.nb):
        n = p.hz_per_bark[bark_band]
        s = float(hz_spectrum[hz_band:hz_band + n].sum())
        hz_band += n
        s *= p.pow_corr[bark_band]
        s *= p.sp
        pitch_pow_dens[frame, bark_band] = s


def _total_audible(frame: int, pitch_pow_dens: np.ndarray, factor: float, p: _Params) -> float:
    h = pitch_pow_dens[frame, 1:p.nb]
    threshold = factor * p.abs_thresh[1:p.nb]
    return float(h[h > threshold].sum())


def _time_avg_audible_of(number_of_frames: int, silent: np.ndarray,
                         pitch_pow_dens: np.ndarray, avg: np.ndarray,
                         total_number_of_frames: int, p: _Params) -> None:
    for band in range(p.nb):
        h = pitch_pow_dens[:number_of_frames, band]
        mask = (~silent[:number_of_frames]) & (h > 100.0 * p.abs_thresh[band])
        avg[band] = float(h[mask].sum() / total_number_of_frames)


def _freq_resp_compensation(number_of_frames: int, pitch_ref: np.ndarray,
                            avg_ref: np.ndarray, avg_deg: np.ndarray,
                            constant: float, p: _Params) -> None:
    x = (avg_deg + constant) / (avg_ref + constant)
    x = np.clip(x, 0.01, 100.0)
    pitch_ref[:number_of_frames] *= x[None, :]


def _intensity_warping_of(loudness_dens: np.ndarray, frame: int,
                          pitch_pow_dens: np.ndarray, p: _Params) -> None:
    threshold = p.abs_thresh
    inp = pitch_pow_dens[frame]
    h = np.where(p.centre_bark < 4.0, 6.0 / (p.centre_bark + 2.0), 1.0)
    h = np.minimum(h, 2.0)
    h = h ** 0.15
    mzp = ZWICKER_POWER * h
    loud = np.zeros(p.nb, dtype=np.float64)
    mask = inp > threshold
    loud[mask] = ((threshold[mask] / 0.5) ** mzp[mask]) * (
        (0.5 + 0.5 * inp[mask] / threshold[mask]) ** mzp[mask] - 1.0)
    loudness_dens[:] = loud * p.sl


def _pseudo_lp(x: np.ndarray, power: float, p: _Params) -> float:
    h = np.abs(x[1:p.nb])
    w = p.width_bark[1:p.nb]
    prod = h * w
    total_weight = float(w.sum())
    result = float(np.sum(prod ** power)) / total_weight
    result = (result ** (1.0 / power)) * total_weight
    return result


def _multiply_with_asymmetry_factor(disturbance_dens: np.ndarray, frame: int,
                                    pitch_ref: np.ndarray, pitch_deg: np.ndarray,
                                    p: _Params) -> None:
    ratio = (pitch_deg[frame] + 50.0) / (pitch_ref[frame] + 50.0)
    h = ratio ** 1.2
    h = np.minimum(h, 12.0)
    h = np.where(h < 3.0, 0.0, h)
    disturbance_dens *= h


def _compute_delay(start: int, stop: int, search_range: int,
                   ts1: np.ndarray, ts2: np.ndarray) -> tuple[int, float]:
    n = stop - start
    pow2 = _nextpow2(2 * n)
    power1 = _pow_of(ts1, start, stop, stop - start) * n / pow2
    power2 = _pow_of(ts2, start, stop, stop - start) * n / pow2
    normalization = math.sqrt(power1 * power2)
    if power1 <= 1e-6 or power2 <= 1e-6:
        return 0, 0.0
    x1 = np.zeros(pow2, dtype=np.float64)
    x1[:n] = np.abs(ts1[start:stop])
    x2 = np.zeros(pow2, dtype=np.float64)
    x2[:n] = np.abs(ts2[start:stop])
    spec1 = np.fft.rfft(x1) / pow2
    spec2 = np.fft.rfft(x2)
    y = np.fft.irfft(np.conj(spec1) * spec2, pow2)
    best_delay = 0
    max_corr = 0.0
    for i in range(-search_range, 0):
        h = abs(float(y[i + pow2])) / normalization
        if h > max_corr:
            max_corr = h
            best_delay = i
    for i in range(0, search_range):
        h = abs(float(y[i])) / normalization
        if h > max_corr:
            max_corr = h
            best_delay = i
    return best_delay, max_corr


def _lpq_weight(start_frame: int, stop_frame: int, power_syllable: float,
                power_time: float, frame_disturbance: np.ndarray,
                time_weight: np.ndarray) -> float:
    result_time = 0.0
    total_time_weight_time = 0.0
    start_of_syllable = start_frame
    while start_of_syllable <= stop_frame:
        result_syllable = 0.0
        count_syllable = 0
        for frame in range(start_of_syllable,
                           start_of_syllable + NUMBER_OF_PSQM_FRAMES_PER_SYLLABE):
            if frame <= stop_frame:
                result_syllable += float(frame_disturbance[frame]) ** power_syllable
            count_syllable += 1
        result_syllable /= count_syllable
        result_syllable = result_syllable ** (1.0 / power_syllable)
        tw = float(time_weight[start_of_syllable - start_frame])
        result_time += (tw * result_syllable) ** power_time
        total_time_weight_time += tw ** power_time
        start_of_syllable += NUMBER_OF_PSQM_FRAMES_PER_SYLLABE // 2
    result_time /= total_time_weight_time
    result_time = result_time ** (1.0 / power_time)
    return result_time


def _psychoacoustic_model(ref: dict, deg: dict, err: dict, p: _Params) -> None:
    max_nsamples = max(ref["Nsamples"], deg["Nsamples"])
    nf = p.downsample * 8
    half = nf // 2
    nb = p.nb
    whanning = 0.5 * (1.0 - np.cos(TWOPI * np.arange(nf) / nf))
    ref_data = ref["data"]
    deg_data = deg["data"]

    skip_start = 0
    while True:
        s = float(np.abs(ref_data[p.sb + skip_start:p.sb + skip_start + 5]).sum())
        if s < CRITERIUM_FOR_SILENCE_OF_5_SAMPLES:
            skip_start += 1
        if not (s < CRITERIUM_FOR_SILENCE_OF_5_SAMPLES and skip_start < max_nsamples // 2):
            break
    skip_end = 0
    while True:
        base = max_nsamples - p.sb + p.pad - 1 - skip_end
        s = float(np.abs(ref_data[base - 4:base + 1]).sum())
        if s < CRITERIUM_FOR_SILENCE_OF_5_SAMPLES:
            skip_end += 1
        if not (s < CRITERIUM_FOR_SILENCE_OF_5_SAMPLES and skip_end < max_nsamples // 2):
            break
    start_frame = skip_start // half
    stop_frame = (max_nsamples - 2 * p.sb + p.pad - skip_end) // half - 1
    if stop_frame < 0:
        raise PesqError("signal too short for PESQ")

    n_frames = stop_frame + 1
    pitch_ref = np.zeros((n_frames, nb), dtype=np.float64)
    pitch_deg = np.zeros((n_frames, nb), dtype=np.float64)
    silent = np.zeros(n_frames, dtype=bool)
    frame_disturbance = np.zeros(n_frames, dtype=np.float64)
    frame_disturbance_asym = np.zeros(n_frames, dtype=np.float64)
    total_power_ref = np.zeros(n_frames, dtype=np.float64)
    frame_was_skipped = np.zeros(n_frames, dtype=bool)
    avg_ref = np.zeros(nb, dtype=np.float64)
    avg_deg = np.zeros(nb, dtype=np.float64)
    loud_ref = np.zeros(nb, dtype=np.float64)
    loud_deg = np.zeros(nb, dtype=np.float64)

    for frame in range(n_frames):
        start_sample_ref = p.sb + frame * half
        hz_ref = _short_term_fft(nf, ref, whanning, start_sample_ref)
        if err["Nutterances"] < 1:
            raise PesqError("no utterances detected")
        utt = err["Nutterances"] - 1
        while utt >= 0 and err["Utt_Start"][utt] * p.downsample > start_sample_ref:
            utt -= 1
        delay = err["Utt_Delay"][utt] if utt >= 0 else err["Utt_Delay"][0]
        start_sample_deg = start_sample_ref + delay
        if 0 < start_sample_deg and start_sample_deg + nf < max_nsamples + p.pad:
            hz_deg = _short_term_fft(nf, deg, whanning, start_sample_deg)
        else:
            hz_deg = np.zeros(half, dtype=np.float64)
        _freq_warping(hz_ref, pitch_ref, frame, p)
        _freq_warping(hz_deg, pitch_deg, frame, p)
        total_audible_ref = _total_audible(frame, pitch_ref, 1e2, p)
        silent[frame] = total_audible_ref < 1e7

    total_frames = (max_nsamples - 2 * p.sb + p.pad) // half - 1
    _time_avg_audible_of(n_frames, silent, pitch_ref, avg_ref, total_frames, p)
    _time_avg_audible_of(n_frames, silent, pitch_deg, avg_deg, total_frames, p)
    _freq_resp_compensation(n_frames, pitch_ref, avg_ref, avg_deg, 1000.0, p)

    old_scale = 1.0
    there_is_a_bad_frame = False
    for frame in range(n_frames):
        total_audible_ref = _total_audible(frame, pitch_ref, 1.0, p)
        total_audible_deg = _total_audible(frame, pitch_deg, 1.0, p)
        total_power_ref[frame] = total_audible_ref
        scale = (total_audible_ref + 5e3) / (total_audible_deg + 5e3)
        if frame > 0:
            scale = 0.2 * old_scale + 0.8 * scale
        old_scale = scale
        scale = min(max(scale, 3e-4), 5.0)
        pitch_deg[frame] *= scale
        _intensity_warping_of(loud_ref, frame, pitch_ref, p)
        _intensity_warping_of(loud_deg, frame, pitch_deg, p)
        disturbance = loud_deg - loud_ref
        deadzone = np.minimum(loud_deg, loud_ref) * 0.25
        d = disturbance.copy()
        m = deadzone
        disturbance = np.where(d > m, d - m, np.where(d < -m, d + m, 0.0))
        frame_disturbance[frame] = _pseudo_lp(disturbance, D_POW_F, p)
        if frame_disturbance[frame] > THRESHOLD_BAD_FRAMES:
            there_is_a_bad_frame = True
        _multiply_with_asymmetry_factor(disturbance, frame, pitch_ref, pitch_deg, p)
        frame_disturbance_asym[frame] = _pseudo_lp(disturbance, A_POW_F, p)

    for utt in range(1, err["Nutterances"]):
        frame1 = int(math.floor(
            ((err["Utt_Start"][utt] - SEARCHBUFFER) * p.downsample + err["Utt_Delay"][utt]) / half))
        j = _cdiv(int((err["Utt_End"][utt - 1] - SEARCHBUFFER) * p.downsample
                      + err["Utt_Delay"][utt - 1]), half)
        delay_jump = err["Utt_Delay"][utt] - err["Utt_Delay"][utt - 1]
        if frame1 > j:
            frame1 = j
        if frame1 < 0:
            frame1 = 0
        if delay_jump < -half:
            frame2 = _cdiv((err["Utt_Start"][utt] - SEARCHBUFFER) * p.downsample
                           + max(0, abs(delay_jump)), half) + 1
            for frame in range(frame1, frame2 + 1):
                if frame < stop_frame:
                    frame_was_skipped[frame] = True
                    frame_disturbance[frame] = 0.0
                    frame_disturbance_asym[frame] = 0.0

    nn = p.pad + max_nsamples
    tweaked_deg = np.zeros(nn, dtype=np.float64)
    idx_range = np.arange(p.sb, nn - p.sb)
    starts = np.array([err["Utt_Start"][u] * p.downsample for u in range(err["Nutterances"])])
    delays_arr = np.array([err["Utt_Delay"][u] for u in range(err["Nutterances"])])
    utt_idx = np.searchsorted(starts, idx_range, side="right") - 1
    delays = np.where(utt_idx >= 0, delays_arr[np.clip(utt_idx, 0, None)], err["Utt_Delay"][0])
    j_idx = np.clip(idx_range + delays, p.sb, nn - p.sb - 1).astype(np.int64)
    tweaked_deg[p.sb:nn - p.sb] = deg_data[j_idx]

    if there_is_a_bad_frame:
        frame_is_bad = frame_disturbance > THRESHOLD_BAD_FRAMES
        frame_is_bad[0] = False
        smeared = np.zeros(n_frames, dtype=bool)
        for frame in range(SMEAR_RANGE, stop_frame - SMEAR_RANGE):
            left = frame_is_bad[frame - SMEAR_RANGE:frame + 1].any()
            right = frame_is_bad[frame:frame + SMEAR_RANGE + 1].any()
            smeared[frame] = left and right
        bad_intervals = []
        frame = 0
        while frame <= stop_frame:
            while frame <= stop_frame and not smeared[frame]:
                frame += 1
            if frame <= stop_frame:
                start_f = frame
                while frame <= stop_frame and smeared[frame]:
                    frame += 1
                if frame <= stop_frame:
                    stop_f = frame
                    if stop_f - start_f >= MINIMUM_NUMBER_OF_BAD_FRAMES_IN_BAD_INTERVAL:
                        bad_intervals.append([start_f, stop_f])
        for bi in bad_intervals:
            if bi[1] > stop_frame:
                bi[1] = stop_frame
        search_range = SEARCH_RANGE_IN_TRANSFORM_LENGTH * nf
        delays_in_bad = []
        for start_f, stop_f in bad_intervals:
            start_sample = start_f * half + p.sb
            stop_sample = stop_f * half + nf + p.sb
            n_samples = stop_sample - start_sample
            ref_buf = np.zeros(2 * search_range + n_samples, dtype=np.float64)
            ref_buf[search_range:search_range + n_samples] = ref_data[start_sample:start_sample + n_samples]
            deg_buf = np.zeros(2 * search_range + n_samples, dtype=np.float64)
            jj = np.arange(start_sample - search_range, start_sample - search_range + len(deg_buf))
            jj = np.clip(jj, p.sb, max_nsamples - p.sb + p.pad - 1).astype(np.int64)
            deg_buf[:] = tweaked_deg[jj]
            delay, corr = _compute_delay(0, len(ref_buf), search_range, ref_buf, deg_buf)
            delays_in_bad.append(delay if corr >= 0.5 else 0)
        if bad_intervals:
            doubly = tweaked_deg.copy()
            for (start_f, stop_f), delay in zip(bad_intervals, delays_in_bad):
                start_sample = start_f * half + p.sb
                stop_sample = stop_f * half + nf + p.sb
                for i in range(start_sample, stop_sample):
                    j = min(max(i + delay, 0), max_nsamples - 1)
                    doubly[i] = tweaked_deg[j]
            untweaked = deg["data"]
            deg["data"] = doubly
            for (start_f, stop_f) in bad_intervals:
                for frame in range(start_f, stop_f):
                    start_sample_ref = p.sb + frame * half
                    hz_deg = _short_term_fft(nf, deg, whanning, start_sample_ref)
                    _freq_warping(hz_deg, pitch_deg, frame, p)
                old_scale = 1.0
                for frame in range(start_f, stop_f):
                    total_audible_ref = _total_audible(frame, pitch_ref, 1.0, p)
                    total_audible_deg = _total_audible(frame, pitch_deg, 1.0, p)
                    scale = (total_audible_ref + 5e3) / (total_audible_deg + 5e3)
                    if frame > 0:
                        scale = 0.2 * old_scale + 0.8 * scale
                    old_scale = scale
                    scale = min(max(scale, 3e-4), 5.0)
                    pitch_deg[frame] *= scale
                    _intensity_warping_of(loud_ref, frame, pitch_ref, p)
                    _intensity_warping_of(loud_deg, frame, pitch_deg, p)
                    disturbance = loud_deg - loud_ref
                    deadzone = np.minimum(loud_deg, loud_ref) * 0.25
                    d = disturbance.copy()
                    m = deadzone
                    disturbance = np.where(d > m, d - m, np.where(d < -m, d + m, 0.0))
                    frame_disturbance[frame] = min(
                        frame_disturbance[frame], _pseudo_lp(disturbance, D_POW_F, p))
                    _multiply_with_asymmetry_factor(disturbance, frame, pitch_ref, pitch_deg, p)
                    frame_disturbance_asym[frame] = min(
                        frame_disturbance_asym[frame], _pseudo_lp(disturbance, A_POW_F, p))
            deg["data"] = untweaked

    time_weight = np.ones(n_frames, dtype=np.float64)
    if n_frames > 1000:
        n = (max_nsamples - 2 * p.sb) // half - 1
        twf = (n - 1000.0) / 5500.0
        if twf > 0.5:
            twf = 0.5
        for frame in range(n_frames):
            time_weight[frame] = (1.0 - twf) + twf * frame / n
    for frame in range(n_frames):
        h = ((total_power_ref[frame] + 1e5) / 1e7) ** 0.04
        frame_disturbance[frame] /= h
        frame_disturbance_asym[frame] /= h
        if frame_disturbance[frame] > 45.0:
            frame_disturbance[frame] = 45.0
        if frame_disturbance_asym[frame] > 45.0:
            frame_disturbance_asym[frame] = 45.0
    d_indicator = _lpq_weight(start_frame, stop_frame, D_POW_S, D_POW_T,
                              frame_disturbance, time_weight)
    a_indicator = _lpq_weight(start_frame, stop_frame, A_POW_S, A_POW_T,
                              frame_disturbance_asym, time_weight)
    err["pesq_mos"] = 4.5 - D_WEIGHT * d_indicator - A_WEIGHT * a_indicator


def pesq(ref: np.ndarray, deg: np.ndarray, sr: int, mode: str = "wb") -> float:
    """PESQ MOS-LQO of ``deg`` against clean reference ``ref`` at ``sr`` Hz.

    ``sr`` must be 8000 (narrowband, mode='nb') or 16000 (mode='wb' or 'nb').
    Both signals must be mono, same length, at least 1/4 s long.
    """
    p = _Params(int(sr), mode)
    ref = np.asarray(ref, dtype=np.float64).ravel()
    deg = np.asarray(deg, dtype=np.float64).ravel()
    if len(ref) != len(deg):
        raise PesqError("reference and degraded must have the same length")
    if len(ref) == 0:
        raise PesqError("empty signal")
    max_val = max(float(np.max(np.abs(ref))), float(np.max(np.abs(deg))))
    if max_val <= 0.0:
        raise PesqError("silent signal")
    ref = ref / max_val
    deg = deg / max_val
    ref_info = _new_signal(ref, p)
    deg_info = _new_signal(deg, p)
    err = _new_error(mode)
    if (ref_info["Nsamples"] - 2 * p.sb < p.fs // 4
            or deg_info["Nsamples"] - 2 * p.sb < p.fs // 4):
        raise PesqError("reference or degraded below 1/4 second")
    max_nsamples = max(ref_info["Nsamples"], deg_info["Nsamples"])
    _fix_power_level(ref_info, max_nsamples, p)
    _fix_power_level(deg_info, max_nsamples, p)
    if mode == "nb":
        _apply_filter(ref_info["data"], ref_info["Nsamples"], STANDARD_IRS_FILTER_DB, p)
        _apply_filter(deg_info["data"], deg_info["Nsamples"], STANDARD_IRS_FILTER_DB, p)
    else:
        for info in (ref_info, deg_info):
            data = info["data"]
            ns = info["Nsamples"]
            for i in range(16):
                data[p.sb + i - 1] *= i / 16.0
                data[ns - p.sb - i] *= i / 16.0
            seg = data[p.sb:ns - p.sb]
            data[p.sb:ns - p.sb] = _iir_sos(seg, p.wb_iir)
    model_ref = ref_info["data"].copy()
    model_deg = deg_info["data"].copy()
    _input_filter(ref_info, deg_info, p)
    _apply_vad(ref_info, p)
    _apply_vad(deg_info, p)
    _crude_align(ref_info, deg_info, err, WHOLE_SIGNAL, p)
    _utterance_locate(ref_info, deg_info, err, p)
    ref_info["data"] = model_ref
    deg_info["data"] = model_deg
    target = max_nsamples + p.pad
    if len(ref_info["data"]) < target:
        ref_info["data"] = np.concatenate([ref_info["data"], np.zeros(target - len(ref_info["data"]))])
    if len(deg_info["data"]) < target:
        deg_info["data"] = np.concatenate([deg_info["data"], np.zeros(target - len(deg_info["data"]))])
    _psychoacoustic_model(ref_info, deg_info, err, p)
    if mode == "nb":
        return 0.999 + 4.0 / (1.0 + math.exp(-1.4945 * err["pesq_mos"] + 4.6607))
    return 0.999 + 4.0 / (1.0 + math.exp(-1.3669 * err["pesq_mos"] + 3.8224))


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 4:
        print("usage: pesq_pure.py REF.wav DEG.wav {8000|16000} [nb|wb]")
        raise SystemExit(2)
    import soundfile as sf
    r, sr = sf.read(sys.argv[1], dtype="float64", always_2d=True)
    d, sr2 = sf.read(sys.argv[2], dtype="float64", always_2d=True)
    if sr != sr2:
        raise SystemExit("sample rates differ")
    mode = sys.argv[4] if len(sys.argv) > 4 else ("wb" if int(sys.argv[3]) == 16000 else "nb")
    print(f"{pesq(r.mean(axis=1), d.mean(axis=1), int(sys.argv[3]), mode):.4f}")
