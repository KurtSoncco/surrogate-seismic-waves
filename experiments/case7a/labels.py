"""Surface / input-motion transfer functions shared by Case 7 and training runs.

Both Case 7 and the seiskit training runs inject a known velocity wavelet
through a Lysmer base, so surface / input is defined at every x. The single
Case 7 downhole is not: it is the local within motion at x = 0 only.

The injected record differs from the true outcrop motion by a constant that
depends on the injection convention (dashpot scaling, the factor of 2). That
constant is calibrated once per convention against vertical-SH theory in a
laterally uniform zone, where 2D and 1D must agree.
"""

from __future__ import annotations

import math

import numpy as np

N_FREQ = 1000
SMOOTH_COEFF = 500
TRUSTED_BAND_HZ = (0.1, 2.5)
CORE_BAND_HZ = (0.4, 2.5)
CALIBRATION_BAND_HZ = (0.4, 2.0)
# One FFT window for every vardomain label source, longer than any record (2^17 samples at 0.01 s).
LABEL_WINDOW_S = 1310.72


def case7_input_acceleration(ricker_velocity: np.ndarray, time_out: np.ndarray, dt_in: float = 0.01) -> np.ndarray:
    """Case 7 ``ricker.in`` is a velocity at ``dt_in``. Returns acceleration on ``time_out``."""
    t_in = np.arange(ricker_velocity.size, dtype=np.float64) * dt_in
    vel = np.interp(np.asarray(time_out, dtype=np.float64), t_in, ricker_velocity.astype(np.float64))
    return np.gradient(vel, np.asarray(time_out, dtype=np.float64))


def seiskit_input_acceleration(
    motion_freq: float, t_shift: float, time_out: np.ndarray, ricker_is: str = "acceleration"
) -> np.ndarray:
    """Input acceleration of a seiskit run, sampled on ``time_out``.

    Current seiskit integrates the Ricker acceleration to the injected
    velocity (``ricker_is='acceleration'``). The original in-distribution
    campaign injected the Ricker itself as velocity (``'velocity'``).
    """
    t = np.asarray(time_out, dtype=np.float64)
    arg = (math.pi * float(motion_freq) * (t - float(t_shift))) ** 2
    ricker = (1.0 - 2.0 * arg) * np.exp(-arg)
    if ricker_is == "acceleration":
        return ricker
    if ricker_is == "velocity":
        return np.gradient(ricker, t)
    raise ValueError(f"ricker_is must be 'acceleration' or 'velocity', got {ricker_is!r}")


def tf_over_input(
    surface: np.ndarray, input_acc: np.ndarray, dt: float, ttf_batch, window_s: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Konno-Ohmachi |FAS(surface)| / |FAS(input)|. ``surface`` is (n_time, n_chan).

    ``window_s`` fixes the FFT length in seconds, so records of any length and
    time step share one bin spacing. None keeps seiskit's
    ``next_fast_len(max(n, 8192))``, which depends on the record.
    """
    surf = np.ascontiguousarray(np.asarray(surface, dtype=np.float64).T)
    base = np.repeat(np.asarray(input_acc, dtype=np.float64)[None, :], surf.shape[0], axis=0)
    nfreq = None
    if window_s is not None:
        nfreq = int(round(float(window_s) / float(dt)))
        if nfreq < surf.shape[1]:
            raise ValueError(f"record of {surf.shape[1] * dt:.1f} s exceeds the {window_s} s analysis window")
    freq, mag = ttf_batch(base, surf, dt=float(dt), n_points=N_FREQ, smooth_coeff=SMOOTH_COEFF, dz=1.0, nfreq=nfreq)
    return freq.astype(np.float64), mag.astype(np.float64)


def band_mask(freq: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    return (freq >= band[0]) & (freq <= band[1])


def calibrate_input_scale(
    tf_ratio: np.ndarray,
    tf_1d: np.ndarray,
    freq: np.ndarray,
    band: tuple[float, float] = CALIBRATION_BAND_HZ,
) -> float:
    """Median of ratio / 1D over the band and all supplied (laterally uniform) columns."""
    m = band_mask(freq, band)
    return float(np.median(np.asarray(tf_ratio)[..., m] / np.asarray(tf_1d)[..., m]))


def complex_tf_over_input(
    surface: np.ndarray,
    input_acc: np.ndarray,
    dt: float,
    freq_target: np.ndarray,
    *,
    scale: float = 1.0,
    window_s: float | None = LABEL_WINDOW_S,
    water_level: float = 1e-6,
) -> np.ndarray:
    """Complex surface / (scale * input) transfer function on ``freq_target`` (e^{+i w t} convention).

    Uses water-level regularized deconvolution in the frequency domain with a
    fixed FFT length ``window_s``. Note that ``np.fft.rfft`` uses ``e^{-i w t}``;
    taking the complex conjugate puts the transfer function into the ``e^{+i w t}``
    convention of ``section_1d.outcrop_tf_rayleigh``.

    Args:
        surface: ``(n_time, n_chan)`` surface accelerations.
        input_acc: ``(n_time,)`` injected input acceleration.
        dt: sample interval [s].
        freq_target: ``(n_freq,)`` target frequency axis [Hz].

    Returns:
        ``(n_chan, n_freq)`` complex64 array.
    """
    surf = np.asarray(surface, dtype=np.float64)
    if surf.ndim == 1:
        surf = surf[:, None]
    inp = np.asarray(input_acc, dtype=np.float64)
    n_time = surf.shape[0]
    n_fft = int(round(float(window_s) / float(dt))) if window_s is not None else max(n_time, 8192)
    if n_fft < n_time:
        n_fft = n_time
    # Standard rfft gives H(w) = exp(-i w tau) for causal delay tau, matching
    # the causal phase of section_1d.outcrop_tf_rayleigh.
    s_fft = np.fft.rfft(surf, n=n_fft, axis=0)  # (n_bins, n_chan)
    i_fft = np.fft.rfft(inp, n=n_fft)  # (n_bins,)
    i_pow = np.abs(i_fft) ** 2
    wl = float(water_level) * float(np.max(i_pow))
    h_full = (s_fft * np.conj(i_fft)[:, None]) / ((i_pow + wl)[:, None] * float(scale))
    f_fft = np.fft.rfftfreq(n_fft, d=float(dt))
    f_tgt = np.asarray(freq_target, dtype=np.float64)
    re = np.stack([np.interp(f_tgt, f_fft, h_full[:, c].real) for c in range(surf.shape[1])], axis=0)
    im = np.stack([np.interp(f_tgt, f_fft, h_full[:, c].imag) for c in range(surf.shape[1])], axis=0)
    return (re + 1j * im).astype(np.complex64)


def tail_energy_ratio(surface: np.ndarray, tail_frac: float = 0.10) -> float:
    """Fraction of surface acceleration energy remaining in the last ``tail_frac`` of the record."""
    arr = np.asarray(surface, dtype=np.float64)
    n = arr.shape[0]
    cut = max(1, int(round((1.0 - float(tail_frac)) * n)))
    total = float(np.sum(arr * arr))
    if total <= 0.0:
        return 0.0
    return float(np.sum(arr[cut:] * arr[cut:]) / total)


def half_record_truncation_l1(
    surface: np.ndarray,
    input_acc: np.ndarray,
    dt: float,
    freq_target: np.ndarray,
    *,
    band: tuple[float, float] = (0.1, 0.4),
    window_s: float | None = LABEL_WINDOW_S,
) -> float:
    """Mean |log|TF_T| - log|TF_{T/2}|| on ``band`` to quantify record-length leakage."""
    half = surface.shape[0] // 2
    h_full = complex_tf_over_input(surface, input_acc, dt, freq_target, window_s=window_s)
    h_half = complex_tf_over_input(surface[:half], input_acc[:half], dt, freq_target, window_s=window_s)
    m = band_mask(freq_target, band)
    lf = np.log(np.maximum(np.abs(h_full[:, m]), 1e-6))
    lh = np.log(np.maximum(np.abs(h_half[:, m]), 1e-6))
    return float(np.mean(np.abs(lf - lh)))
