"""
optical_channel.py -- Dispersive optical channel models for V2.0 QPSK simulation.

Includes:
  1. Sellmeier material dispersion for crystalline Silicon (Salzberg & Villa, 1957)
     and fused Silica SiO2 (Malitson, 1965).
  2. 2D SOI strip waveguide dispersion via Effective Index Method (eim.py) with
     explicit caveat regarding high-contrast EIM approximation error.
  3. Standard Single-Mode Fiber (SSMF) dispersion model for km-scale links where
     L ~ L_D is physically realizable without prohibitive propagation loss.
  4. Tail-preserving FFT chromatic dispersion filter H(w) = exp(-j * 0.5 * beta2 * w^2 * L).
"""
import numpy as np
from scipy.fft import fft, ifft, fftfreq, next_fast_len
import eim as E

C_LIGHT = 299_792_458.0  # m / s


def n_silicon_sellmeier(lam_um):
    """Refractive index of crystalline Silicon (1.36 - 11 um), Salzberg & Villa (1957)."""
    l2 = np.asarray(lam_um, dtype=float) ** 2
    n2 = (
        1.0
        + 10.6684293 * l2 / (l2 - 0.301516485 ** 2)
        + 0.0030434748 * l2 / (l2 - 1.13475115 ** 2)
        + 1.54133408 * l2 / (l2 - 1104.0 ** 2)
    )
    return np.sqrt(n2)


def n_silica_sellmeier(lam_um):
    """Refractive index of fused Silica SiO2 (0.21 - 3.71 um), Malitson (1965)."""
    l2 = np.asarray(lam_um, dtype=float) ** 2
    n2 = (
        1.0
        + 0.6961663 * l2 / (l2 - 0.0684043 ** 2)
        + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
        + 0.8974794 * l2 / (l2 - 9.896161 ** 2)
    )
    return np.sqrt(n2)


def soi_strip_dispersion_eim(
    w_um=0.50,
    h_um=0.22,
    lam0_um=1.55,
    pol="TE",
    include_material_dispersion=True,
    rel_h=2e-3,
    dx=0.005,
):
    """Compute n_eff, n_g, D, and beta_2 of a 2D SOI strip waveguide via EIM.

    Parameters
    ----------
    w_um, h_um : float
        Waveguide width and height in micrometres.
    lam0_um : float
        Operating wavelength in micrometres.
    pol : {"TE", "TM"}
        EIM quasi-polarization.
    include_material_dispersion : bool
        If True, recompute silicon and silica indices at each wavelength sample.
        If False, hold both material indices fixed at lam0_um, isolating the
        waveguide-geometry contribution to dispersion.
    rel_h : float
        Relative wavelength step for the central finite differences:
        h_lambda = rel_h * lam0_um.
    dx : float
        Requested lateral EIM grid step in micrometres. The EIM solver adjusts
        it slightly, if needed, so the waveguide sidewalls fall on grid nodes.

    Notes
    -----
    D uses a central second difference of n_eff(lambda). Its numerical value
    must therefore be checked against both rel_h and dx. The EIM itself remains
    an approximation for high-index-contrast SOI waveguides.
    """
    if not np.isfinite(lam0_um) or lam0_um <= 0.0:
        raise ValueError("lam0_um must be a positive finite wavelength.")
    if not np.isfinite(rel_h) or not (0.0 < rel_h < 1.0):
        raise ValueError("rel_h must be finite and between 0 and 1.")
    if not np.isfinite(dx) or dx <= 0.0:
        raise ValueError("dx must be a positive finite grid step in micrometres.")
    if pol not in ("TE", "TM"):
        raise ValueError("pol must be 'TE' or 'TM'.")

    h = rel_h * lam0_um

    def get_neff(lam):
        if include_material_dispersion:
            nc = float(n_silicon_sellmeier(lam))
            ncl = float(n_silica_sellmeier(lam))
        else:
            nc = float(n_silicon_sellmeier(lam0_um))
            ncl = float(n_silica_sellmeier(lam0_um))

        res = E.eim(w_um, h_um, lam, nc, ncl, pol=pol, dx=dx)
        if res is None or not res["modes"]:
            raise ValueError(
                f"Quasi-{pol}0 is below cutoff at lambda={lam:.6f} um."
            )
        return float(res["modes"][0][0])

    n_m = get_neff(lam0_um - h)
    n_0 = get_neff(lam0_um)
    n_p = get_neff(lam0_um + h)

    dn_dlam_um = (n_p - n_m) / (2.0 * h)
    d2n_dlam2_um2 = (n_p - 2.0 * n_0 + n_m) / (h ** 2)
    n_g = n_0 - lam0_um * dn_dlam_um

    lam0_m = lam0_um * 1e-6
    D_si = -(lam0_m / C_LIGHT) * (d2n_dlam2_um2 * 1e12)           # s / m^2
    beta2_si = -(lam0_m ** 2 / (2.0 * np.pi * C_LIGHT)) * D_si    # s^2 / m

    return dict(
        n_eff=n_0,
        n_g=n_g,
        D_si=D_si,
        D_ps_nm_km=D_si * 1e6,
        beta2_si=beta2_si,
        beta2_ps2_km=beta2_si * 1e27,
    )


def ssmf_dispersion(lam0_um=1.55, D_ps_nm_km=17.0):
    """Standard Single-Mode Silica Fiber (SSMF) dispersion parameters at lam0."""
    lam0_m = lam0_um * 1e-6
    D_si = D_ps_nm_km * 1e-6
    beta2_si = -(lam0_m ** 2 / (2.0 * np.pi * C_LIGHT)) * D_si
    return dict(
        D_si=D_si,
        D_ps_nm_km=D_ps_nm_km,
        beta2_si=beta2_si,
        beta2_ps2_km=beta2_si * 1e27,
    )


def dispersion_length_m(symbol_rate_hz, beta2_si):
    """Characteristic dispersion length L_D = T_s^2 / |beta_2| in meters."""
    if abs(beta2_si) < 1e-35:
        return np.inf
    ts = 1.0 / symbol_rate_hz
    return (ts ** 2) / abs(beta2_si)


def dispersion_guard_samples(fs_hz, beta2_si, length_m):
    """One-sided temporal broadening (in samples) caused by GVD over length_m."""
    if length_m == 0.0 or beta2_si == 0.0:
        return 0
    # Max instantaneous frequency in baseband is fs_hz / 2 => w_max = pi * fs_hz
    # Group delay spread across +/- w_max is |beta2| * w_max * |L|
    max_delay_s = abs(beta2_si) * (np.pi * fs_hz) * abs(length_m)
    return int(np.ceil(2.0 * max_delay_s * fs_hz)) + 64


def apply_chromatic_dispersion(wave, fs_hz, beta2_si, length_m, pad_guard=0):
    """Apply linear chromatic dispersion H(w) = exp(-j * 0.5 * beta2 * w^2 * L).

    If pad_guard > 0, zero-pads symmetrically before filtering and returns the
    expanded buffer of length len(wave) + 2*pad_guard so dispersed pulse tails
    are preserved without truncation up to extreme propagation lengths.
    """
    if length_m == 0.0 or beta2_si == 0.0:
        if pad_guard > 0:
            return np.pad(wave, (pad_guard, pad_guard))
        return wave.copy()

    work = np.pad(wave, (pad_guard, pad_guard)) if pad_guard > 0 else wave
    guard = dispersion_guard_samples(fs_hz, beta2_si, length_m)
    n_fft = next_fast_len(len(work) + 2 * guard)

    freqs_hz = fftfreq(n_fft, d=1.0 / fs_hz)
    omega = 2.0 * np.pi * freqs_hz
    H_disp = np.exp(-0.5j * beta2_si * (omega ** 2) * length_m)

    out = ifft(fft(work, n=n_fft) * H_disp)[: len(work)]
    return out

