"""
solver.py -- physics and numerics of the 1D slab waveguide (TE and TM modes).
No plotting and no global parameters: every function receives what it needs, so
validate.py, interactive.py and eim.py can all import it.

Equations (k0 = 2 pi / lambda, n_eff = beta / k0, guided: n_clad < n_eff < n_core)
  TE (field Ey):  d2E/dx2 + [k0^2 n^2 - beta^2] E = 0              E and E' continuous
  TM (field Hy):  d/dx[ (1/n^2) dH/dx ] + [k0^2 - beta^2/n^2] H = 0   H and (1/n^2)H' continuous
Numerics: finite differences -> tridiagonal eigenproblem for beta^2.
Units: lengths in micrometres (um).
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal       # fast solver for tridiagonal matrices
from scipy.optimize import brentq               # root finder for the analytic mode equation


# ======================================================================
# 1. Index profiles
# ======================================================================
def step_profile(x, w, n_core, n_clad, interface="average"):
    """n(x)^2 of a step-index slab of full width w centred at x = 0.

    interface = "inclusive": nodes with |x| <= a count as core (first-order error).
    interface = "average"  : nodes exactly at |x| = a get the mean of n_core^2 and
                             n_clad^2 (second-order error).
    """
    a = w / 2
    r = np.abs(x)
    n2 = np.where(r < a, n_core**2, n_clad**2).astype(float)
    on_edge = np.isclose(r, a)                           # nodes sitting exactly on the interface
    if interface == "inclusive":
        n2[on_edge] = n_core**2
    elif interface == "average":
        n2[on_edge] = 0.5 * (n_core**2 + n_clad**2)
    else:
        raise ValueError("interface must be 'inclusive' or 'average'")
    return n2


def midpoints(x):
    """Positions halfway between neighbouring grid nodes (needed by the TM equation)."""
    return 0.5 * (x[:-1] + x[1:])


# ======================================================================
# 2. Numerical solver (TE and TM)
# ======================================================================
def solve_modes(n2, x, lam, n_clad, n_core=None, max_modes=10, pol="TE", n2_half=None):
    """Return a list of (n_eff, field) for the guided modes, highest n_eff first.

    n2      : n(x)^2 on the nodes x.
    pol     : "TE" (field Ey) or "TM" (field Hy).
    n2_half : n(x)^2 at the midpoints between nodes (TM only). If omitted it is the
              average of the two neighbouring node values. For a step profile pass
              step_profile(midpoints(x), ...) -- it makes the interface condition exact.
    Fields live on the interior nodes x[1:-1], peak |field| = 1, main lobe positive.
    n_core is optional: if given, modes with n_eff >= n_core are also rejected.
    """
    dx = x[1] - x[0]
    k0 = 2 * np.pi / lam
    if pol == "TE":
        diag = -2.0 / dx**2 + k0**2 * n2[1:-1]           # main diagonal
        off = np.ones(len(diag) - 1) / dx**2             # off-diagonals
        scale = None
    elif pol == "TM":
        if n2_half is None:
            n2_half = 0.5 * (n2[:-1] + n2[1:])
        q = 1.0 / n2_half                                # q = 1/n^2 on the segments between nodes
        q_plus, q_minus = q[1:], q[:-1]                  # segment to the right / left of each interior node
        a_diag = -(q_plus + q_minus) / dx**2 + k0**2
        a_off = q[1:-1] / dx**2
        b = 0.5 * (q_plus + q_minus)                     # cell-average of 1/n^2 at each node
        scale = 1.0 / np.sqrt(b)                         # A H = beta^2 B H  ->  symmetric tridiagonal form
        diag = a_diag * scale**2
        off = a_off * scale[:-1] * scale[1:]
    else:
        raise ValueError("pol must be 'TE' or 'TM'")

    M = len(diag)
    k = min(max_modes, M)
    # Guided modes have the LARGEST beta^2: ask only for the top k eigenvalues.
    beta2, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(M - k, M - 1))
    order = np.argsort(beta2)[::-1]                      # fundamental mode first
    beta2, vecs = beta2[order], vecs[:, order]

    modes = []
    for b2, v in zip(beta2, vecs.T):
        if b2 <= 0:
            continue
        n_eff = np.sqrt(b2) / k0
        if n_eff <= n_clad or (n_core is not None and n_eff >= n_core):
            continue                                     # not guided
        if scale is not None:
            v = v * scale                                # back from the symmetric form to H
        v = v / np.max(np.abs(v))                        # peak amplitude = 1
        v = v * np.sign(v[np.argmax(np.abs(v))])         # eigenvector sign is arbitrary: fix it
        modes.append((n_eff, v))
    return modes


def solve_step(x, w, lam, n_core, n_clad, pol="TE", max_modes=10, interface="average"):
    """Convenience wrapper: step-index slab, correct midpoint profile for TM."""
    n2 = step_profile(x, w, n_core, n_clad, interface)
    n2h = step_profile(midpoints(x), w, n_core, n_clad, interface)
    return solve_modes(n2, x, lam, n_clad, n_core, max_modes, pol, n2h)


# ======================================================================
# 3. Analytic reference: all modes, TE and TM
# ======================================================================
def analytic_modes(w, lam, n_core, n_clad, pol="TE"):
    """Exact guided modes of the symmetric step-index slab.

    Unified mode equation (m = 0, 1, 2, ... counts zero crossings):
        u * tan(u - m*pi/2) = p * sqrt(V^2 - u^2),     p = 1 (TE),  p = (n_core/n_clad)^2 (TM)
    with root u in (m*pi/2, min(V, (m+1)*pi/2)). Mode m exists when V > m*pi/2.
    Returns V and a list of (m, u, wv, n_eff), with wv = sqrt(V^2 - u^2).
    """
    a = w / 2
    k0 = 2 * np.pi / lam
    V = k0 * a * np.sqrt(n_core**2 - n_clad**2)
    p = 1.0 if pol == "TE" else (n_core / n_clad)**2
    modes, m = [], 0
    while m * np.pi / 2 < V:
        lo = m * np.pi / 2 + 1e-9                        # stay inside the bracket: tan has a pole at the top
        hi = min(V, (m + 1) * np.pi / 2) - 1e-9
        f = lambda u, m=m: u * np.tan(u - m * np.pi / 2) - p * np.sqrt(V**2 - u**2)
        u = brentq(f, lo, hi)
        wv = np.sqrt(V**2 - u**2)
        modes.append((m, u, wv, np.sqrt(n_core**2 - (u / (k0 * a))**2)))
        m += 1
    return V, modes


def analytic_field(m, x, w, u, wv):
    """Analytic field of mode m (peak 1): cos/sin in the core, exponential decay outside.
    Valid for Ey (TE) and for Hy (TM): both are continuous at the interfaces."""
    a = w / 2
    r = np.abs(x)
    if m % 2 == 0:                                       # even mode
        core = np.cos(u * x / a)
        clad = np.cos(u) * np.exp(-wv * (r - a) / a)
    else:                                                # odd mode
        core = np.sin(u * x / a)
        clad = np.sign(x) * np.sin(u) * np.exp(-wv * (r - a) / a)
    field = np.where(r <= a, core, clad)
    return field / np.max(np.abs(field))


def te0_analytic(w, lam, n_core, n_clad):
    """Kept from v1: V, u, wv and n_eff of TE0."""
    V, modes = analytic_modes(w, lam, n_core, n_clad, "TE")
    _, u, wv, n_eff = modes[0]
    return V, u, wv, n_eff


def te0_field(x, w, u, wv):
    """Kept from v1: analytic TE0 field."""
    return analytic_field(0, x, w, u, wv)


# ======================================================================
# 4. Group index   n_g = c * d(beta)/d(omega) = n_eff - lambda * d(n_eff)/d(lambda)
#    (waveguide dispersion only: n_core and n_clad are held constant)
# ======================================================================
def group_indices(n2, x, lam, n_clad, n_core=None, pol="TE", n2_half=None, rel_h=1e-3, max_modes=10):
    """Group index of every guided mode, by central finite difference in wavelength.
    Returns a list (one entry per mode found at lam, fundamental first)."""
    h = rel_h * lam
    kw = dict(n_clad=n_clad, n_core=n_core, pol=pol, n2_half=n2_half, max_modes=max_modes)
    m0 = solve_modes(n2, x, lam, **kw)
    mp = solve_modes(n2, x, lam + h, **kw)
    mm = solve_modes(n2, x, lam - h, **kw)
    out = []
    for i, (ne, _) in enumerate(m0):
        if i < len(mp) and i < len(mm):                  # mode must exist at lam +- h
            out.append(ne - lam * (mp[i][0] - mm[i][0]) / (2 * h))
        else:
            out.append(np.nan)                           # too close to cutoff to differentiate
    return out


def group_index_energy(n2, x, n_eff, field, pol="TE", n2_half=None):
    """Group index straight from the mode field (Hellmann-Feynman: no wavelength sweep).

    TE:  n_g = integral(n^2 E^2) / ( n_eff * integral(E^2) )
    TM:  n_g = integral(H^2) / ( n_eff * integral(H^2 / n^2) )
    Exact derivative of the discrete eigenvalue, so it matches group_indices to ~1e-6.
    """
    if pol == "TE":
        return np.sum(n2[1:-1] * field**2) / (n_eff * np.sum(field**2))
    if n2_half is None:
        n2_half = 0.5 * (n2[:-1] + n2[1:])
    q = 1.0 / n2_half
    b = 0.5 * (q[1:] + q[:-1])
    return np.sum(field**2) / (n_eff * np.sum(b * field**2))


def analytic_group_index(w, lam, n_core, n_clad, pol="TE", m=0, rel_h=1e-4):
    """Exact-n_eff finite-difference group index of mode m (reference for the numerics)."""
    h = rel_h * lam
    ne = lambda l: analytic_modes(w, l, n_core, n_clad, pol)[1][m][3]
    return ne(lam) - lam * (ne(lam + h) - ne(lam - h)) / (2 * h)
