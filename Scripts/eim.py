"""
eim.py -- 2D waveguides by the Effective Index Method (EIM), plus a 2D scalar
finite-difference solver used as an independent reference.

Geometry (all lengths in um), symmetric cladding n_clad all around:
    buried channel : core W wide (x) and H tall (y)                    (h_outer = 0)
    rib / ridge    : ridge W x H on top of a thinner core layer of
                     thickness h_outer that extends to |x| -> infinity  (h_outer > 0)

EIM in two 1D steps:
  1. Slice vertically. Solve a slab in y of thickness H (inside the ridge) and h_outer
     (outside it). Each slab gives an effective index: n_ridge and n_outer.
  2. Solve a slab in x of width W with core index n_ridge and cladding index n_outer.
Polarisation: for "quasi-TE" (E mostly along x) the y-slab sees E parallel to its
layers -> TE equation, and the x-slab sees E perpendicular to its interfaces -> TM
equation. For "quasi-TM" the roles swap. This is why the TM solver is needed.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from solver import step_profile, midpoints, solve_modes, analytic_modes


def _slab_neff(thickness, lam, n_core, n_clad, pol, mode=0):
    """n_eff of one vertical slab (exact analytic root). None if the mode is not guided."""
    if thickness <= 0:
        return None
    _, modes = analytic_modes(thickness, lam, n_core, n_clad, pol)
    return modes[mode][3] if len(modes) > mode else None


def eim(W, H, lam, n_core, n_clad, pol="TE", h_outer=0.0, y_mode=0, L=None, dx=0.01, max_modes=4):
    """Effective-index solution of a 2D waveguide.

    Returns a dict with
        n_ridge, n_outer : the two effective indices of the vertical slabs
        modes            : list of (n_eff, X(x)) lateral modes m = 0, 1, ...
        x                : x grid of the fields
        Y, y             : field and grid of the vertical (y_mode) slab mode
    or None if the vertical slab cannot guide.
    """
    pol_y = "TE" if pol == "TE" else "TM"
    pol_x = "TM" if pol == "TE" else "TE"
    n_ridge = _slab_neff(H, lam, n_core, n_clad, pol_y, y_mode)
    if n_ridge is None:
        return None
    n_outer = _slab_neff(h_outer, lam, n_core, n_clad, pol_y, y_mode) if h_outer > 0 else None
    if n_outer is None:
        n_outer = n_clad                                  # no layer outside the ridge: plain cladding

    a = W / 2
    if L is None:                                         # box large enough for the lateral decay
        wv_guess = max(np.sqrt(max(n_ridge**2 - n_outer**2, 1e-6)) * 2 * np.pi / lam, 0.05)
        L = a + max(6.0, 10.0 / wv_guess)
    # Put the ridge edges x = +-a exactly on grid nodes (second-order accuracy needs this):
    # shrink dx slightly so that a/dx is an integer, and make L a whole number of cells.
    dx = a / max(1, int(round(a / dx)))
    L = np.ceil(L / dx) * dx
    x = np.linspace(-L, L, int(round(2 * L / dx)) + 1)
    n2 = step_profile(x, W, n_ridge, n_outer)
    n2h = step_profile(midpoints(x), W, n_ridge, n_outer)
    modes = solve_modes(n2, x, lam, n_outer, n_ridge, max_modes, pol_x, n2h)

    # vertical field profile (for the 2D picture), same pol_y
    y = np.linspace(-(H / 2 + 4.0), H / 2 + 4.0, int(round((H + 8.0) / 0.01)) + 1)
    ym = solve_modes(step_profile(y, H, n_core, n_clad), y, lam, n_clad, n_core, y_mode + 1, pol_y,
                     step_profile(midpoints(y), H, n_core, n_clad))
    Y = ym[y_mode][1] if len(ym) > y_mode else None
    return dict(n_ridge=n_ridge, n_outer=n_outer, modes=modes, x=x[1:-1], Y=Y, y=y[1:-1])


def field_2d(res, m=0):
    """Approximate 2D field |F(x,y)| = X_m(x) * Y(y) of lateral mode m. Returns X, Y grids and F."""
    X = res["modes"][m][1]
    F = np.outer(res["Y"], X)
    return res["x"], res["y"], F


def scalar_2d_neff(W, H, lam, n_core, n_clad, h_outer=0.0, dx=0.05, box=(3.0, 3.0)):
    """Reference: scalar 2D finite-difference solution of  (d2/dx2 + d2/dy2 + k0^2 n^2) psi = beta^2 psi.
    Returns the fundamental n_eff. W, H, h_outer should be multiples of 2*dx so the edges sit on nodes.
    box = extra cladding (um) kept beyond the core on each side.
    Scalar means no polarisation: its answer normally lies between EIM-TE and EIM-TM."""
    k0 = 2 * np.pi / lam
    Lx = W / 2 + box[0]
    Ly = H / 2 + box[1]
    nx = int(round(2 * Lx / dx)) + 1
    ny = int(round(2 * Ly / dx)) + 1
    x = np.linspace(-Lx, Lx, nx)[1:-1]
    y = np.linspace(-Ly, Ly, ny)[1:-1]
    X, Y = np.meshgrid(x, y, indexing="ij")
    core = ((np.abs(X) < W / 2 - 1e-9) & (np.abs(Y) < H / 2 - 1e-9)) | (np.abs(Y) < h_outer / 2 - 1e-9)
    edge = (np.isclose(np.abs(X), W / 2) & (np.abs(Y) <= H / 2 + 1e-9)) | \
           (np.isclose(np.abs(Y), H / 2) & (np.abs(X) <= W / 2 + 1e-9))
    n2 = np.where(core, n_core**2, n_clad**2).astype(float)
    n2[edge & ~core] = 0.5 * (n_core**2 + n_clad**2)      # averaged interface nodes (as in 1D)
    mx, my = len(x), len(y)
    d2x = sp.diags([np.ones(mx - 1), -2 * np.ones(mx), np.ones(mx - 1)], [-1, 0, 1]) / dx**2
    d2y = sp.diags([np.ones(my - 1), -2 * np.ones(my), np.ones(my - 1)], [-1, 0, 1]) / dx**2
    A = (sp.kron(d2x, sp.identity(my)) + sp.kron(sp.identity(mx), d2y) + sp.diags(k0**2 * n2.ravel())).tocsc()
    # shift-invert around the top of the spectrum: fast convergence to the fundamental mode
    val = spla.eigsh(A, k=1, sigma=k0**2 * n_core**2, which="LM", return_eigenvectors=False)
    return np.sqrt(val[0]) / k0
