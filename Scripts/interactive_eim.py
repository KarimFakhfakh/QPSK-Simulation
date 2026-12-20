"""
interactive_eim.py -- explore a 2D waveguide with the Effective Index Method (EIM).

A 2D channel (or rib) waveguide is split into two 1D problems you already solved:
  step 1  vertical slab  -> effective index of the core column (n_ridge) and of the outside (n_outer)
  step 2  lateral slab   -> modes of a slab of width W whose 'core' index is n_ridge
The product X(x) * Y(y) is the approximate 2D mode.

Sliders: ridge width W, ridge height H, wavelength, n_core, n_clad, and h_outer
(thickness of the core layer outside the ridge: 0 = buried channel, > 0 = rib waveguide).
Radio: quasi-TE (E mostly along x) or quasi-TM. Checkbox: compare with a 2D scalar solver.

Run:  python3 interactive_eim.py
"""
import textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Slider, RadioButtons, CheckButtons
import eim as E

fig = plt.figure(figsize=(15.5, 8.8))
ax_2d = fig.add_axes([0.04, 0.40, 0.27, 0.52])
ax_y = fig.add_axes([0.38, 0.68, 0.22, 0.25])
ax_x = fig.add_axes([0.38, 0.40, 0.22, 0.17])
ax_t = fig.add_axes([0.65, 0.04, 0.34, 0.92]); ax_t.axis("off")


def mk(y, label, lo, hi, v0):
    return Slider(fig.add_axes([0.14, y, 0.28, 0.022]), label, lo, hi, valinit=v0)

s_W = mk(0.30, "ridge width W (um)", 1.0, 8.0, 3.0)
s_H = mk(0.25, "ridge height H (um)", 1.0, 8.0, 3.0)
s_h = mk(0.20, "outer layer h_outer (um)", 0.0, 2.0, 0.0)
s_l = mk(0.15, "wavelength (um)", 0.8, 2.0, 1.55)
s_nc = mk(0.10, "core index n_core", 1.46, 2.00, 1.50)
s_ncl = mk(0.05, "cladding index n_clad", 1.40, 1.60, 1.45)
ax_r = fig.add_axes([0.46, 0.15, 0.10, 0.13]); radio = RadioButtons(ax_r, ("quasi-TE", "quasi-TM"))
ax_c = fig.add_axes([0.46, 0.05, 0.15, 0.08]); chk = CheckButtons(ax_c, ["scalar 2D check"], [False])


def wrap(s, width=70):
    return "\n".join(textwrap.wrap(s, width, initial_indent="    ", subsequent_indent="    "))


def eim_at(lam, W, H, n_core, n_clad, pol, h):
    return E.eim(W, H, lam, n_core, n_clad, pol, h_outer=h, dx=0.02)


def update(_=None):
    W, H, h, lam = s_W.val, s_H.val, s_h.val, s_l.val
    n_clad = s_ncl.val
    n_core = max(s_nc.val, n_clad + 0.005)
    pol = "TE" if radio.value_selected == "quasi-TE" else "TM"
    res = eim_at(lam, W, H, n_core, n_clad, pol, h)
    for ax in (ax_2d, ax_y, ax_x):
        ax.clear()
    ax_t.clear(); ax_t.axis("off")

    if res is None or not res["modes"]:
        why = ("the vertical slab (thickness H) guides no mode: it is too thin or the contrast too low." if res is None
               else "the lateral slab guides no mode: the ridge is too narrow for the index step n_ridge vs n_outer.")
        ax_t.text(0, 0.95, "\n".join(textwrap.wrap("No guided mode: " + why, 60)), fontsize=10, color="firebrick", va="top")
        ax_2d.set_title("no guided mode"); fig.canvas.draw_idle(); return

    n_ridge, n_outer = res["n_ridge"], res["n_outer"]
    ne = res["modes"][0][0]
    xs, ys, F = E.field_2d(res, 0)
    # ---- 2D intensity map ------------------------------------------------
    ax_2d.pcolormesh(xs, ys, F**2, shading="auto", cmap="inferno")
    ax_2d.add_patch(Rectangle((-W / 2, -H / 2), W, H, fill=False, ec="w", ls="--", lw=1.2))
    if h > 0:
        ax_2d.add_patch(Rectangle((-1e3, -h / 2), 2e3, h, fill=False, ec="c", ls=":", lw=1.0))
    ax_2d.set_xlim(-(W / 2 + 3), W / 2 + 3); ax_2d.set_ylim(-(H / 2 + 3), H / 2 + 3); ax_2d.set_aspect("equal")
    ax_2d.set_xlabel("x (um)"); ax_2d.set_ylabel("y (um)")
    ax_2d.set_title(f"Mode intensity |X(x) Y(y)|^2   n_eff = {ne:.5f}\n(white dashes: ridge, cyan dots: outer layer)", fontsize=9)

    # ---- step 1: vertical slab ---------------------------------------------
    y = res["y"]
    ax_y.axvspan(-H / 2, H / 2, color="C0", alpha=0.10)
    ax_y.plot(y, res["Y"], color="C3", label="vertical field Y(y)")
    ax_y.axhline(0, color="gray", lw=0.5)
    ax_y.set_xlim(-(H / 2 + 3), H / 2 + 3)
    ax_y.set_title("Step 1: vertical slab (thickness H)\n"
                   f"-> n_ridge = {n_ridge:.5f}" + (f",  n_outer = {n_outer:.5f}" if h > 0 else ""), fontsize=9)
    ax_y.set_xlabel("y (um)"); ax_y.grid(True, alpha=0.3); ax_y.legend(fontsize=7, loc="upper right")

    # ---- step 2: lateral slab ------------------------------------------------
    x = res["x"]
    nx = np.where(np.abs(x) < W / 2, n_ridge, n_outer)
    ax_x.plot(x, nx, color="C0", lw=2, label="effective index n_eff(x)")
    d = max(n_ridge - n_outer, 1e-4)
    for m, (nm, X) in enumerate(res["modes"]):
        ax_x.plot(x, nm + 0.35 * d * X, lw=1, label=f"lateral mode {m}: n_eff = {nm:.5f}")
    ax_x.set_xlim(-(W / 2 + 3), W / 2 + 3)
    ax_x.set_ylim(n_outer - 0.35 * d, n_ridge + 0.55 * d)
    ax_x.set_title("Step 2: lateral slab of width W  (core index n_ridge)", fontsize=9)
    ax_x.set_xlabel("x (um)"); ax_x.grid(True, alpha=0.3); ax_x.legend(fontsize=6.5, loc="upper right")

    # ---- group index of the 2D mode (finite difference in wavelength on the EIM result) ---
    hh = 1e-3 * lam
    rp, rm = eim_at(lam + hh, W, H, n_core, n_clad, pol, h), eim_at(lam - hh, W, H, n_core, n_clad, pol, h)
    ng = (ne - lam * (rp["modes"][0][0] - rm["modes"][0][0]) / (2 * hh)) if (
        rp and rm and rp["modes"] and rm["modes"]) else float("nan")

    pol_y, pol_x = ("TE", "TM") if pol == "TE" else ("TM", "TE")
    blocks = [
        ("WHAT EIM DOES",
         "Replace the 2D problem by two 1D ones. First squeeze out y: each vertical slice is a slab with its own "
         "effective index. Then solve a slab in x using those indices. It is exact only if the field separates "
         "as X(x) Y(y), which is not quite true near the corners."),
        ("STEP 1  (%s slab in y)" % pol_y,
         f"Thickness H = {H:.2f} um gives n_ridge = {n_ridge:.5f}. This single number says how strongly the "
         f"vertical direction confines light. " + (f"Outside the ridge the layer is h_outer = {h:.2f} um, giving "
         f"n_outer = {n_outer:.5f} (rib waveguide)." if h > 0 and n_outer > n_clad else
         "Outside the ridge there is only cladding: n_outer = n_clad.")),
        ("STEP 2  (%s slab in x)" % pol_x,
         f"Core index n_ridge = {n_ridge:.5f}, cladding index n_outer = {n_outer:.5f}, width W = {W:.2f} um. "
         f"{len(res['modes'])} lateral mode(s) found. Note the index step is much smaller than n_core - n_clad, so the "
         "lateral confinement is weaker than the vertical one."),
        ("WHY quasi-%s HAS %s IN x" % (pol, pol_x),
         "Quasi-TE means E points mostly along x. In the vertical slab E is parallel to the layers (TE), but in the "
         "lateral slab E is perpendicular to the side walls (TM equation, with the 1/n^2 weighting). Quasi-TM is the reverse."),
        ("RESULT",
         f"n_eff = {ne:.5f}   group index n_g = {ng:.4f}  (n_g > n_eff: the pulse is slower than the wave crests)."),
    ]
    if chk.get_status()[0]:
        try:
            sc = E.scalar_2d_neff(W, H, lam, n_core, n_clad, h_outer=h, dx=0.1, box=(6.0 if h > 0 else 3.0, 3.0))
            blocks.append(("SCALAR 2D CHECK (coarse, dx = 0.1 um)",
                           f"Full 2D scalar solution: n_eff = {sc:.5f}.  EIM - scalar = {ne - sc:+.1e}. "
                           "EIM is typically good to 1e-4 - 1e-3, worst for small weakly guiding cores. "
                           "Scalar has no polarisation, so it should lie close to or between quasi-TE and quasi-TM."))
        except Exception as exc:                          # eigensolver can fail for extreme settings
            blocks.append(("SCALAR 2D CHECK", f"could not converge for these settings ({exc.__class__.__name__})."))
    yy = 0.995
    for title, body in blocks:
        ax_t.text(0, yy, title, fontsize=9, fontweight="bold", va="top", transform=ax_t.transAxes)
        txt = wrap(body)
        ax_t.text(0, yy - 0.026, txt, fontsize=8, va="top", transform=ax_t.transAxes)
        yy -= 0.026 + 0.0205 * (txt.count("\n") + 1) + 0.025
    fig.canvas.draw_idle()


for s in (s_W, s_H, s_h, s_l, s_nc, s_ncl):
    s.on_changed(update)
radio.on_clicked(update); chk.on_clicked(update)
update()
if __name__ == "__main__":
    plt.show()
