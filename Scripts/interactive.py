"""
interactive.py -- explanatory slab-waveguide explorer (TE modes).

Four sliders and a TE/TM switch change the physics; the right-hand panel explains, in words and numbers,
what each parameter means for the light RIGHT NOW. Plots are annotated.

  Left top   : refractive-index profile (the 'road' the light travels along)
  Left bottom: each guided mode, drawn around its own effective index n_eff
  Right      : live explanation of lambda, w, n_core, n_clad, V and every mode

Run:  python3 interactive.py   (needs a GUI window; on WSL use WSLg)
"""
import textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
from solver import step_profile, midpoints, solve_modes, group_index_energy

# ---- starting values (um) ---------------------------------------------
N_CORE0, N_CLAD0, W0, LAM0 = 1.50, 1.45, 2.0, 1.55
L, DX = 15.0, 0.01              # box half-width and grid spacing; keep DX >= 0.005 for speed
x = np.linspace(-L, L, int(round(2 * L / DX)) + 1)

# ---- figure layout ------------------------------------------------------
fig = plt.figure(figsize=(15, 8.5))
ax_n = fig.add_axes([0.06, 0.70, 0.54, 0.24])
ax_m = fig.add_axes([0.06, 0.30, 0.54, 0.34], sharex=ax_n)
ax_t = fig.add_axes([0.63, 0.06, 0.36, 0.89]); ax_t.axis("off")     # explanation panel

ax_r = fig.add_axes([0.015, 0.06, 0.08, 0.13])
radio = RadioButtons(ax_r, ("TE", "TM"), active=0)
ax_r.set_title("polarisation", fontsize=8)


def mk_slider(y, label, lo, hi, v0, step=None):
    return Slider(fig.add_axes([0.24, y, 0.32, 0.025]), label, lo, hi, valinit=v0, valstep=step)

s_w = mk_slider(0.20, "core width w (um)", 0.5, 10.0, W0)
s_l = mk_slider(0.15, "wavelength lambda (um)", 0.8, 2.0, LAM0)
s_nc = mk_slider(0.10, "core index n_core", 1.46, 2.00, N_CORE0)
s_ncl = mk_slider(0.05, "cladding index n_clad", 1.40, 1.60, N_CLAD0)


def wrap(s, width=68, indent="    "):
    return "\n".join(textwrap.wrap(s, width, initial_indent=indent, subsequent_indent=indent))


def update(_=None):
    w, lam = s_w.val, s_l.val
    n_clad = s_ncl.val
    n_core = max(s_nc.val, n_clad + 0.005)          # core must be denser than the cladding
    a, k0 = w / 2, 2 * np.pi / lam
    NA = np.sqrt(n_core**2 - n_clad**2)
    V = k0 * a * NA
    n_expected = int(np.ceil(2 * V / np.pi))        # mode m exists when V > m*pi/2
    n2 = step_profile(x, w, n_core, n_clad)
    pol = radio.value_selected
    n2h = step_profile(midpoints(x), w, n_core, n_clad)      # n^2 halfway between nodes (needed for TM)
    modes = solve_modes(n2, x, lam, n_clad, n_core, pol=pol, n2_half=n2h)
    modes_te = solve_modes(n2, x, lam, n_clad, n_core) if pol == "TM" else modes
    modes_tm = modes if pol == "TM" else solve_modes(n2, x, lam, n_clad, n_core, pol="TM", n2_half=n2h)
    xi = x[1:-1]
    d = n_core - n_clad
    xlim = max(6.0, a + 4.0)

    # ------------------------------ top: index profile ------------------
    ax_n.clear()
    ax_n.plot(x, np.sqrt(n2), color="C0", lw=2)
    ax_n.axvspan(-a, a, color="C0", alpha=0.10)
    ax_n.set_ylim(n_clad - 1.5 * d, n_core + 2.2 * d)
    ax_n.text(0, n_core + 0.55 * d, f"CORE  n = {n_core:.3f}\n(light is slower here)", ha="center", fontsize=8)
    ax_n.text(-a - 0.45 * (xlim - a), n_clad + 0.3 * d, f"CLADDING  n = {n_clad:.3f}", ha="center", fontsize=8)
    ax_n.text(a + 0.45 * (xlim - a), n_clad + 0.3 * d, f"CLADDING  n = {n_clad:.3f}", ha="center", fontsize=8)
    ax_n.annotate("", xy=(-a, n_clad - 0.6 * d), xytext=(a, n_clad - 0.6 * d),
                  arrowprops=dict(arrowstyle="<->", color="k"))
    ax_n.text(0, n_clad - 1.2 * d, f"w = {w:.2f} um  ({w / lam:.2f} wavelengths wide)", ha="center", fontsize=8)
    ax_n.set_ylabel("refractive index n(x)")
    ax_n.set_title("The structure: a high-index core strip inside a lower-index cladding", fontsize=10)
    ax_n.grid(True, alpha=0.3)
    plt.setp(ax_n.get_xticklabels(), visible=False)

    # ------------------------------ bottom: modes -----------------------
    ax_m.clear()
    ax_m.axvspan(-a, a, color="C0", alpha=0.10)
    scale = 0.35 * d
    info = []
    for m, (ne, E) in enumerate(modes):
        gamma = np.sum(E[np.abs(xi) <= a]**2) / np.sum(E**2)       # fraction of power inside the core
        ng = group_index_energy(n2, x, ne, E, pol, n2h)            # group index from the field (no sweep needed)
        ax_m.axhline(ne, color="gray", lw=0.4)
        ax_m.plot(xi, ne + scale * E, label=f"{pol}{m}  n_eff = {ne:.5f}  n_g = {ng:.4f}  {100 * gamma:.0f}% in core")
        info.append((m, ne, gamma, ng))
    ax_m.axhline(n_clad, color="k", ls="--", lw=1)
    ax_m.axhline(n_core, color="k", ls="--", lw=1)
    ax_m.text(xlim * 0.98, n_core + 0.04 * d, "n_core: n_eff can never exceed this", ha="right", va="bottom", fontsize=7)
    ax_m.text(xlim * 0.98, n_clad - 0.04 * d, "n_clad: cutoff - below this the light leaks away", ha="right", va="top", fontsize=7)
    ax_m.text(0, n_clad - 0.28 * d, "core region", ha="center", fontsize=7, color="C0")
    ax_m.set_ylim(n_clad - 0.4 * d, n_core + 0.45 * d)
    ax_m.set_xlim(-xlim, xlim)
    ax_m.set_xlabel("position x across the slab (um)")
    ax_m.set_ylabel("effective index n_eff\n(each field drawn at its own level)")
    ax_m.set_title(f"Guided {pol} modes found: {len(modes)}  (formula predicts {n_expected})", fontsize=10)
    ax_m.grid(True, alpha=0.3)
    if modes:
        ax_m.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.93))
        # the evanescent tail of TE0, pointed out on the plot
        ne0, E0 = modes[0]
        j = np.argmin(np.abs(xi - (a + 0.8)))
        ax_m.annotate("tail leaking into cladding\n(decays, carries no power away)",
                      xy=(xi[j], ne0 + scale * E0[j]), xytext=(a + 1.2, n_core + 0.17 * d),
                      fontsize=7, arrowprops=dict(arrowstyle="->", color="gray"))

    # ------------------------------ right: explanation ------------------
    ax_t.clear(); ax_t.axis("off")
    theta_c = np.degrees(np.arcsin(n_clad / n_core))
    if V < np.pi / 2:
        regime = "SINGLE-MODE: only TE0 fits."
    else:
        regime = f"MULTIMODE: {n_expected} modes fit (TE0 to TE{n_expected - 1})."
    next_w = n_expected * np.pi / (k0 * NA)          # width at which mode number n_expected appears
    next_l = 2 * np.pi * a * NA / (n_expected * np.pi / 2)  # wavelength below which it appears

    split = (modes_te[0][0] - modes_tm[0][0]) if (modes_te and modes_tm) else float('nan')
    ng0 = info[0][3] if info else float('nan')
    ne0v = info[0][1] if info else float('nan')
    blocks = [
        ("WAVELENGTH  lambda = %.2f um" % lam,
         f"Distance after which the wave repeats in empty space. Inside the core it is shorter: {lam / n_core:.2f} um, "
         "because light travels slower in glass. Short lambda lets more wave patterns fit across the core."),
        ("CORE WIDTH  w = %.2f um" % w,
         f"Size of the strip that carries the light: {w / lam:.2f} wavelengths. A wide core has room for fields "
         "with several bumps (higher modes). A core much narrower than lambda barely holds the light."),
        ("CORE INDEX  n_core = %.3f" % n_core,
         "How strongly the core slows light (speed = c / n). The mode can never have n_eff above this value."),
        ("CLADDING INDEX  n_clad = %.3f" % n_clad,
         f"Index of the surroundings. Light is trapped by total internal reflection when it hits the boundary beyond "
         f"the critical angle ({theta_c:.1f} deg from the normal here). Modes with n_eff below n_clad escape."),
        ("INDEX CONTRAST  NA = %.3f   (delta n = %.3f)" % (NA, d),
         "Numerical aperture: how strongly the structure confines light. Bigger contrast = tighter confinement, "
         "more modes, but also more sensitivity to roughness."),
        ("V NUMBER  V = %.3f" % V,
         "V = (2 pi / lambda) * (w/2) * NA combines all four sliders into one 'optical size'. Mode TEm exists "
         f"only if V > m*pi/2. {regime}"),
        ("POLARISATION  (now: %s)" % pol,
         "TE: the electric field lies along the layers (y). TM: the magnetic field does; the electric field then "
         "points ACROSS the interfaces and feels the index step differently. TM0 is slightly slower than TE0: "
         f"n_eff(TE0) - n_eff(TM0) = {split:.1e}."),
        ("GROUP INDEX  n_g = n_eff - lambda dn_eff/dlambda",
         f"n_eff gives the speed of the wave crests (c/n_eff); n_g gives the speed of a light PULSE (c/n_g). "
         f"Now {pol}0: n_g = {ng0:.4f} vs n_eff = {ne0v:.4f}. The light zig-zags between the walls, so the "
         "pulse is slower than the crests; ray picture: n_g ~ n_core^2 / n_eff."),
        ("NEXT CHANGE",
         f"Another mode appears if w grows past {next_w:.2f} um, or lambda drops below {next_l:.2f} um."),
    ]
    y = 0.995
    for title, body in blocks:
        ax_t.text(0, y, title, fontsize=9, fontweight="bold", va="top", transform=ax_t.transAxes)
        txt = wrap(body)
        ax_t.text(0, y - 0.025, txt, fontsize=7.5, va="top", family="sans-serif", transform=ax_t.transAxes)
        y -= 0.025 + 0.0192 * (txt.count("\n") + 1) + 0.010

    ax_t.text(0, y, "MODES RIGHT NOW", fontsize=9, fontweight="bold", va="top", transform=ax_t.transAxes)
    y -= 0.03
    for m, ne, g, ng in info[:6]:
        remark = "fundamental" if m == 0 else f"{m} zero crossing(s)"
        ax_t.text(0, y, f"{pol}{m}: n_eff {ne:.4f}, n_g {ng:.4f}, {100 * g:.0f}% in core - {remark}",
                  fontsize=7.5, va="top", transform=ax_t.transAxes)
        y -= 0.027
    if info and info[-1][2] < 0.5:
        ax_t.text(0, y - 0.01, wrap("Weakly guided: mode %d keeps most power in the cladding (near cutoff)." % info[-1][0]),
                  fontsize=7.5, va="top", color="firebrick", transform=ax_t.transAxes)
        y -= 0.05
    # warn when the simulation box is too small for a slowly decaying mode
    if modes and np.max(np.abs(modes[-1][1][np.abs(xi) > L - 1.0])) > 0.02:
        ax_t.text(0, y - 0.01, wrap("Warning: a near-cutoff mode reaches the box edge (+-%.0f um); its n_eff is slightly off." % L),
                  fontsize=7.5, va="top", color="firebrick", transform=ax_t.transAxes)
    fig.canvas.draw_idle()


for s in (s_w, s_l, s_nc, s_ncl):
    s.on_changed(update)
radio.on_clicked(update)
update()
if __name__ == "__main__":
    plt.show()
