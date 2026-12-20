"""
validate.py -- checks every part of the simulator against exact or independent results.

    python3 validate.py          run everything
    python3 validate.py te0      TE0 field + grid convergence (Figures 1-2)
    python3 validate.py modes    all TE and TM modes vs the analytic equation
    python3 validate.py group    group index: finite difference vs energy formula vs analytic
    python3 validate.py eim      2D effective index method vs a 2D scalar solver
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from solver import (step_profile, midpoints, solve_modes, solve_step, analytic_modes, analytic_field,
                    te0_analytic, te0_field, group_indices, group_index_energy, analytic_group_index)
import eim as E

# ---- parameters ------------------------------------------------------
lam, n_core, n_clad, w = 1.55, 1.50, 1.45, 2.0
L = 12.0                     # half-size of the box (um); 12 keeps box-truncation error tiny
DX = 0.01                    # grid spacing (um); must divide a = w/2 so the interface sits on a node


def grid(L, dx):
    return np.linspace(-L, L, int(round(2 * L / dx)) + 1)


# ======================================================================
# A. TE0 against the exact solution, and grid convergence (your original checks)
# ======================================================================
def numerical_te0(dx, interface):
    x = grid(L, dx)
    ne, Ef = solve_modes(step_profile(x, w, n_core, n_clad, interface), x, lam, n_clad, n_core)[0]
    return x[1:-1], ne, Ef


def check_te0():
    V, u, wv, ne_an = te0_analytic(w, lam, n_core, n_clad)
    x_in, ne_num, E_num = numerical_te0(DX, "average")
    print("--- A. TE0 analytical validation ---")
    print(f"V = {V:.8f}   analytic n_eff = {ne_an:.8f}   numerical = {ne_num:.8f}   diff = {abs(ne_num - ne_an):.3e}")
    E_an = te0_field(x_in, w, u, wv)
    diff = E_num - E_an
    print(f"Field error: max|diff| = {np.max(np.abs(diff)):.2e}, rms = {np.sqrt(np.mean(diff**2)):.2e}")

    fig1, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    ax1.plot(x_in, np.sqrt(step_profile(x_in, w, n_core, n_clad)))
    ax1.set_ylabel("Refractive index"); ax1.set_title("Slab waveguide index profile")
    ax2.plot(x_in, E_num, label=f"numerical (n_eff = {ne_num:.6f})")
    ax2.plot(x_in, E_an, "--", label=f"analytic (n_eff = {ne_an:.6f})")
    ax2.set_ylabel("Normalised Ey"); ax2.set_title("TE0 mode: numerical vs analytic"); ax2.legend()
    ax3.plot(x_in, diff); ax3.set_ylabel("Numerical - analytic"); ax3.set_xlabel("x (um)")
    for ax in (ax1, ax2, ax3):
        ax.grid(True)

    dxs = np.array([0.04, 0.02, 0.01, 0.005, 0.0025])
    results = {}
    for rule in ("inclusive", "average"):
        errs = np.array([abs(numerical_te0(dx, rule)[1] - ne_an) for dx in dxs])
        results[rule] = errs
        print(f"Convergence '{rule}': errors {np.array2string(errs, precision=2)}  "
              f"orders {np.round(np.log2(errs[:-1] / errs[1:]), 2)}")
    fig2, ax = plt.subplots(figsize=(6, 5))
    for rule, errs in results.items():
        ax.loglog(dxs, errs, "o-", label=rule)
    ax.loglog(dxs, dxs * results["inclusive"][0] / dxs[0], ":", color="gray", label="slope 1")
    ax.loglog(dxs, dxs**2 * results["average"][0] / dxs[0]**2, "-.", color="gray", label="slope 2")
    ax.set_xlabel("dx (um)"); ax.set_ylabel("|n_eff numerical - analytic|")
    ax.set_title("Grid convergence"); ax.grid(True, which="both"); ax.legend()


# ======================================================================
# B. All TE and TM modes against the unified analytic equation
#    u tan(u - m pi/2) = p sqrt(V^2 - u^2),  p = 1 (TE),  p = (n_core/n_clad)^2 (TM)
# ======================================================================
def check_modes(w_big=8.0, L_big=14.0):
    print(f"\n--- B. TE and TM modes, w = {w_big} um (dx = {DX} um) ---")
    x = grid(L_big, DX)
    xi = x[1:-1]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, pol in zip(axs, ("TE", "TM")):
        V, am = analytic_modes(w_big, lam, n_core, n_clad, pol)
        nm = solve_step(x, w_big, lam, n_core, n_clad, pol)
        print(f"{pol}: V = {V:.4f}, analytic modes {len(am)}, numerical modes {len(nm)}")
        for (m, u, wv, ne_an), (ne, Ef) in zip(am, nm):
            Ea = analytic_field(m, xi, w_big, u, wv)
            Ef = Ef * np.sign(np.dot(Ef, Ea))              # eigenvector sign is arbitrary
            print(f"  {pol}{m}: n_eff analytic {ne_an:.8f}  numerical {ne:.8f}  diff {abs(ne - ne_an):.1e}  "
                  f"field max err {np.max(np.abs(Ef - Ea)):.1e}")
            ax.plot(xi, Ea, "-", lw=2, alpha=0.5, color=f"C{m}")
            ax.plot(xi[::40], Ef[::40], ".", color=f"C{m}", label=f"{pol}{m}  n_eff = {ne:.5f}")
        ax.set_title(f"{pol} modes: numerical (dots) vs analytic (lines)")
        ax.set_xlabel("x (um)"); ax.set_xlim(-9, 9); ax.grid(True); ax.legend(fontsize=8)
    axs[0].set_ylabel("normalised field")

    # TE/TM splitting and convergence of TM
    print("TM grid convergence (w = 2 um, TM0):")
    V, am = analytic_modes(w, lam, n_core, n_clad, "TM")
    dxs = np.array([0.04, 0.02, 0.01, 0.005])
    errs = np.array([abs(solve_step(grid(L, d), w, lam, n_core, n_clad, "TM")[0][0] - am[0][3]) for d in dxs])
    print("  errors", np.array2string(errs, precision=2), " orders", np.round(np.log2(errs[:-1] / errs[1:]), 2))
    ws = np.linspace(0.6, 6, 40)
    split = [analytic_modes(a_, lam, n_core, n_clad, "TE")[1][0][3] - analytic_modes(a_, lam, n_core, n_clad, "TM")[1][0][3]
             for a_ in ws]
    fig2, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(ws, np.array(split) * 1e3); ax.set_xlabel("core width w (um)")
    ax.set_ylabel("n_eff(TE0) - n_eff(TM0)  (x 1e-3)"); ax.grid(True)
    ax.set_title("Birefringence of the slab: TM is always slower than TE")


# ======================================================================
# C. Group index  n_g = n_eff - lambda dn_eff/dlambda
# ======================================================================
def check_group(w_g=4.0, L_g=15.0):
    print(f"\n--- C. Group index, w = {w_g} um ---")
    x = grid(L_g, DX)
    lams = np.linspace(1.0, 2.0, 11)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    worst, skipped = 0.0, 0
    for pol, ls in (("TE", "-"), ("TM", "--")):
        for m in range(4):
            la_an, ne_an, ng_an = [], [], []
            for l in np.linspace(1.0, 2.0, 100):
                _, am = analytic_modes(w_g, l, n_core, n_clad, pol)
                if len(am) > m:
                    la_an.append(l); ne_an.append(am[m][3]); ng_an.append(analytic_group_index(w_g, l, n_core, n_clad, pol, m))
            ax1.plot(la_an, ne_an, ls, color=f"C{m}", alpha=0.6)
            ax2.plot(la_an, ng_an, ls, color=f"C{m}", alpha=0.6, label=f"{pol}{m}")
        n2 = step_profile(x, w_g, n_core, n_clad); n2h = step_profile(midpoints(x), w_g, n_core, n_clad)
        for l in lams:
            modes = solve_modes(n2, x, l, n_clad, n_core, pol=pol, n2_half=n2h)
            fd = group_indices(n2, x, l, n_clad, n_core, pol, n2h)
            for m, (ne, Ef) in enumerate(modes):
                wv = analytic_modes(w_g, l, n_core, n_clad, pol)[1][m][2]
                if 6 * (w_g / 2) / wv > L_g:                 # decay length a/wv too long for the box: skip
                    skipped += 1                              # (near-cutoff mode; see the L discussion)
                    continue
                en = group_index_energy(n2, x, ne, Ef, pol, n2h)
                an = analytic_group_index(w_g, l, n_core, n_clad, pol, m)
                worst = max(worst, abs(en - an))
                ax1.plot(l, ne, "k.", ms=4)
                ax2.plot(l, en, "k.", ms=4)
                if not np.isnan(fd[m]):
                    worst = max(worst, abs(fd[m] - an))
        if pol == "TE":
            l0 = 1.55
            modes = solve_modes(n2, x, l0, n_clad, n_core)
            ne, Ef = modes[0]
            print(f"  lambda = {l0} um, TE0: n_eff = {ne:.6f}, n_g (finite diff) = {group_indices(n2, x, l0, n_clad, n_core)[0]:.6f}, "
                  f"n_g (energy) = {group_index_energy(n2, x, ne, Ef):.6f}, n_g (analytic) = {analytic_group_index(w_g, l0, n_core, n_clad):.6f}")
    print(f"  largest disagreement over all compared modes, wavelengths and both polarisations: {worst:.1e}")
    print(f"  ({skipped} near-cutoff points skipped: their decay length exceeds L/6, so the box is too small there)")
    ax1.set_xlabel("wavelength (um)"); ax1.set_ylabel("n_eff"); ax1.grid(True)
    ax1.set_title("n_eff: analytic lines, numerical dots (TE solid, TM dashed)")
    ax2.set_xlabel("wavelength (um)"); ax2.set_ylabel("n_g"); ax2.grid(True)
    ax2.axhline(n_core, color="gray", lw=0.8, ls=":")
    ax2.set_title("group index: n_g > n_eff, and higher modes are slower"); ax2.legend(fontsize=7, ncol=2)


# ======================================================================
# D. 2D effective index method
# ======================================================================
def check_eim():
    print("\n--- D. Effective index method ---")
    # D1. limit test: a very tall core must reproduce the 1D slab of width W
    W0 = 2.0
    print("D1. very tall core (H = 3000 um) -> 1D slab of width 2 um")
    for pol, slab_pol in (("TE", "TM"), ("TM", "TE")):    # quasi-TE sees a TM slab in x, and vice versa
        r = E.eim(W0, 3000.0, lam, n_core, n_clad, pol)
        ex = analytic_modes(W0, lam, n_core, n_clad, slab_pol)[1][0][3]
        print(f"  quasi-{pol}: EIM {r['modes'][0][0]:.7f}   analytic {slab_pol} slab {ex:.7f}   diff {abs(r['modes'][0][0] - ex):.1e}")

    # D2. against an independent 2D scalar finite-difference solver
    print("D2. buried channels vs 2D scalar solver (dx = 0.05 um)")
    print("      W x H     EIM TE     EIM TM     scalar     scalar - nearest EIM")
    sizes = [(2.0, 2.0), (3.0, 3.0), (4.0, 4.0), (4.0, 2.0), (6.0, 3.0)]
    rows = []
    for W, H in sizes:
        te = E.eim(W, H, lam, n_core, n_clad, "TE")["modes"][0][0]
        tm = E.eim(W, H, lam, n_core, n_clad, "TM")["modes"][0][0]
        sc = E.scalar_2d_neff(W, H, lam, n_core, n_clad, dx=0.05)
        near = min((te, tm), key=lambda v: abs(v - sc))
        rows.append((W, H, te, tm, sc))
        print(f"    {W:.0f} x {H:.0f}   {te:.6f}   {tm:.6f}   {sc:.6f}   {sc - near:+.1e}")

    # D2b. a rib waveguide (ridge on a thinner core layer); lateral box widened because the layer extends sideways
    for W, H, hh in [(3.0, 3.0, 1.0), (2.0, 2.0, 0.8)]:
        te = E.eim(W, H, lam, n_core, n_clad, "TE", h_outer=hh)["modes"][0][0]
        tm = E.eim(W, H, lam, n_core, n_clad, "TM", h_outer=hh)["modes"][0][0]
        sc = E.scalar_2d_neff(W, H, lam, n_core, n_clad, h_outer=hh, dx=0.05, box=(6.0, 3.0))
        near = min((te, tm), key=lambda v_: abs(v_ - sc))
        print(f"  rib {W:.0f} x {H:.0f}, h_outer {hh}: {te:.6f}   {tm:.6f}   {sc:.6f}   {sc - near:+.1e}")

    # D3. sweep of the width for the figure
    Ws = np.arange(2.0, 8.01, 1.0); H = 3.0
    te = [E.eim(W, H, lam, n_core, n_clad, "TE")["modes"][0][0] for W in Ws]
    tm = [E.eim(W, H, lam, n_core, n_clad, "TM")["modes"][0][0] for W in Ws]
    sc = [E.scalar_2d_neff(W, H, lam, n_core, n_clad, dx=0.05) for W in Ws]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(Ws, te, "o-", label="EIM quasi-TE"); ax1.plot(Ws, tm, "s-", label="EIM quasi-TM")
    ax1.plot(Ws, sc, "k^--", label="2D scalar reference")
    ax1.set_xlabel("core width W (um), H = 3 um"); ax1.set_ylabel("n_eff"); ax1.grid(True); ax1.legend()
    ax1.set_title("EIM vs full 2D solution")
    ax2.plot(Ws, (np.array(te) - sc) * 1e3, "o-", label="EIM TE - scalar")
    ax2.plot(Ws, (np.array(tm) - sc) * 1e3, "s-", label="EIM TM - scalar")
    ax2.axhline(0, color="k", lw=0.8); ax2.set_xlabel("core width W (um)")
    ax2.set_ylabel("n_eff error (x 1e-3)"); ax2.grid(True); ax2.legend()
    ax2.set_title("EIM error: largest for small, weakly guiding cores")

    # D4. 2D mode picture of a 3 x 3 channel
    r = E.eim(3.0, 3.0, lam, n_core, n_clad, "TE")
    xs, ys, F = E.field_2d(r)
    fig3, ax = plt.subplots(figsize=(5.5, 5))
    ax.pcolormesh(xs, ys, F**2, shading="auto", cmap="inferno")
    ax.add_patch(plt.Rectangle((-1.5, -1.5), 3, 3, fill=False, ec="w", ls="--"))
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_aspect("equal")
    ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)")
    ax.set_title(f"EIM fundamental mode intensity, 3 x 3 um\nn_eff = {r['modes'][0][0]:.5f}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"te0": check_te0, "modes": check_modes, "group": check_group, "eim": check_eim}
    for name, fn in steps.items():
        if which in ("all", name):
            fn()
    plt.show()
