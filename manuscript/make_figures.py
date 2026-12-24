"""Generate two publication-grade pure-grayscale vector PDF figures for Landmark #1
(random_lifts_que/manuscript/main.tex) on the non-regular base graph K5 - e.
Pure black text (#000000), pure grayscale strokes/fills (zero chroma for PS02/PS03),
Computer Modern / Serif typography. Runs in ~2 seconds.
"""
import pathlib
import re
import time
import fitz
import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

OUT = pathlib.Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})


def solve_dyson(adj, z, damp=0.5, iters=4000):
    n = len(adj)
    edges = [(x, y) for x in range(n) for y in adj[x]]
    m = {e: 0.5j for e in edges}
    for _ in range(iters):
        m_new = {}
        err = 0.0
        for x, y in edges:
            val = -1.0 / (z + sum(m[(y, w)] for w in adj[y] if w != x))
            nv = (1.0 - damp) * m[(x, y)] + damp * val
            err = max(err, abs(nv - m[(x, y)]))
            m_new[(x, y)] = nv
        m = m_new
        if err < 1e-13:
            break
    Gxx = {x: -1.0 / (z + sum(m[(x, y)] for y in adj[x])) for x in range(n)}
    return Gxx


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261223)
    # Non-regular base graph H = K5 - e: vertices 0,1,3 have degree 4; vertices 2,4 have degree 3
    adj = [[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3], [0, 1, 2, 4], [0, 1, 3]]
    V = len(adj)

    # 1. Exact universal-cover fiber mass ratios rho_x(lambda)/(|V| rho_Htilde(lambda)) across bulk [-2.2, 2.2]
    lam_curve = np.linspace(-2.2, 2.2, 110)
    rho_deg4 = np.zeros_like(lam_curve)
    rho_deg3 = np.zeros_like(lam_curve)
    for idx, lam in enumerate(lam_curve):
        Gxx = solve_dyson(adj, lam + 1e-6j)
        tot = sum(Gxx[x].imag for x in range(V))
        rho_deg4[idx] = Gxx[0].imag / tot
        rho_deg3[idx] = Gxx[2].imag / tot

    # 2. Sample 8 real random N-lifts of K5 - e (N=70, M=350 -> ~1.5s total)
    N = 70
    M = V * N
    trials = 8
    emp_lams = []
    emp_m4 = []
    emp_m3 = []
    norm_coords = []
    r_ratios = []

    for tr in range(trials):
        A = np.zeros((M, M), dtype=np.float64)
        for x in range(V):
            for y in adj[x]:
                if x >= y:
                    continue
                perm = rng.permutation(N)
                idx_x = x * N + np.arange(N)
                idx_y = y * N + perm
                A[idx_x, idx_y] = 1.0
                A[idx_y, idx_x] = 1.0
        evals, evecs = la.eigh(A)
        # Filter new eigenvectors (zero fiber sums)
        is_new = np.array([
            max(abs(np.sum(evecs[x * N : (x + 1) * N, k])) for x in range(V)) < 1e-8
            for k in range(M)
        ])
        new_idx = np.where(is_new)[0]
        new_ev = evals[new_idx]

        # Record Fiber-QUE masses for trial 0 across [-2.2, 2.2]
        if tr == 0:
            for k_pos, lam in zip(new_idx, new_ev):
                if -2.2 <= lam <= 2.2:
                    u = evecs[:, k_pos]
                    emp_lams.append(lam)
                    emp_m4.append(float(np.sum(u[0 * N : 1 * N] ** 2)))
                    emp_m3.append(float(np.sum(u[2 * N : 3 * N] ** 2)))

        # Record normalized bulk eigenvector entries & spacing ratios in [0.2, 1.5]
        bulk_mask = (new_ev >= 0.2) & (new_ev <= 1.5)
        bulk_pos = new_idx[bulk_mask]
        bulk_ev = new_ev[bulk_mask]
        if len(bulk_ev) >= 4:
            sp = np.diff(bulk_ev)
            rs = np.minimum(sp[:-1], sp[1:]) / np.maximum(sp[:-1], sp[1:])
            r_ratios.extend(rs.tolist())
        for k_pos in bulk_pos[::2]:
            u = evecs[:, k_pos]
            # Standardize degree-3 fiber coordinates by their empirical std
            f2 = u[2 * N : 3 * N]
            norm_coords.extend((f2 / np.std(f2)).tolist())

    # === FIGURE 1: Non-uniform Fiber-QUE + Standardized Gaussian Wave Marginal ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.9), dpi=300)
    fig.patch.set_facecolor("white")

    ax1.plot(lam_curve, rho_deg3, color="#000000", lw=1.4, ls="-", label=r"Theory: $\deg_H(x)=3$")
    ax1.plot(lam_curve, rho_deg4, color="#555555", lw=1.4, ls="--", label=r"Theory: $\deg_H(x)=4$")
    ax1.axhline(1.0 / V, color="#999999", lw=0.9, ls=":", label=r"Uniform $1/|V_H|=0.20$")
    ax1.scatter(emp_lams, emp_m3, s=8, facecolors="#000000", edgecolors="none", alpha=0.72, zorder=3)
    ax1.scatter(emp_lams, emp_m4, s=9, facecolors="white", edgecolors="#444444", linewidths=0.6, zorder=3)
    ax1.set_xlim(-2.25, 2.25)
    ax1.set_ylim(0.11, 0.37)
    ax1.set_xlabel(r"Bulk eigenvalue $\lambda$")
    ax1.set_ylabel(r"Fiber mass $\alpha_x(u)$")
    ax1.set_title(r"(a) Non-uniform Fiber-QUE ($K_5-e$)", pad=7)
    ax1.legend(loc="upper center", ncol=1, fontsize=7.6, frameon=True,
               facecolor="white", edgecolor="#888888", framealpha=1.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    xg = np.linspace(-3.6, 3.6, 200)
    gauss = np.exp(-0.5 * xg ** 2) / np.sqrt(2.0 * np.pi)
    ax2.hist(norm_coords, bins=32, range=(-3.6, 3.6), density=True,
             facecolor="#CCCCCC", edgecolor="#333333", linewidth=0.55, label="Bulk eigenvectors")
    ax2.plot(xg, gauss, color="#000000", lw=1.5, ls="-", label=r"Gaussian wave $\mathcal{N}(0,1)$")
    ax2.set_xlim(-3.6, 3.6)
    ax2.set_ylim(0.0, 0.56)
    ax2.set_xlabel(r"Standardized coordinate $X_{(x,i)}/\sqrt{\Sigma_{xx}}$")
    ax2.set_ylabel("Density")
    ax2.set_title(r"(b) Gaussian wave marginal", pad=7)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True,
               facecolor="white", edgecolor="#888888", framealpha=1.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.9, w_pad=1.6)
    f1 = OUT / "fig1_fiber_que.pdf"
    fig.savefig(f1, format="pdf", facecolor="white")
    plt.close(fig)

    # === FIGURE 2: Single-Edge-Fiber Switch Diagram + Bulk Sine_1 Spacing Ratios ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.65), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): Clean grayscale diagram of single-edge-fiber switch preserving V_x, V_y
    ax1.set_xlim(0.0, 10.0)
    ax1.set_ylim(0.0, 5.2)
    ax1.axis("off")
    ax1.set_title(r"(a) Single-edge-fiber switch on $e=\{x,y\}$")

    def draw_side(x0, title, crossed):
        # Fiber boxes V_x (left) and V_y (right)
        ax1.add_patch(FancyBboxPatch((x0, 0.7), 1.45, 3.3, boxstyle="round,pad=0.12",
                                     facecolor="#F2F2F2", edgecolor="#444444", lw=0.8))
        ax1.add_patch(FancyBboxPatch((x0 + 2.55, 0.7), 1.45, 3.3, boxstyle="round,pad=0.12",
                                     facecolor="#F2F2F2", edgecolor="#444444", lw=0.8))
        ax1.text(x0 + 0.72, 4.35, r"$V_x$", ha="center", va="bottom", fontsize=9.0, color="black")
        ax1.text(x0 + 3.27, 4.35, r"$V_y$", ha="center", va="bottom", fontsize=9.0, color="black")
        ax1.text(x0 + 2.0, 0.12, title, ha="center", va="bottom", fontsize=8.8, color="black")
        pts = {
            "v1": (x0 + 0.72, 3.2),
            "v3": (x0 + 0.72, 1.5),
            "v2": (x0 + 3.27, 3.2),
            "v4": (x0 + 3.27, 1.5),
        }
        if not crossed:
            ax1.plot([pts["v1"][0], pts["v2"][0]], [pts["v1"][1], pts["v2"][1]], color="black", lw=1.6)
            ax1.plot([pts["v3"][0], pts["v4"][0]], [pts["v3"][1], pts["v4"][1]], color="black", lw=1.6)
        else:
            ax1.plot([pts["v1"][0], pts["v4"][0]], [pts["v1"][1], pts["v4"][1]], color="black", lw=1.6)
            ax1.plot([pts["v3"][0], pts["v2"][0]], [pts["v3"][1], pts["v2"][1]], color="black", lw=1.6)
        for lbl, (px, py) in pts.items():
            ax1.add_patch(Circle((px, py), 0.24, facecolor="white", edgecolor="black", lw=1.0, zorder=4))
            ax1.text(px, py, rf"${lbl[0]}_{lbl[1]}$", ha="center", va="center", fontsize=8.0, color="black", zorder=5)

    draw_side(0.25, r"Original $G$", False)
    draw_side(5.75, r"Switched $\tilde{G}$", True)
    ax1.annotate("", xy=(5.55, 2.35), xytext=(4.45, 2.35),
                 arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax1.text(5.0, 2.65, r"$\Pi$", ha="center", va="bottom", fontsize=9.5, color="black")

    # Panel (b): Empirical level-spacing ratio distribution P(r) vs GOE Wigner surmise & Poisson
    rr = np.linspace(0.0, 1.0, 200)
    p_goe = (27.0 / 4.0) * (rr + rr ** 2) / ((1.0 + rr + rr ** 2) ** 2.5)
    p_poi = 2.0 / ((1.0 + rr) ** 2)
    r_arr = np.array(r_ratios)
    r_mean = float(np.mean(r_arr))

    ax2.hist(r_arr, bins=16, range=(0.0, 1.0), density=True,
             facecolor="#CCCCCC", edgecolor="#333333", linewidth=0.55,
             label=rf"$K_5-e$ lifts ($\langle r\rangle={r_mean:.3f}$)")
    ax2.plot(rr, p_goe, color="#000000", lw=1.5, ls="-", label=r"GOE $\mathrm{Sine}_1$ ($0.531$)")
    ax2.plot(rr, p_poi, color="#666666", lw=1.2, ls="--", label=r"Poisson ($0.386$)")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 2.15)
    ax2.set_xlabel(r"Consecutive spacing ratio $r_j$")
    ax2.set_ylabel(r"Density $P(r)$")
    ax2.set_title(r"(b) Bulk $\mathrm{Sine}_1$ spacing ratios ($N=70$)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#888888", framealpha=1.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.8)
    f2 = OUT / "fig2_sine1_switching.pdf"
    fig.savefig(f2, format="pdf", facecolor="white")
    plt.close(fig)

    for fp in (f1, f2):
        doc = fitz.open(fp)
        for xref in doc[0].get_contents():
            s = doc.xref_stream(xref).decode("latin1")
            s = re.sub(r"(?<![0-9.])([0-9]*\.?[0-9]+)\s+g\b", r"\1 \1 \1 rg", s)
            s = re.sub(r"(?<![0-9.])([0-9]*\.?[0-9]+)\s+G\b", r"\1 \1 \1 RG", s)
            doc.update_stream(xref, s.encode("latin1"))
        tmp = str(fp) + ".tmp.pdf"
        doc.save(tmp, deflate=True)
        doc.close()
        pathlib.Path(tmp).replace(fp)

    print(f"Generated {f1.name} and {f2.name} in {time.time() - t0:.2f}s (n_r={len(r_arr)}, <r>={r_mean:.4f}).")


if __name__ == "__main__":
    main()
