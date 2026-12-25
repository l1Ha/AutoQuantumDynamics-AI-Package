#!/usr/bin/env python
"""Build Figure 4 of the manuscript: ab initio four-channel potentials and widths for
He*(2^3S, 2^3P, 2^1S) + Li(2s).

Reads results/feshbach_4channels.npz (keys: r_grid, v_*_mev, gamma_*_mev, basis)
and writes the PNG. Run on the server (pyenv, matplotlib Agg).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="AutoQuantumDynamics/results directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = np.load(os.path.join(args.results, "feshbach_4channels.npz"), allow_pickle=True)
    R = d["r_grid"]
    print("basis:", str(d["basis"]))
    chans = [
        ("v_2sigma_3s_mev", r"$^2\Sigma^+$ [He$^*(2\,^3S_1)$ + Li(2s)]", "tab:green", "s"),
        ("v_2pi_mev", r"$^2\Pi$ [He$^*(2\,^3P)$ + Li(2s)]", "tab:blue", "^"),
        ("v_2sigma_3p_mev", r"$^2\Sigma^+$ [He$^*(2\,^3P)$ + Li(2s)]", "tab:red", "o"),
        ("v_2sigma_1s_mev", r"$^2\Sigma^+$ [He$^*(2\,^1S_0)$ + Li(2s)]", "tab:purple", "d"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), constrained_layout=True)
    ax = axes[0]
    for key, lab, col, mk in chans:
        v = d[key]
        i = int(np.argmin(v))
        print(f"{key}: R[0]={R[0]:.2f}, V(R[0])={v[0]:.1f}, min {v.min():.1f} meV at "
              f"R={R[i]:.3f} a0, V(R[-1])={v[-1]:.4f}")
        ax.plot(R, v, marker=mk, ms=4, lw=1.6, color=col, label=lab)
    ax.axhline(0.0, color="0.4", ls=":", lw=0.9)
    ax.set_xlabel(r"$R$ ($a_0$)")
    ax.set_ylabel(r"$V^*(R)$ (meV)")
    ax.set_title("(a) Neutral-channel potentials")
    ax.set_xlim(3.2, 30.0)
    ax.grid(alpha=0.3, ls=":")
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    for key, lab, col, mk in [
        ("gamma_2sigma_mev", r"$^2\Sigma^+$ channels (He$^*(2\,^3S_1)$, He$^*(2\,^1S_0)$)", "tab:red", "^"),
        ("gamma_2pi_mev", r"$^2\Pi$ channel (He$^*(2\,^3P)$)", "tab:cyan", "."),
    ]:
        g = d[key]
        m = g > 1e-8
        print(f"{key}: R[0]={g[0]:.4f}, max {g.max():.3f} meV at R={R[int(np.argmax(g))]:.3f} a0, "
              f"n(>1e-8)={int(m.sum())}, V(R[-1])={g[-1]:.3e}")
        ax.semilogy(R[m], g[m], marker=mk, ms=5, lw=1.6, color=col, label=lab)
    ax.set_xlabel(r"$R$ ($a_0$)")
    ax.set_ylabel(r"$\Gamma(R)$ (meV)")
    ax.set_title(r"(b) Autoionization widths (Feshbach $L^2$ pseudostates)")
    ax.set_xlim(3.2, 30.0)
    ax.grid(alpha=0.3, ls=":")
    ax.legend(fontsize=7.5, loc="lower left")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)


if __name__ == "__main__":
    main()
