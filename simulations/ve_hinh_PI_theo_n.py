# -*- coding: utf-8 -*-
"""Hình PI_j/V theo n so với giới hạn đã chứng minh, đọc từ ket_qua/k15, k18, k18b.
Không chạy mô phỏng mới. Một tiến trình."""
import os, re
os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.dirname(os.path.abspath(__file__))
KQ = os.path.join(R, "ket_qua")
OUT = os.path.join(R, "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

MAU = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
DAU = ["o", "s", "^", "D", "v"]
CHU, CHU2 = "#191919", "#666666"


def doc_k15():
    t = open(os.path.join(KQ, "k15_rung_la_toi_thieu.txt"), encoding="utf-8").read()
    gh = [float(v) for v in re.search(r"Gioi han P_j/V \(j=1,2,3\):\s*([\d. ]+)", t).group(1).split()]
    n, pi = [], []
    for m in re.finditer(r"n=\s*(\d+).*?\|\s*[\d.]+\s*\|\s*([\d. ]+?)\s*\|", t):
        n.append(int(m.group(1))); pi.append([float(v) for v in m.group(2).split()])
    return n, pi, gh


def doc_k18():
    t = open(os.path.join(KQ, "k18_extra_gioihan.txt"), encoding="utf-8").read()
    gh = [float(v) for v in re.search(r"M->inf \(200 cay\):\s*([\d. ]+)", t).group(1).split()]
    n, pi = [], []
    for m in re.finditer(r"^\s*(\d+) \| \d+ \| [\d.]+ \| ([\d. ]+?)\s*\(", t, re.M):
        n.append(int(m.group(1))); pi.append([float(v) for v in m.group(2).split()])
    tb = open(os.path.join(KQ, "k18b_saiso_gioihan.txt"), encoding="utf-8").read()
    se = [float(v) for v in re.findall(r"M->inf [\d.]+ \(SE ([\d.]+)\)", tb)]
    return n, pi, gh, se


def ve(ax, n, pi, gh, se=None, tieude=""):
    p = len(gh)
    for j in range(p):
        y = [r[j] for r in pi]
        if se is not None:
            ax.axhspan(gh[j] - se[j], gh[j] + se[j], color=MAU[j], alpha=0.12, lw=0)
        ax.axhline(gh[j], color=MAU[j], lw=1.2, ls="--")
        ax.plot(n, y, color=MAU[j], lw=2, marker=DAU[j], ms=6,
                mec="white", mew=1, label=f"$j={j+1}$")
    ax.set_xscale("log")
    ax.set_xlabel("$n$", color=CHU)
    ax.set_title(tieude, color=CHU, fontsize=10, loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(CHU2)
    ax.tick_params(colors=CHU2, labelsize=8)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
n15, pi15, gh15 = doc_k15()
ve(a1, n15, pi15, gh15, tieude="(a) Minimum-leaf forest (L4), $p=3$")
n18, pi18, gh18, se18 = doc_k18()
ve(a2, n18, pi18, gh18, se18, tieude="(b) ExtraTrees, $p=5$")
a1.set_ylabel(r"$\mathrm{PI}_j/V_\omega$", color=CHU)
a1.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.62), ncol=3)
a2.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.45), ncol=3)
a2.set_ylim(0, 0.7)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"hinh_PI_theo_n.{ext}"), dpi=200)
print("k15:", n15, gh15)
print("k18:", n18, gh18, se18)
