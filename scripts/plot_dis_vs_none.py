import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

MODELS = {
    "Disinhibitory": {
        "acc":       {"full": 99.00, "vis_only": 84.00, "aud_only": 77.20},
        "visual_l2": {"full": 0.0246, "vis_only": 0.0121, "aud_only": 0.0248},
        "audio_l1":  {"full": 0.0085, "vis_only": 0.0000, "aud_only": 0.0085},
        "audio_l2":  {"full": 0.0154, "vis_only": 0.0078, "aud_only": 0.0154},
    },
    "None (baseline)": {
        "acc":       {"full": 99.40, "vis_only": 88.40, "aud_only": 61.20},
        "visual_l2": {"full": 0.0243, "vis_only": 0.0243, "aud_only": 0.0250},
        "audio_l1":  {"full": 0.0015, "vis_only": 0.0002, "aud_only": 0.0015},
        "audio_l2":  {"full": 0.0078, "vis_only": 0.0047, "aud_only": 0.0078},
    },
}

CONDS      = ["full", "vis_only", "aud_only"]
COND_LABEL = {"full": "Full (V+A)", "vis_only": "Vis only", "aud_only": "Aud only"}
COLOR      = {"Disinhibitory": "#9B59B6", "None (baseline)": "#AAAAAA"}
HATCH      = {"Disinhibitory": "",        "None (baseline)": "///"}
PANELS     = [
    ("acc",       "Accuracy (%)",           "Accuracy (%)",           True),
    ("visual_l2", "Visual L2 Firing Rate",  "spikes/neuron/timestep", False),
    ("audio_l1",  "Audio L1 Firing Rate",   "spikes/neuron/timestep", False),
    ("audio_l2",  "Audio L2 Firing Rate",   "spikes/neuron/timestep", False),
]
model_names = list(MODELS.keys())
width = 0.30

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for col, (key, title, ylabel, is_acc) in enumerate(PANELS):
    ax = axes[col]
    x  = np.arange(len(CONDS))

    # --- compute ylim first ---
    all_vals = [MODELS[m][key][c] for m in model_names for c in CONDS]
    if is_acc:
        ymin, ymax = 55, 115
    else:
        ymin, ymax = 0, max(all_vals) * 1.45
    ax.set_ylim(ymin, ymax)

    # --- draw bars ---
    for mi, mname in enumerate(model_names):
        vals   = [MODELS[mname][key][c] for c in CONDS]
        offset = (mi - 0.5) * width
        ax.bar(x + offset, vals, width, color=COLOR[mname], hatch=HATCH[mname],
               alpha=0.85, edgecolor="white", linewidth=0.8)

    # --- bar labels (drawn after ylim is set) ---
    pad = (ymax - ymin) * 0.015
    for mi, mname in enumerate(model_names):
        vals   = [MODELS[mname][key][c] for c in CONDS]
        offset = (mi - 0.5) * width
        for ci, val in enumerate(vals):
            if val == 0:
                continue
            fmt = f"{val:.1f}" if is_acc else f"{val:.4f}"
            ax.text(x[ci] + offset, val + pad, fmt,
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_title(title, fontsize=13, pad=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([COND_LABEL[c] for c in CONDS], fontsize=11)
    ax.tick_params(axis="y", labelsize=9)

    # --- special annotations ---
    if is_acc:
        ax.axhline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.4)
        d    = MODELS["Disinhibitory"]["acc"]["aud_only"]
        n    = MODELS["None (baseline)"]["acc"]["aud_only"]
        xpos = x[2] + 0.5 * width + 0.08
        ax.annotate("", xy=(xpos, d), xytext=(xpos, n),
                    arrowprops=dict(arrowstyle="<->", color="black", lw=1.8))
        ax.text(xpos + 0.12, (d + n) / 2,
                f"+{d - n:.1f}%", va="center", fontsize=11,
                fontweight="bold", color="black")

    if key == "visual_l2":
        for mi, mname in enumerate(model_names):
            full  = MODELS[mname]["visual_l2"]["full"]
            vis   = MODELS[mname]["visual_l2"]["vis_only"]
            ratio = full / vis if vis > 0 else 0
            offset = (mi - 0.5) * width
            # place ratio label well above the bars
            ax.text(x[0] + offset, full + (ymax - ymin) * 0.18,
                    f"{ratio:.2f}x", ha="center", fontsize=11,
                    color="darkgreen", fontweight="bold")

handles = [
    mpatches.Patch(facecolor=COLOR[m], hatch=HATCH[m], label=m,
                   alpha=0.85, edgecolor="gray", linewidth=0.5)
    for m in model_names
]
fig.legend(handles=handles, loc="upper right", fontsize=11,
           framealpha=0.9, bbox_to_anchor=(0.99, 0.99))
fig.suptitle("Disinhibitory vs None: Accuracy & Layer Activity", fontsize=14, y=1.01)
plt.tight_layout(h_pad=3.5, w_pad=2.5)

out = Path("results/dis_vs_none_comparison.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"saved -> {out}")
