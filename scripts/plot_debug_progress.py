import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

EXPS = [
    ("vip_fix\n(circuit collapse)",    "results/0518_disinhibition_vip_fix/diagnostics/layer_rates.json"),
    ("tonic_sst\n(VIP still 0)",       "results/0518_disinhibition_tonic_sst/diagnostics/layer_rates.json"),
    ("no_vip_bias\n(VIP conditional)", "results/0519_disinhibition_no_vip_bias/diagnostics/layer_rates.json"),
    ("coupling_v4 *\n(circuit works)", "results/0519_disinhibition_coupling_v4/diagnostics/layer_rates.json"),
]
CONDS      = ["full", "vis_only", "aud_only"]
COND_LABEL = {"full": "Full (V+A)", "vis_only": "Vis only", "aud_only": "Aud only"}
COND_COLOR = {"full": "#333333",    "vis_only": "#2196F3",   "aud_only": "#E74C3C"}
KEY_LAYERS = [
    ("visual_l2", "Visual L2\n(disinhibition target)", "main"),
    ("vip",       "VIP\n(audio-driven excitation)",    "intern"),
    ("sst",       "SST\n(suppressed by VIP)",          "intern"),
]

width = 0.22
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

for col, (layer_key, panel_title, rate_key) in enumerate(KEY_LAYERS):
    ax = axes[col]
    x  = np.arange(len(EXPS))
    all_vals = []
    for ei, (_, json_path) in enumerate(EXPS):
        data = json.load(open(json_path))
        for ci, cond in enumerate(CONDS):
            val = data[rate_key].get(cond, {}).get(layer_key, 0.0)
            all_vals.append(val)
            offset = (ci - 1.0) * width
            ax.bar(ei + offset, val, width, color=COND_COLOR[cond], alpha=0.85)
            if val > 0:
                ax.text(ei + offset, val, f"{val:.4f}",
                        ha="center", va="bottom", fontsize=7)
    ax.set_title(panel_title, fontsize=11, pad=8)
    ax.set_ylabel("Mean spikes / neuron / timestep", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in EXPS], fontsize=8.5)
    ax.set_ylim(bottom=0, top=max(all_vals, default=0.01) * 1.25)
    ax.axvline(x=2.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.4)

patches = [mpatches.Patch(color=COND_COLOR[c], label=COND_LABEL[c], alpha=0.85) for c in CONDS]
fig.legend(handles=patches, loc="upper right", fontsize=9, framealpha=0.9)
fig.suptitle("Debugging Progress: VIP/SST Circuit Revival", fontsize=13, y=1.02)
plt.tight_layout()
out = Path("results/debug_progress_comparison.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"saved -> {out}")
