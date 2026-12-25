#!/usr/bin/env python3
"""Figure 2 of the report: same-question pairs, right / tied / wrong against the trainee lawyer (numbers from label_diagnosis.py)."""
import sys
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 9.5, "pdf.fonttype": 42})
R = [("Judge, one overall score", 70, 30, 9, "0.69"), ("Trainee's labels, partial = 0", 51, 51, 7, "0.34"),
     ("Judge's labels, partial = 0", 31, 69, 9, "0.03"), ("Trainee's labels, partial = 0.5", 77, 17, 15, "0.49"),
     ("Judge's labels, partial = 0.5", 65, 25, 19, "0.20")]
Y = [0, 1.25, 2.1, 3.35, 4.2]
fig, ax = plt.subplots(figsize=(5.5, 1.72))
for y, (n, *v, rho) in zip(Y, R):
    x = 0
    for k, c, t in zip(v, ("#257de0", "#d3d7dc", "#f47230"), ("white", "black", "black")):
        ax.barh(y, k - .5, left=x, height=.68, color=c)
        ax.text(x + k / 2, y, k, ha="center", va="center", color=t)
        x += k
    ax.text(113, y, rho, va="center")
ax.set_yticks(Y, [r[0] for r in R]); ax.invert_yaxis(); ax.set_xlim(0, 122); ax.set_xticks([])
ax.text(113, -.75, r"$\rho$", va="center")
for x, c, t in ((0, "#257de0", "right order"), (30, "#d3d7dc", "tied"), (47, "#f47230", "wrong order")):
    ax.add_patch(plt.Rectangle((x, -.93), 2.2, .36, color=c, clip_on=False)); ax.text(x + 3.2, -.75, t, va="center")
ax.set_ylim(4.6, -1.05)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=.02)
