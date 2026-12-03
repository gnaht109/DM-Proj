"""Usage: python plot_results.py [resultsDir]   (needs pandas, matplotlib)"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "results"
df = pd.read_csv(os.path.join(d, "results.csv")).fillna(0)  # NaN precision/F1 = model never predicts Yes
cm = pd.read_csv(os.path.join(d, "confusion.csv"))

def bar(cols, title, fname, ylabel, ref=None):
    ax = df.set_index("Classifier")[cols].plot(kind="bar", figsize=(9, 4.5), rot=25)
    if ref is not None:
        # 95% noise band of AUC under no signal: n_yes=2000, n_no=8000 -> SE ~ 0.0072
        ax.axhline(ref, color="red", ls="--", lw=1, label=f"chance = {ref}")
        ax.axhspan(ref - 0.0141, ref + 0.0141, color="red", alpha=0.12, label="95% chance band")
        ax.set_ylim(0.45, 0.55)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(d, fname), dpi=200); plt.close()

bar(["CV_Recall_Yes", "CV_Precision_Yes", "CV_F1_Yes"], "10-fold CV: minority class (Yes)", "chart_prf_yes.png", "score")
bar(["CV_AUC"], "10-fold CV: ROC AUC", "chart_auc.png", "AUC", ref=0.5)
bar(["Build_ms", "Predict_ms"], "Run time (train 8,000 / predict 2,000)", "chart_time.png", "ms")

fig, axes = plt.subplots(1, len(cm), figsize=(3.2 * len(cm), 3.4))
for ax, (_, r) in zip(axes if len(cm) > 1 else [axes], cm.iterrows()):
    ax.imshow([[r.TN, r.FP], [r.FN, r.TP]], cmap="Blues")
    for i, row in enumerate([[r.TN, r.FP], [r.FN, r.TP]]):
        for j, v in enumerate(row):
            ax.text(j, i, int(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["No", "Yes"]); ax.set_yticks([0, 1], ["No", "Yes"])
    ax.set_title(r.Classifier, fontsize=8); ax.set_xlabel("predicted"); ax.set_ylabel("actual")
plt.tight_layout(); plt.savefig(os.path.join(d, "chart_confusion.png"), dpi=200)
print(df.round(3).to_string(index=False))
