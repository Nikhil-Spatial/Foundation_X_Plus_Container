"""Plot Foundation X CANDID-PTX validation curves (Student vs Teacher), focused vs focused + unfocused.

focused            = evaluations made right after an epoch that trained THAT task
                     (e.g. localization mAP measured after a localization epoch)
focused + unfocused = every evaluation, including those after epochs that trained another task

Usage (from the repository root):
  python plot/plot_runs.py <out_dir> <run_dir> [<run_dir> ...] [--include-partial]
  e.g. python plot/plot_runs.py plots candid_seg_seed_100 candid_cls_seg_seed_100
Each run_dir is an experiment output folder (<experiment>_seed_<seed>) with export_csvFile.csv.
Runs that have not finished are skipped unless --include-partial is given.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {  # experiment name -> run label
    "candid_seg": "segmentation only",
    "candid_cls_seg": "classification + segmentation",
    "candid_loc_seg": "localization + segmentation",
    "candid_cls_loc_seg": "classification + localization + segmentation",
}
TASKS = {  # task name -> (csv column, y label, short tag)
    "Classification": ("AUC", "AUC (%)", "cls"),
    "Localization": ("mAP50_95", "mAP@0.50:0.95 (%)", "loc"),
    "Segmentation": ("DICE", "Dice (%)", "seg"),
}
COLORS = {"Student": "#1f77b4", "Teacher": "#ff7f0e"}
ALL_EMPTY_DICE = 100 * 534 / 646  # mean Dice of predicting every mask empty on the validation split
TOTAL_EPOCHS = {"candid_cls_loc_seg": 300}  # task epochs per run (experiment_scripts)
DEFAULT_EPOCHS = 200


def load(path):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            task = r["Task-Test"].split("_")[0]
            col = TASKS.get(task, (None,))[0]
            if col is None or r[col] in ("-", ""):
                continue
            trained = r["Task-Train"].split("_")[0]
            rows.setdefault((task, r["Model"]), []).append(
                (int(r["Epoch"]), float(r[col]), trained == task))
    for v in rows.values():
        v.sort()
    return rows


def plot(rows, task, run_label, single_task, out_png, total=200):
    col, ylabel, _ = TASKS[task]
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    for model in ("Student", "Teacher"):
        pts = rows.get((task, model), [])
        if not pts:
            continue
        c = COLORS[model]
        if single_task:  # every epoch trains this task, so focused == all
            ax.plot([e for e, _, _ in pts], [y for _, y, _ in pts], color=c, lw=1.6, label=model)
            continue
        ax.plot([e for e, _, _ in pts], [y for _, y, _ in pts], color=c, lw=1.4, ls=":",
                alpha=0.8, label=f"{model} focused + unfocused")
        foc = [(e, y) for e, y, f in pts if f]
        ax.plot([e for e, _ in foc], [y for _, y in foc], color=c, lw=1.8, label=f"{model} focused")
    if task == "Segmentation":
        ax.axhline(ALL_EMPTY_DICE, color="0.45", lw=1.0, ls="--",
                   label=f"All-empty baseline ({ALL_EMPTY_DICE:.2f})")
        ax.set_ylim(0, 100)
    lines = []
    for model in ("Student", "Teacher"):
        pts = rows.get((task, model), [])
        if not pts:
            continue
        foc = [(e, y) for e, y, f in pts if f] or [(e, y) for e, y, _ in pts]
        be, by = max(foc, key=lambda t: t[1])
        lines.append(f"Best {model.lower()}: {by:.2f} @ epoch {be}")
    fin = {m: [(e, y) for e, y, _ in rows.get((task, m), [])][-1:] for m in ("Student", "Teacher")}
    if fin["Student"] and fin["Teacher"]:
        (fe, fs), (_, ft) = fin["Student"][0], fin["Teacher"][0]
        lines.append(f"{'Final' if fe >= total else 'Latest'} (epoch {fe}): S {fs:.2f} / T {ft:.2f}")
    ax.text(0.985, 0.36 if task == "Segmentation" else 0.32, "\n".join(lines), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.75", alpha=0.95))
    last = max(e for v in rows.values() for e, _, _ in v)
    status = "" if last >= total else f", epoch {last}/{total}"
    head, tail = f"CANDID-PTX {task}: Foundation X Swin-B 224x224", f"({run_label}{status})"
    ax.set_title(f"{head} {tail}" if len(head) + len(tail) < 80 else f"{head}\n{tail}", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-2, total + 5)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    include_partial = "--include-partial" in sys.argv
    out, *run_dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
    os.makedirs(out, exist_ok=True)
    made = []
    for run_dir in run_dirs:
        tag = os.path.basename(os.path.normpath(run_dir))
        experiment = tag.split("_seed_")[0].replace("_smoke", "")
        label = RUNS.get(experiment, experiment)
        path = os.path.join(run_dir, "export_csvFile.csv")
        if not os.path.exists(path):
            print("skip (missing):", path)
            continue
        rows = load(path)
        last = max(e for v in rows.values() for e, _, _ in v)
        total = TOTAL_EPOCHS.get(experiment, DEFAULT_EPOCHS)
        if last < total and not include_partial:
            print(f"skip (in progress, epoch {last}/{total}):", path)
            continue
        tasks = [t for t in TASKS if any(k[0] == t for k in rows)]
        for task in tasks:
            png = os.path.join(out, f"{tag}__{TASKS[task][2]}.png")
            plot(rows, task, label, len(tasks) == 1, png, total)
            made.append(png)
    print("\n".join(made))


if __name__ == "__main__":
    main()
