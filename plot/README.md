# Foundation X+ run plots

`plot_runs.py` reads `export_csvFile.csv` from one or more run directories and draws one figure
per dataset and task (classification AUC, localization mAP@0.50:0.95, segmentation Dice), with
student and teacher curves. The title shows the split of the curve (val or test, from
`eval_splits.json`).

From the repository root, run:

~~~bash
python plot/plot_runs.py plots candid_seg_seed_100 candid_cls_seg_seed_100
~~~

Figures are written to `plots/<run>__<dataset>_<task>.png`. Runs that have not finished are skipped
unless `--include-partial` is given.

- focused: evaluations right after an epoch that trained that task of that dataset (solid line).
- focused + unfocused: every evaluation, including after epochs that trained another task
  (dotted line). Single-task runs only have the solid line.

The box on each figure gives the best focused value of the student and teacher, and the
final values.

Matplotlib is required. On Sol:

~~~bash
ml mamba
conda create -n plot python matplotlib
source activate plot
~~~

# Foreground Dice evaluation

`evaluation/eval_candid_seg_dice.py` loads saved checkpoints and evaluates the student and
teacher on the validation and test splits with pooled foreground Dice and mean Dice. By
default it picks the best student epoch, the best teacher epoch and the last epoch of each run.
Run it inside the container on a GPU node, from the repository root:

~~~bash
./nvidia.sh python ../evaluation/eval_candid_seg_dice.py --out ../seg_dice_eval \
    ../candid_seg_seed_100 ../candid_cls_seg_seed_100
~~~
