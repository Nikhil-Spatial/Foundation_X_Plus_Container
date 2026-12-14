"""Check that the data files and folders of a run exist (paths from base/config/config_datasets.py).

Run on Sol, from the repository root, with the task list of an experiment script:
    ./nvidia.sh python ../tools/check_data_paths.py chexpertCLS,nihchestxray14CLS,tbx11kLOC
With no task list, every task of Foundation X+ is checked.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "base")
sys.path.insert(0, BASE)
from config.config_datasets import DATASETS_CONFIG

## Task -> config key prefix (Foundation X+ task names, see ACTIVE_TASKS in main_Consolidated.py)
TASK_PREFIX = {
    "chexpertCLS": "cls_chexpert_", "nihchestxray14CLS": "cls_nih_", "vindrcxrCLS": "cls_vindrcxr_",
    "nihshenzenCLS": "cls_shenzencxr_", "mimic2CLS": "cls_mimiccxr_", "tbx11kCLS": "cls_tbx11k_",
    "tbx11kLOC": "loc_tbx11k_", "node21CLS": "cls_node21_", "node21LOC": "loc_node21_",
    "candidptxCLS": "cls_candidptx_", "candidptxLOC": "loc_candidptx_", "candidptxSEG": "seg_candidptx_",
    "rsnapneumoniaCLS": "cls_rsnapneumonia_", "rsnapneumoniaLOC": "loc_rsnapneumonia_",
    "chestxdetCLS": "cls_chestxdet_", "chestxdetLOC": "loc_chestxdet_", "chestxdetSEG": "seg_chestxdet_",
    "siimacrCLS": "cls_siimacr_", "siimacrLOC": "loc_siimacr_", "siimacrSEG": "seg_siimacr_",
}


def main():
    tasks = sys.argv[1].replace("_", ",").split(",") if len(sys.argv) > 1 else list(TASK_PREFIX)
    tasks = [task for task in tasks if task]
    unknown = [task for task in tasks if task not in TASK_PREFIX]
    if unknown:
        raise SystemExit("Unknown task: " + ", ".join(unknown))
    missing = 0
    for task in tasks:
        print(task)
        for key, value in DATASETS_CONFIG.items():
            if not key.startswith(TASK_PREFIX[task]) or not isinstance(value, str) or "/" not in value:
                continue
            path = value if os.path.isabs(value) else os.path.join(BASE, value)
            found = os.path.exists(path)
            missing += not found
            print("  {:8s} {:32s} {}".format("ok" if found else "MISSING", key, path))
    print("All paths found." if missing == 0 else str(missing) + " path(s) missing: fix them in base/config/config_datasets.py")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
