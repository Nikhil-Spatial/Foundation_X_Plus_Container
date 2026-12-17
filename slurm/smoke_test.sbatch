#!/bin/bash
#SBATCH --job-name=fxplus_smoke
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --output=logs/%x-%j.log

# Runs short smoke tests one after another, checks their output files and prints PASS or FAIL for each.
# Run from the root of the repository:
#   mkdir -p logs
#   sbatch -A <your_account> slurm/smoke_test.sbatch                  (the three default tests below)
#   sbatch -A <your_account> slurm/smoke_test.sbatch all_datasets     (only the named experiments)
# Add ":test" to an experiment name to evaluate on the test split after each epoch.
# Outputs: <experiment>_smoke_seed_<job id>/ (can be deleted afterwards)
set -uo pipefail

cd "$SLURM_SUBMIT_DIR" || exit 1
nvidia-smi

if [[ $# -gt 0 ]]; then
    tests=("$@")
else
    tests=(candid_cls_loc candid_seg:test multi_cls_loc_seg)
fi
seed="$SLURM_JOB_ID"

# check_outputs <run folder> <number of tasks> <val|test>
check_outputs() {
    local run_dir="$1" expected=$((2 * $2)) split="$3" ok=0 file rows
    for file in eval_splits.json final-test/last/export_csvFile.csv final-test/best/export_csvFile.csv final-test/best/best_epochs.json; do
        if [[ ! -s "$run_dir/$file" ]]; then
            echo "Missing: $run_dir/$file"
            ok=1
        fi
    done
    [[ $ok -eq 0 ]] || return 1

    echo "--- eval_splits.json"
    cat "$run_dir/eval_splits.json"
    echo
    if [[ "$split" == test ]] && grep -q '"val"' "$run_dir/eval_splits.json"; then
        echo "Expected only the test split in eval_splits.json"
        ok=1
    fi
    # One row per task for Student and for Teacher
    for file in last best; do
        rows=$(($(grep -c . "$run_dir/final-test/$file/export_csvFile.csv") - 1))
        echo "--- final-test/$file: $rows rows (expected $expected)"
        cat "$run_dir/final-test/$file/export_csvFile.csv"
        [[ $rows -eq $expected ]] || ok=1
    done
    return $ok
}

summary=()
failed=0
for item in "${tests[@]}"; do
    experiment="${item%%:*}"
    split=val
    [[ "$item" == *:test ]] && split=test
    script="experiment_scripts/$experiment/start_${experiment}.sh"
    echo
    echo "===== $item ====="
    started=$SECONDS
    result=FAIL
    if [[ ! -f "$script" ]]; then
        echo "No such experiment: $experiment"
    elif ! bash "$script" "$seed" --smoke --eval_split "$split"; then
        echo "Training stopped with an error"
    else
        tasks=$(grep -oE '[a-z0-9]+(CLS|LOC|SEG)' "$script" | sort -u | wc -l)
        if check_outputs "${experiment}_smoke_seed_${seed}" "$tasks" "$split"; then
            result=PASS
        fi
    fi
    [[ $result == PASS ]] || failed=1
    summary+=("$result  $item  ($(((SECONDS - started) / 60)) min)")
done

echo
echo "===== SMOKE TEST SUMMARY ====="
printf '%s\n' "${summary[@]}"
exit $failed
