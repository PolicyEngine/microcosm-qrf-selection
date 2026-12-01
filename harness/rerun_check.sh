#!/bin/zsh
# Rerun finished remedy fits under the current harness and compare every stored number.
# A match keeps the new result and moves the old one to results/before_rerun/. A failed
# rerun or a mismatch keeps the old result and deletes the rerun's files, so the next
# attempt starts fresh; the script then exits 1 after trying every key.
# Usage: rerun_check.sh <key> [<key> ...]
cd "$(dirname "$0")/.."
mkdir -p logs results/before_rerun
failures=0
for key in "$@"; do
  f=results/selection_${key}_remedies.json
  targets=$(.venv/bin/python -I -c "import json; print(' '.join(json.load(open('$f'))['folds'][0]['targets']))")
  new=results/selection_${key}_rerun.json
  if ! .venv/bin/python -I harness/run_selection.py $key --variants 1 5 20 --quantiles --tag _rerun \
      --only ${=targets} > logs/rerun_${key}.log 2>&1; then
    echo "FAILED $key"
    rm -f -- $new results/selection_${key}_rerun_v*.csv(N)
    (( failures += 1 ))
    continue
  fi
  if ! .venv/bin/python -I harness/compare_runs.py $f $new; then
    echo "MISMATCH ${key}: kept $f"
    rm -f -- $new results/selection_${key}_rerun_v*.csv(N)
    (( failures += 1 ))
    continue
  fi
  mv $f results/before_rerun/
  mv $new $f
  for v in 1 5 20; do
    mv results/selection_${key}_rerun_v$v.csv results/selection_${key}_remedies_v$v.csv
  done
done
exit $((failures > 0))
