#!/bin/zsh
# Remedy variants (min_samples_leaf 1, 5, 20 with quantile fit) on each line of a plan file:
#   <key> <target> [<target> ...]
# A fit whose result has five folds covering every planned target is skipped. A result
# for a different plan moves aside to results/oldcode/ and the fit runs again, since
# run_selection.py refuses to resume a file whose settings differ. A partial result
# for the same plan resumes from its finished folds.
# Usage: run_remedies.sh results/remedies_plan.txt
cd "$(dirname "$0")/.."
mkdir -p results/oldcode
while read -r key targets; do
  [[ -z "$key" ]] && continue
  f=results/selection_${key}_remedies.json
  if [[ -f $f ]]; then
    .venv/bin/python -I -c "
import json, sys
d = json.load(open('$f'))
planned = set('$targets'.split())
covered = len(d['folds']) == 5 and all(planned <= set(x['targets']) for x in d['folds'])
if covered:
    sys.exit(0)
sys.exit(4 if d.get('settings', {}).get('only') == sorted(planned) else 3)"
    case $? in
      0)
        echo "skip $key (done)"
        continue ;;
      3)
        echo "move aside $key (planned targets changed)"
        mv "$f" results/oldcode/ ;;
      4)
        echo "resume $key" ;;
      *)
        echo "cannot check $key"
        continue ;;
    esac
  fi
  echo "== $key: $targets"
  .venv/bin/python -I harness/run_selection.py $key --variants 1 5 20 --quantiles --tag _remedies \
    --only ${=targets} > logs/rem_${key}.log 2>&1
  echo "exit $key $?"
done < "$1"
