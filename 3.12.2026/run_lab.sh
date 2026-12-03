#!/usr/bin/env bash
# Runs the full Gustafson weak-scaling lab (~100 min) and commits the raw
# telemetry right after each task, giving the required chronological Git trail:
#   1 scripts -> 2 task1 -> 3 task2 -> 4 task3 -> 5 task4 -> 6 RESULTS.txt
# Run it from inside this folder, which must be inside a Git repository:
#   bash run_lab.sh
set -uo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "not inside a git repo"; exit 1; }

commit() { git add "$@" && git commit -m "$MSG" || echo "(nothing to commit)"; }

MSG="Gustafson lab: add weak-scaling scripts, verifier and runner"
commit labcore.py task1_mc.py task2_membw.py task3_serial_dom.py task4_nbody_weak.py \
       verify_gustafson.py run_lab.sh .gitignore

"$PY" task1_mc.py          || exit 1; MSG="Task 1: Monte Carlo weak-scaling telemetry";      commit logs/task1.jsonl
"$PY" task2_membw.py       || exit 1; MSG="Task 2: memory-bandwidth weak-scaling telemetry"; commit logs/task2.jsonl
"$PY" task3_serial_dom.py  || exit 1; MSG="Task 3: serial-merge alpha_p telemetry";          commit logs/task3.jsonl
"$PY" task4_nbody_weak.py  || exit 1; MSG="Task 4: N-body ipc vs shm telemetry";             commit logs/task4.jsonl

"$PY" verify_gustafson.py | tee RESULTS.txt
MSG="Add RESULTS.txt (verify_gustafson.py output)"; commit RESULTS.txt
echo "Done. Now run: git push"
