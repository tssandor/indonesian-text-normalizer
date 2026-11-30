#!/usr/bin/env bash
# One training/eval run on a fresh Colab runtime through the Colab CLI.
#   - retries GPU allocation across fallback GPU types
#   - uploads data/ as <=8 MB compressed parts (Colab rejects large single uploads)
#   - runs train.py (or custom SCRIPT) detached via nohup and polls safely
#   - downloads run.json, train.log, predictions_*.jsonl, and model/onnx artifacts
#   - ALWAYS stops the runtime on exit (success or failure) and logs compute units
#
# Usage:
#   ./colab_run.sh A100,G4,L4 v01-byt5-small --epochs 3 --batch-size 32
#   SCRIPT=train_reverse.py ./colab_run.sh L4,A100,G4 rev-byt5-small --epochs 8
#   ATTACH=1 ./colab_run.sh - v01-byt5-small
set -euo pipefail
cd "$(dirname "$0")"
GPU=$1 RUN=$2
shift 2
SCRIPT=${SCRIPT:-train.py}
TRAIN_ARGS=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' --run "$RUN" "$@")
SESSION=$(echo "idn-$RUN" | tr -c 'a-zA-Z0-9-\n' '-')
LOG=runs/$RUN/colab.log
REMOTE=/content/runs/$RUN
CONFIG=$HOME/.config/colab-cli/runs/$SESSION.json
mkdir -p "$(dirname "$CONFIG")" "runs/$RUN"
[ ! -e "runs/$RUN/run.json" ] || { echo "runs/$RUN already exists: pick a new run name" >&2; exit 1; }
ATTACH=${ATTACH:-}

limited() { local secs=$1; shift; perl -e 'alarm shift @ARGV; exec @ARGV' "$secs" "$@"; }

cli() {
  local tries=$1 secs=$2 i; shift 2
  for i in $(seq "$tries"); do
    limited "$secs" colab --config "$CONFIG" "$@" && return 0
    echo "$(date +%H:%M) colab $1 failed (try $i of $tries)" | tee -a "$LOG"
    sleep 20
  done
  return 1
}

code() {
  local tries=$1 secs=$2 src=$3 i
  for i in $(seq "$tries"); do
    printf '%s\n' "$src" | limited "$secs" colab --config "$CONFIG" exec -s "$SESSION" --timeout "$secs" && return 0
    echo "$(date +%H:%M) exec failed (try $i of $tries)" | tee -a "$LOG" >&2
    sleep 20
  done
  return 1
}

if [ -z "$ATTACH" ]; then
  echo "== $(date) start: $GPU ($SCRIPT), units before: $(colab usage 2>/dev/null | grep -i balance)" | tee -a "$LOG"
  assigned=""
  MAX_SLOTS=${MAX_SLOTS:-4}
  for round in $(seq 1 240); do
    active=$(colab usage 2>/dev/null | awk '/Active assignments:/ {print $3}' || echo "0")
    if [ "${active:-0}" -ge "$MAX_SLOTS" ]; then
      echo "$(date +%H:%M) $active/$MAX_SLOTS Colab slots busy (round $round/240), waiting 90s..." | tee -a "$LOG"
      sleep 90
      continue
    fi
    for g in ${GPU//,/ }; do
      if limited 180 colab --config "$CONFIG" new -s "$SESSION" --gpu "$g" >> "$LOG" 2>&1; then assigned=$g; break 2; fi
      echo "$(date +%H:%M) no $g available" | tee -a "$LOG"
    done
    sleep 60
  done
  [ -n "$assigned" ] || { echo "== $(date) FAILED: no GPU from $GPU assigned" | tee -a "$LOG"; exit 1; }
  echo "== $(date) assigned $assigned" | tee -a "$LOG"
fi

trap 'echo "== $(date) stopping $SESSION" | tee -a "$LOG"; cli 3 120 stop -s "$SESSION" 2>&1 | tee -a "$LOG"; echo "units after: $(colab usage 2>/dev/null | grep -i balance)" | tee -a "$LOG"' EXIT

if [ -z "$ATTACH" ]; then
  PARTS=$(mktemp -d)
  DATA_DIR="${DATA:-data}"
  COPYFILE_DISABLE=1 tar -czf - -C "$DATA_DIR" --exclude='raw' --exclude='gen' . \
    | split -b 8m - "$PARTS/data.tgz.part-"
  code 3 120 'import os; [os.makedirs(d, exist_ok=True) for d in ("/content/data", "/content/runs", "/content/upload")]'
  for f in "$PARTS"/data.tgz.part-*; do
    cli 3 300 upload -s "$SESSION" "$f" "/content/upload/$(basename "$f")"
  done
  rm -rf "$PARTS"
  code 3 300 '!cat /content/upload/data.tgz.part-* | tar -xzf - -C /content/data && rm -rf /content/upload && find /content/data -maxdepth 2 -type f -exec ls -lh {} +' 2>&1 | tee -a "$LOG"

  for pyf in metrics.py "$SCRIPT"; do
    if [ -f "$pyf" ]; then
      cli 3 120 upload -s "$SESSION" "$pyf" "/content/$pyf"
    fi
  done
  if [ -n "${EXTRA_UPLOAD:-}" ]; then
    for pyf in $EXTRA_UPLOAD; do
      cli 3 120 upload -s "$SESSION" "$pyf" "/content/$(basename "$pyf")"
    done
  fi

  echo "== $(date) install" | tee -a "$LOG"
  code 2 600 "$(cat "${SETUP:-colab_setup.ipy}")" 2>&1 | tee -a "$LOG"

  echo "== $(date) run $SCRIPT" | tee -a "$LOG"
  code 3 180 "$(cat <<PY
import os, shlex, subprocess
d = "$REMOTE"
os.makedirs(d, exist_ok=True)
if os.path.exists(d + "/pid"):
    print("already started pid", open(d + "/pid").read().strip())
else:
    args = " ".join(shlex.quote(a) for a in $TRAIN_ARGS)
    subprocess.run(["bash", "-c", f"cd /content && PYTHONUNBUFFERED=1 nohup python $SCRIPT {args} > {d}/train.log 2>&1 & echo \$! > {d}/pid"],
                   check=True)
    print("started pid", open(d + "/pid").read().strip())
PY
)" 2>&1 | tee -a "$LOG"
else
  echo "== $(date) attached to $SESSION" | tee -a "$LOG"
fi

POLL=$(cat <<PY
import os
d = "$REMOTE"
if os.path.exists(d + "/train.log"):
    lines = open(d + "/train.log", errors="replace").read().replace("\\r", "\\n").splitlines()
    print("\\n".join(l[:300] for l in lines[-4:] if l.strip()))
if os.path.exists(d + "/run.json"):
    print("__DONE__")
else:
    pid = open(d + "/pid").read().strip()
    try:
        alive = open(f"/proc/{pid}/stat").read().split(") ")[1][0] != "Z"
    except OSError:
        alive = False
    if not alive:
        print("__EXITED__")
PY
)

failures=0
while true; do
  sleep 45
  if ! out=$(code 1 180 "$POLL" 2>&1); then
    failures=$((failures + 1))
    echo "$(date +%H:%M) poll failed ($failures in a row)" | tee -a "$LOG"
    [ "$failures" -lt 15 ] || { echo "== $(date) FAILED: runtime unreachable for 15 checks" | tee -a "$LOG"; exit 1; }
    continue
  fi
  failures=0
  echo "$out" | grep -v -e '^\[colab\]' -e '^__' -e '^$' -e 'exec failed' | sed "s/^/$(date +%H:%M) /" | tee -a "$LOG"
  case "$out" in
    *__DONE__*) break ;;
    *__EXITED__*)
      cli 3 300 download -s "$SESSION" "$REMOTE/train.log" "runs/$RUN/train.log" || true
      echo "== $(date) FAILED: $SCRIPT exited without run.json; see runs/$RUN/train.log" | tee -a "$LOG"
      exit 1 ;;
  esac
done

echo "== $(date) download" | tee -a "$LOG"
remote_files() { cli 3 120 ls -s "$SESSION" "$1" | grep -v -e '^\[colab\]' -e '/$' -e '^$' -e 'failed (try' || true; }
for f in $(remote_files "$REMOTE" | grep -E '\.(jsonl?|log|npy)$'); do
  cli 3 600 download -s "$SESSION" "$REMOTE/$(basename "$f")" "runs/$RUN/$(basename "$f")"
done

if [ "${DOWNLOAD_MODEL:-1}" = "1" ]; then
  code 3 300 "$(cat <<PY
import os, subprocess
d = "$REMOTE"
targets = [x for x in ("model", "onnx", "onnx_int8") if os.path.isdir(os.path.join(d, x))]
if targets:
    subprocess.run(["tar", "-czf", f"{d}/artifacts.tgz", "-C", d, *targets], check=True)
    subprocess.run(["split", "-b", "40m", f"{d}/artifacts.tgz", f"{d}/artifacts.tgz.part-"], check=True)
    print("packed", targets)
PY
)" 2>&1 | tee -a "$LOG"
  for f in $(remote_files "$REMOTE" | grep -E '^artifacts\.tgz\.part-'); do
    cli 3 600 download -s "$SESSION" "$REMOTE/$(basename "$f")" "runs/$RUN/$(basename "$f")"
  done
  if ls "runs/$RUN"/artifacts.tgz.part-* >/dev/null 2>&1; then
    cat "runs/$RUN"/artifacts.tgz.part-* | tar -xzf - -C "runs/$RUN"
    rm -f "runs/$RUN"/artifacts.tgz.part-*
  fi
fi

ls -lh "runs/$RUN" | tee -a "$LOG"
