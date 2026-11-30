#!/usr/bin/env bash
# Runs Apache-2.0 synthetic Indonesian dual-mode triplet generation on a Colab GPU via vLLM.
#   - prefers G4,A100,H100 for Qwen3-30B-A3B-Instruct-2507-FP8
#   - uploads existing triplets.jsonl for seamless resume
#   - runs generate_data.py detached via nohup and polls progress safely
#   - downloads triplets.jsonl, failures.jsonl, gen_stats.json, gen.log
#   - ALWAYS stops the Colab runtime on exit and logs compute units
#
# Usage:
#   ./colab_gen.sh G4,A100 pilot --count 60 --chunk-size 60
#   ./colab_gen.sh G4,A100 full --count 5000 --chunk-size 128
#   ATTACH=1 ./colab_gen.sh - full
set -euo pipefail
cd "$(dirname "$0")"
GPU=$1 JOB=$2
shift 2
REMOTE=/content/gen/$JOB
LOCAL=data/gen/$JOB
GEN_ARGS=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' --out-dir "$REMOTE" "$@")
SESSION=$(echo "idn-gen-$JOB" | tr -c 'a-zA-Z0-9-\n' '-')
LOG=$LOCAL/colab.log
CONFIG=$HOME/.config/colab-cli/runs/$SESSION.json
mkdir -p "$(dirname "$CONFIG")" "$LOCAL"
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
  echo "== $(date) start gen: $GPU, units before: $(colab usage 2>/dev/null | grep -i balance)" | tee -a "$LOG"
  assigned=""
  for round in $(seq 1 240); do
    active=$(colab usage 2>/dev/null | awk '/Active assignments:/ {print $3}' || echo "0")
    if [ "${active:-0}" -ge 3 ]; then
      echo "$(date +%H:%M) all 3 Colab slots busy (round $round/240), waiting 90s..." | tee -a "$LOG"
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
  code 3 120 "import os; os.makedirs('$REMOTE', exist_ok=True); os.makedirs('/content/upload', exist_ok=True)"
  cli 3 120 upload -s "$SESSION" metrics.py /content/metrics.py
  cli 3 120 upload -s "$SESSION" prompts.py /content/prompts.py
  if [ -f prompts_boost.py ]; then
    cli 3 120 upload -s "$SESSION" prompts_boost.py /content/prompts_boost.py
  fi
  cli 3 120 upload -s "$SESSION" generate_data.py /content/generate_data.py

  if [ -s "$LOCAL/triplets.jsonl" ]; then
    echo "== $(date) uploading existing $LOCAL/triplets.jsonl for resume" | tee -a "$LOG"
    PARTS=$(mktemp -d)
    COPYFILE_DISABLE=1 tar -czf - -C "$LOCAL" triplets.jsonl | split -b 8m - "$PARTS/resume.tgz.part-"
    for f in "$PARTS"/resume.tgz.part-*; do
      cli 3 300 upload -s "$SESSION" "$f" "/content/upload/$(basename "$f")"
    done
    rm -rf "$PARTS"
    code 3 300 "!cat /content/upload/resume.tgz.part-* | tar -xzf - -C $REMOTE && rm -rf /content/upload && wc -l $REMOTE/triplets.jsonl" 2>&1 | tee -a "$LOG"
  fi

  echo "== $(date) install vLLM" | tee -a "$LOG"
  code 2 900 "$(cat "${SETUP:-colab_gen_setup.ipy}")" 2>&1 | tee -a "$LOG"

  echo "== $(date) launch generate_data.py" | tee -a "$LOG"
  code 3 180 "$(cat <<PY
import os, shlex, subprocess
d = "$REMOTE"
os.makedirs(d, exist_ok=True)
if os.path.exists(d + "/pid"):
    print("already started pid", open(d + "/pid").read().strip())
else:
    args = " ".join(shlex.quote(a) for a in $GEN_ARGS)
    subprocess.run(["bash", "-c", f"cd /content && PYTHONUNBUFFERED=1 nohup python generate_data.py {args} > {d}/gen.log 2>&1 & echo \$! > {d}/pid"],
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
log_p = d + "/gen.log"
if os.path.exists(log_p):
    lines = open(log_p, errors="replace").read().replace("\\r", "\\n").splitlines()
    print("\\n".join(l[:300] for l in lines[-4:] if l.strip()))
if os.path.exists(d + "/gen_stats.json"):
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
      cli 3 300 download -s "$SESSION" "$REMOTE/gen.log" "$LOCAL/gen.log" || true
      echo "== $(date) FAILED: generate_data.py exited without gen_stats.json; see $LOCAL/gen.log" | tee -a "$LOG"
      exit 1 ;;
  esac
done

echo "== $(date) download" | tee -a "$LOG"
code 3 300 "$(cat <<PY
import os, subprocess
d = "$REMOTE"
targets = [x for x in ("triplets.jsonl", "failures.jsonl", "gen_stats.json", "gen.log") if os.path.exists(os.path.join(d, x))]
if targets:
    subprocess.run(["tar", "-czf", f"{d}/gen_out.tgz", "-C", d, *targets], check=True)
    subprocess.run(["split", "-b", "35m", f"{d}/gen_out.tgz", f"{d}/gen_out.tgz.part-"], check=True)
    print("packed", targets)
PY
)" 2>&1 | tee -a "$LOG"

remote_files() { cli 3 120 ls -s "$SESSION" "$1" | grep -v -e '^\[colab\]' -e '/$' -e '^$' -e 'failed (try' || true; }
rm -f "$LOCAL"/gen_out.tgz.part-*
for f in $(remote_files "$REMOTE" | grep -E '^gen_out\.tgz\.part-'); do
  cli 3 600 download -s "$SESSION" "$REMOTE/$(basename "$f")" "$LOCAL/$(basename "$f")"
done
if ls "$LOCAL"/gen_out.tgz.part-* >/dev/null 2>&1; then
  cat "$LOCAL"/gen_out.tgz.part-* | tar -xzf - -C "$LOCAL"
  rm -f "$LOCAL"/gen_out.tgz.part-*
fi
ls -lh "$LOCAL" | tee -a "$LOG"
