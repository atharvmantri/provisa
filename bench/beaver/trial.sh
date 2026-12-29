#!/usr/bin/env bash
# Copyright (c) 2026 Kenneth Stott
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# One step of the BEAVER trial (PROTOCOL.md) on a CI runner, as beaver-trial.yml runs it:
#   trial.sh setup | data | questions | retrieve | build <arm> | arm <raw|arm>
#
# The repository's logs are public and the dataset is behind a sign-in. So each step's output goes to
# a file on the runner, never uploaded, and the log gets counts, scores and, when a step fails, the
# kind of the error without its text.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${RUNNER_TEMP:?}/beaver-trial"
BEAVER="$WORK/beaver"
COMMIT=81a2a88
PY="$HERE/../../.venv/bin/python"
mkdir -p "$WORK/logs" "$WORK/records"

quietly() { # quietly <name> <command...>
  local name="$1" log="$WORK/logs/$1.log"
  shift
  local began=$SECONDS
  if "$@" >"$log" 2>&1; then
    echo "$name: done in $((SECONDS - began))s"
    return
  fi
  local kind
  kind="$(grep -oE '^([A-Za-z_]+\.)*[A-Za-z_]*(Error|Exception|Refused|Exit)\b' "$log" | tail -1 || true)"
  echo "::error::$name failed after $((SECONDS - began))s (${kind:-no Python error named})"
  exit 1
}

case "${1:?a step}" in
  setup)
    git clone -q https://github.com/beaverbench/beaver.git "$BEAVER"
    git -C "$BEAVER" checkout -q "$COMMIT"
    git -C "$BEAVER" apply "$HERE/claudecode-provisa.patch"
    # Tools of the trial alone, in no lock file: nothing of them ships.
    quietly packages uv pip install --python "$PY" claude-agent-sdk==0.2.205 datasets==5.2.0 \
      mysql-connector-python==26.10.0 sqlparse==0.6.1
    ;;
  data)
    cd "$BEAVER"
    quietly questions-download "$PY" data/download_hf.py --sample 100
    quietly dump-download "$PY" -c "from huggingface_hub import hf_hub_download as get
get('beaverbench/beaver-table', 'beaver_db.zip', repo_type='dataset', local_dir='$WORK/dump')"
    quietly unzip unzip -q "$WORK/dump/beaver_db.zip" -d "$WORK/dump/sql"
    du -sm "$WORK/dump/sql" | awk '{print "dump unpacked: " $1 " MB"}'
    load() {
      find "$WORK/dump/sql" -name '*.sql' -not -path '*/__MACOSX/*' -print0 | sort -z |
        while IFS= read -r -d '' dump; do
          MYSQL_PWD="$MYSQL_PASSWORD" mysql -h "$MYSQL_HOST" -P "$MYSQL_PORT" -u "$MYSQL_USER" <"$dump" || exit 1
        done
    }
    quietly load load
    ;;
  questions)
    quietly pick "$PY" "$HERE/pick_questions.py" --beaver "$BEAVER" --dataset "$DATASET"
    # A smoke run asks the first of the five questions kept apart from the trial's.
    "$PY" -c "import json, sys
folder, asked = '$BEAVER/data/$DATASET', int('$QUESTIONS')
smoke = json.load(open(folder + '/dev_smoke.json'))
assert 1 <= asked <= len(smoke), 'a smoke run asks 1 to %d questions' % len(smoke)
json.dump(smoke[:asked], open(folder + '/dev_sampled.json', 'w'))
print('questions:', asked)"
    ;;
  retrieve)
    cd "$BEAVER"
    quietly retrieve "$PY" retrieve/retrieve.py --dataset "$DATASET" --embed_provider openrouter
    ;;
  build)
    # The model alone: no question is asked and no AI is called.
    quietly "build-$2" "$PY" "$HERE/serve_model.py" --dataset "${DATASET/dw_real/dw}" --arm "$2" \
      --record "$WORK/records/$2.json" -- true
    cat "$WORK/records/$2.json"
    ;;
  arm)
    export PATH="$HERE/../../.venv/bin:$PATH"
    run=(bash "$BEAVER/eval/claudecode/run.sh" --model "$MODEL" --dataset "$DATASET" --setting 0
      --workers 3 --arm "$2" --timestamp trial)
    if [ "$2" = raw ]; then
      quietly "arm-$2" "${run[@]}"
    else
      # shellcheck disable=SC2016 # expanded by the inner shell: serve_model.py sets the address
      quietly "arm-$2" "$PY" "$HERE/serve_model.py" --dataset "${DATASET/dw_real/dw}" --arm "$2" \
        --record "$WORK/records/$2.json" -- \
        bash -c '"$@" --provisa_mcp "$PROVISA_MCP_URL"' _ "${run[@]}"
      cat "$WORK/records/$2.json"
    fi
    name="${MODEL//\//_}-beaver-$DATASET-setting0-$2-log-trial"
    cd "$BEAVER/eval"
    quietly "score-$2" "$PY" evaluate_ex_acc.py --dataset "$DATASET" \
      --input_dir "unified-output/claudecode/$name"
    "$PY" "$HERE/report_arm.py" --arm "$2" --output "claudecode/output/$name" \
      --unified "unified-output/claudecode/$name"
    ;;
  *)
    echo "no step $1" >&2
    exit 2
    ;;
esac
