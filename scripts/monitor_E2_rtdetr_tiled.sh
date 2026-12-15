#!/usr/bin/env bash
set -euo pipefail

ZIP="/Users/kaiartty/Downloads/E2_rtdetr_tiled_bundle.zip"
PROJECT="/Users/kaiartty/chula/course/digim/dig-img-project"
LOG="$PROJECT/.monitor_E2_rtdetr_tiled.log"
DONE_MARKER="$PROJECT/.monitor_E2_rtdetr_tiled.done"

exec >>"$LOG" 2>&1

has_partial() {
  shopt -s nullglob
  local parts=(
    /Users/kaiartty/Downloads/E2_rtdetr_tiled_bundle.zip.crdownload
    /Users/kaiartty/Downloads/E2_rtdetr_tiled_bundle.zip.part
    /Users/kaiartty/Downloads/E2_rtdetr_tiled_bundle.crdownload
    /Users/kaiartty/Downloads/*E2_rtdetr_tiled*.crdownload
    /Users/kaiartty/Downloads/*E2_rtdetr_tiled*.part
  )
  shopt -u nullglob
  for p in "${parts[@]}"; do
    [[ -e "$p" ]] && return 0
  done
  return 1
}

wait_for_zip() {
  local stable_size=-1
  local attempt=0
  local max_attempts=84
  local poll_sec=300
  while (( attempt < max_attempts )); do
    attempt=$((attempt + 1))
    now="$(date '+%Y-%m-%d %H:%M:%S')"
    if has_partial; then
      echo "[$now] attempt $attempt/${max_attempts}: partial download in progress, sleeping ${poll_sec}s"
      stable_size=-1
      sleep "$poll_sec"
      continue
    fi
    if [[ ! -f "$ZIP" ]]; then
      echo "[$now] attempt $attempt/${max_attempts}: zip not found, sleeping ${poll_sec}s"
      stable_size=-1
      sleep "$poll_sec"
      continue
    fi
    size="$(stat -f%z "$ZIP" 2>/dev/null || stat -c%s "$ZIP")"
    if [[ "$size" == "$stable_size" && "$size" -gt 0 ]]; then
      echo "[$now] zip ready and stable at ${size} bytes"
      return 0
    fi
    echo "[$now] attempt $attempt/${max_attempts}: zip size=${size} (waiting for stability), sleeping ${poll_sec}s"
    stable_size="$size"
    sleep "$poll_sec"
  done
  echo "[$now] TIMEOUT: zip not stable after $(( max_attempts * poll_sec / 60 )) minutes"
  return 1
}

main() {
  echo "=== monitor E2_rtdetr_tiled started $(date) ==="
  wait_for_zip

  cd "$PROJECT"
  echo "Extracting $ZIP into $PROJECT"
  unzip -o "$ZIP" -d "$PROJECT"

  if [[ ! -f "$PROJECT/results/E2_rtdetr_tiled/metrics.json" ]]; then
    echo "ERROR: metrics.json missing after extract"
    exit 1
  fi
  if [[ ! -f "$PROJECT/weights/E2_rtdetr_tiled_best.pt" ]]; then
    echo "WARN: weights/E2_rtdetr_tiled_best.pt not found (metrics may still be present)"
  fi

  echo "Running dataset.evaluate --table"
  uv run python -m dataset.evaluate --table

  echo "SUCCESS $(date)" > "$DONE_MARKER"
  echo "=== monitor E2_rtdetr_tiled finished $(date) ==="
}

main "$@"