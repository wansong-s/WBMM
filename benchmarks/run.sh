#!/usr/bin/env bash
# Run from any directory. Extra options are passed to the Python module.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-python}"
task="${1:-plan}"
if (( $# )); then shift; fi

usage() {
    echo "Usage: bash benchmarks/run.sh [list|plan|check|classification|segmentation|detection|all|operators] [options]"
    echo "Use list to see methods, --window-sizes 7 14 --dw-kernels 5 13 to compare, --no-memory to hide peak MiB."
    echo "Add --dry-run for a preview or --check-only to skip timing."
}
action=(--run)
case "$task" in
    -h|--help|help) usage; exit 0 ;;
    list|--list-methods|--list-operators) exec "$python_bin" -m benchmarks.benchmark_wbmm --list-methods ;;
    plan) task=all; action=(--dry-run) ;;
    check) task=all; action=(--check-only) ;;
    classification|segmentation|detection|all|operators)
        for opt in "$@"; do
            case "$opt" in
                --run|--check-only|--dry-run) action=(); break ;;
            esac
        done ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "$task" == operators ]]; then
    exec "$python_bin" -u -m benchmarks.benchmark_wbmm "${action[@]}" "$@"
fi
exec "$python_bin" -u -m benchmarks.benchmark_end_to_end "${action[@]}" --task "$task" "$@"
