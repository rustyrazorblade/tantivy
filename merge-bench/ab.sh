#!/bin/bash
# ab.sh: A/B bench of the segment merge, base against patch, on one Linux host with perf.
#
#   merge-bench/ab.sh [-n RUNS] [-o OUT] BASE_REF PATCH_REF SHAPE...
#   merge-bench/ab.sh [-n RUNS] [-o OUT] BASE_REF - SHAPE...      # the base alone
#
# SHAPE is S1, S1q, S2, S3, S4, S5 (benches/merge_bench.rs) or `query`.
#
# For each ref, the script makes a detached worktree under OUT/src, builds
# benches/merge_bench.rs there with the same flags (frame pointers, line tables), and
# uses the base's Cargo.lock for the patch.  Then, for each shape:
#   1. RUNS runs of each side, interleaved (base, patch, base, patch, ...), each under
#      `perf stat` with the counters on for the merge (or the query sets) alone;
#   2. one `perf record` run of each side, and its top CPU frames;
#   3. for a merge shape, a hash of each merged file of each side (they should match).
# Then merge-bench/summarize.py prints the medians, the spreads, the instruction counts,
# the top frames and the keep rule.  Everything is kept in OUT.
#
# Run it from the root of a clone of the repository, on a host with nothing else running.
#
# Environment:
#   MERGE_AB_CARGO     the cargo command (default `cargo`), e.g. a wrapper that builds in a
#                      container; it must see OUT at the same path
#   MERGE_AB_FEATURES  the cargo features of the build (default `quickwit`)
#   MERGE_AB_HZ        the perf record frequency (default 999)
#   MERGE_AB_BUSY_FILE a file to touch before each run, for a host that stops when idle
set -euo pipefail

runs=5
out=""
while getopts "n:o:" opt; do
  case $opt in
    n) runs=$OPTARG ;;
    o) out=$OPTARG ;;
    *) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
[ $# -ge 3 ] || { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2; }
base_ref=$1; patch_ref=$2; shift 2
shapes=("$@")

repo=$(git rev-parse --show-toplevel)
here=$repo/merge-bench
cargo=${MERGE_AB_CARGO:-cargo}
features=${MERGE_AB_FEATURES:-quickwit}
hz=${MERGE_AB_HZ:-999}
base_sha=$(git rev-parse --verify "$base_ref^{commit}")
sides=(base)
if [ "$patch_ref" != - ]; then
  patch_sha=$(git rev-parse --verify "$patch_ref^{commit}")
  sides=(base patch)
fi
out=${out:-$repo/../merge-ab/$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$out/src"
out=$(cd "$out" && pwd)
{
  echo "base $base_ref $base_sha"
  [ ${#sides[@]} = 2 ] && echo "patch $patch_ref $patch_sha"
  echo "host $(hostname) $(nproc) cpus, $(uname -r)"
  echo "runs $runs, features $features"
} > "$out/README.txt"

busy() { [ -z "${MERGE_AB_BUSY_FILE:-}" ] || touch "$MERGE_AB_BUSY_FILE"; }
busy

build() {  # build <side> <sha>: prints the bench binary
  local side=$1 sha=$2 src=$out/src/$1
  if [ ! -d "$src" ]; then
    git worktree add -q --detach "$src" "$sha"
  fi
  if [ "$side" = patch ] && [ -f "$out/src/base/Cargo.lock" ]; then
    cp "$out/src/base/Cargo.lock" "$src/Cargo.lock"
  fi
  (
    cd "$src"
    RUSTFLAGS="-C force-frame-pointers=yes" CARGO_PROFILE_BENCH_DEBUG=line-tables-only \
      CARGO_TARGET_DIR="$out/target-$side" \
      $cargo bench --bench merge_bench --features "$features" --no-run \
      --message-format=json 2>"$out/build-$side.log"
  ) | python3 -I "$here/summarize.py" --executable
}

declare -A bin
for side in "${sides[@]}"; do
  sha=$base_sha; [ "$side" = patch ] && sha=$patch_sha
  bin[$side]=$(build "$side" "$sha")
  [ -x "${bin[$side]}" ] || { echo "ab: the $side build failed; see $out/build-$side.log" >&2; exit 1; }
  echo "ab: $side $sha -> ${bin[$side]}"
done

args_of() {  # args_of <shape>
  if [ "$1" = query ]; then echo query; else echo "merge $1"; fi
}

ctl=$out/ctl.fifo ack=$out/ack.fifo
rm -f "$ctl" "$ack"; mkfifo "$ctl" "$ack"

for shape in "${shapes[@]}"; do
  read -r -a args <<< "$(args_of "$shape")"
  for i in $(seq 1 "$runs"); do
    for side in "${sides[@]}"; do
      busy
      MERGE_BENCH_CTL="$ctl,$ack" perf stat -x, -e instructions:u,cycles:u,task-clock \
        --delay=-1 --control "fifo:$ctl,$ack" -o "$out/$shape.$side.$i.stat" \
        -- "${bin[$side]}" "${args[@]}" > "$out/$shape.$side.$i.log" 2>&1
      grep RESULT "$out/$shape.$side.$i.log" | grep -v 'kind=' | head -1 | sed "s/^/ab: $side $i: /" || true
    done
  done
  for side in "${sides[@]}"; do
    busy
    MERGE_BENCH_CTL="$ctl,$ack" perf record -q -F "$hz" -g --call-graph fp --delay=-1 \
      --control "fifo:$ctl,$ack" -o "$out/$shape.$side.perf.data" \
      -- "${bin[$side]}" "${args[@]}" > "$out/$shape.$side.profile.log" 2>&1
    perf report -i "$out/$shape.$side.perf.data" --no-children --sort dso,symbol --stdio -q \
      --percent-limit 0.5 -g none 2>/dev/null | head -30 > "$out/$shape.$side.top.txt"
    if [ "$shape" != query ]; then
      "${bin[$side]}" hash "$shape" 2>/dev/null | grep '^HASH' > "$out/$shape.$side.hash"
    fi
  done
done
rm -f "$ctl" "$ack"
python3 -I "$here/summarize.py" "$out" | tee "$out/summary.txt"
