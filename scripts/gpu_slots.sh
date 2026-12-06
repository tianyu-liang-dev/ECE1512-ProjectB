# Sourced by the run_*.sh scripts. Limits how many GPU jobs run at once across
# all scripts (default 3; set GPU_SLOTS to change). On a 16 GB card more than
# three concurrent jobs overflow GPU memory and every job slows down several-fold.
# A slot is a directory holding the PID of its owner; a slot whose owner no longer
# exists (e.g. after a crash or power cut) is reclaimed.
GPU_SLOTS=${GPU_SLOTS:-3}
SLOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/logs/gpu_slots"
mkdir -p "$SLOT_DIR"

acquire_slot() {
  while :; do
    for i in $(seq 1 "$GPU_SLOTS"); do
      if mkdir "$SLOT_DIR/$i" 2>/dev/null; then
        echo $$ > "$SLOT_DIR/$i/pid"; SLOT=$i; return
      fi
      owner=$(cat "$SLOT_DIR/$i/pid" 2>/dev/null)
      if [ -n "$owner" ] && ! kill -0 "$owner" 2>/dev/null; then
        rm -rf "$SLOT_DIR/$i"
      fi
    done
    sleep 20
  done
}

release_slot() { rm -rf "$SLOT_DIR/$SLOT"; }

# run a command while holding one GPU slot
with_slot() { acquire_slot; "$@"; local rc=$?; release_slot; return $rc; }
