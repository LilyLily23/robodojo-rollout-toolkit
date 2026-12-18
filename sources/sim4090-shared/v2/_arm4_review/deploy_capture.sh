#!/bin/bash
set -euo pipefail
review=/mnt/public/hhx/Sim/v2/_arm4_review
live=/mnt/public/hhx/Sim/v2
backup="$review/production_before_history_reset"
drivers=(
  takeover_wallx/scripts/takeover_wallx.py
  takeover_restore/bin/takeover_restore.py
  takeover_vpp2/bin/takeover_restore_bt.py
  takeover_vpp2/bin/takeover_restore_vpp2.py
)
for path in "${drivers[@]}"; do
  test -f "$live/$path"
  test -f "$review/production/$path"
done
mkdir "$backup"
sha256sum -c "$review/production_baseline.sha256"
for path in "${drivers[@]}"; do
  mkdir -p "$backup/$(dirname "$path")"
  cp -p "$live/$path" "$backup/$path"
done
common=takeover_wallx/scripts/takeover_capture.py
test ! -e "$live/$common"
install -m 644 "$review/production/$common" "$live/$common.arm4-new"
mv -f "$live/$common.arm4-new" "$live/$common"
for path in "${drivers[@]}"; do
  mode=$(stat -c %a "$live/$path")
  install -m "$mode" "$review/production/$path" "$live/$path.arm4-new"
  mv -f "$live/$path.arm4-new" "$live/$path"
  cmp "$review/production/$path" "$live/$path"
done
