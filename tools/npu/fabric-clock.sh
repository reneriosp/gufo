#!/bin/sh
# usage: fabric-clock.sh hold | release | status   (hold and release need root)
# Pins the GPU fabric clock (pp_dpm_fclk) at its top level. The NPU build of
# gufo needs it held while the GPU and the NPU work together.
set -u
# The iGPU (gfx1151 = KFD gfx_target_version 110501), not just the first card with a pp_dpm_fclk: with a discrete GPU
# installed (a Radeon AI PRO R9700 became card1) the card numbers are not fixed, and holding the wrong card's clock
# leaves it in manual mode. KFD gives the render minor; the card is the one with the same PCI device.
igpu=""
for node in /sys/class/kfd/kfd/topology/nodes/*; do
  [ "$(awk '/^gfx_target_version/{print $2}' "$node/properties" 2>/dev/null)" = 110501 ] || continue
  minor=$(awk '/^drm_render_minor/{print $2}' "$node/properties")
  igpu=$(readlink -f "/sys/class/drm/renderD$minor/device" 2>/dev/null)
done
dev=""
if [ -n "$igpu" ]; then
  for d in /sys/class/drm/card*/device; do
    [ "$(readlink -f "$d")" = "$igpu" ] && [ -e "$d/pp_dpm_fclk" ] && { dev=$d; break; }
  done
fi
if [ -z "$dev" ]; then
  # No KFD match (older kernel or another APU): the first card that has the file.
  for dev in /sys/class/drm/card*/device; do
    [ -e "$dev/pp_dpm_fclk" ] && break
  done
fi
[ -e "$dev/pp_dpm_fclk" ] || { echo "fabric-clock: no amdgpu pp_dpm_fclk" >&2; exit 1; }
top=$(grep -c . "$dev/pp_dpm_fclk")
top=$((top - 1))

held() {
  [ "$(cat "$dev/power_dpm_force_performance_level")" = manual ] &&
    [ "$(grep -c '\*' "$dev/pp_dpm_fclk")" = 1 ] &&
    grep '\*' "$dev/pp_dpm_fclk" | grep -q "^$top:"
}

case "${1:-status}" in
  hold)
    echo manual > "$dev/power_dpm_force_performance_level" &&
      echo "$top" > "$dev/pp_dpm_fclk" || exit 1
    i=0
    until held || [ "$i" -ge 50 ]; do sleep 0.1; i=$((i + 1)); done
    held && echo "fclk held at level $top" || { echo "fabric-clock: could not hold it" >&2; exit 1; } ;;
  release)
    echo auto > "$dev/power_dpm_force_performance_level" && echo released ;;
  status)
    if held; then echo "held"; else echo "NOT held"; exit 1; fi ;;
  *) echo "usage: $0 hold | release | status" >&2; exit 2 ;;
esac
