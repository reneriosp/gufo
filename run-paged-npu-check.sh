#!/bin/sh
# Paged KV on the NPU two-bank path: the same greedy requests with GUFO_PAGED_KV off and on (NPU whole-model,
# two-bank prefill), output must match byte for byte. NOT RUN YET: it needs root through pkexec to hold the
# GPU fabric clock and keep the NPU awake (a hang can need a power cycle; see gufo-handoff.md section 5), so run
# it yourself:      ! sh /home/user/gufo-paged/run-paged-npu-check.sh
# The clock and NPU power setting are restored on exit, including Ctrl-C. Check afterwards that both read "auto":
#   cat /sys/class/drm/card*/device/power_dpm_force_performance_level /sys/bus/pci/devices/0000:68:00.1/power/control
set -u
D=${PAGED_TREE:-/home/user/gufo-paged}
NPU_PCI=0000:68:00.1
FC=$D/tools/npu/fabric-clock.sh
[ -d /run/media/user/A4EA802BEA7FF7BE/gufo/fn ] || { echo "Windows drive not mounted" >&2; exit 1; }
if podman ps --format '{{.Names}}' | grep -q .; then
  echo "Other containers are running; check they are not using the GPU/NPU:"; podman ps --format '{{.Names}} {{.Status}}'
fi
restore() {
  podman rm -f gufo-pc >/dev/null 2>&1
  pkexec sh -c "sh $FC release; echo auto > /sys/bus/pci/devices/$NPU_PCI/power/control"
}
trap restore EXIT
trap 'exit 130' INT TERM
pkexec sh -c "sh $FC hold && echo on > /sys/bus/pci/devices/$NPU_PCI/power/control" || exit 1
PAGED_COMPARE_NPU=1 python3 -u -I "$D/paged-compare.py"
