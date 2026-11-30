#!/usr/bin/env bash
# strata-p100-os-tune.sh — Check and apply Linux kernel/PCIe/RAM/CPU tuning for Strata on Dell Precision T5810 + Tesla P100.
# Usage:
#   sudo bash ~/strata-p100-os-tune.sh --check          # Read-only audit (includes lspci MPS/MRRS & dmidecode DDR4 speed)
#   sudo bash ~/strata-p100-os-tune.sh --apply          # Apply safe tuning (iommu=pt, pcie_aspm=off, Relaxed Ordering, sysctl)
#   sudo bash ~/strata-p100-os-tune.sh --apply --max    # Also adds mitigations=off + intel_idle.max_cstate=1 (trusted local PC only)
#   sudo bash ~/strata-p100-os-tune.sh --undo           # Restore backed-up GRUB, modprobe, and sysctl settings
set -euo pipefail

BACKUP_DIR="/etc/strata-os-tune-backup"
GRUB_FILE="/etc/default/grub"
MODPROBE_FILE="/etc/modprobe.d/99-nvidia-pcie-strata.conf"
SYSCTL_FILE="/etc/sysctl.d/99-strata-perf.conf"
TMPFILES_FILE="/etc/tmpfiles.d/99-strata-thp.conf"

MODE="check"
MAX_MODE=0
for arg in "$@"; do
  case "$arg" in
    --check) MODE="check" ;;
    --apply) MODE="apply" ;;
    --max)   MAX_MODE=1 ;;
    --undo)  MODE="undo" ;;
    -h|--help)
      sed -n '2,7p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $arg"; exit 2 ;;
  esac
done

require_root() {
  if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: Please run with sudo: sudo bash $0 $*"
    exit 1
  fi
}

do_check() {
  require_root "$@"
  echo "=== 1. PCIe MaxPayloadSize / MaxReadReq / Link / Relaxed Ordering ==="
  for dev in 00:02.0 03:00.0 00:01.0 01:00.0; do
    echo "--- $dev ($(lspci -s "$dev" | cut -d' ' -f2-)) ---"
    lspci -s "$dev" -vv | grep -E "DevCap:|DevCtl:|LnkCap:|LnkSta:" || true
  done
  echo
  echo "=== 2. IOMMU Group Modes ==="
  for g in /sys/kernel/iommu_groups/*; do
    devs=$(ls "$g/devices" 2>/dev/null | tr '\n' ' ')
    if echo "$devs" | grep -qE "01:00\.0|03:00\.0|04:00\.0"; then
      echo "  group $(basename "$g"): type=$(cat "$g/type" 2>/dev/null) devs=$devs"
    fi
  done
  echo
  echo "=== 3. DDR4 DIMM Speed / Ranks (dmidecode) ==="
  dmidecode -t memory | grep -E "Locator:|Size:|Type:|Speed:|Configured Memory Speed:|Rank:|Manufacturer:|Part Number:" | grep -v "No Module Installed" || true
  echo
  echo "=== 4. Current GRUB / NVIDIA / Sysctl / THP / ASPM ==="
  grep -E "^GRUB_CMDLINE_LINUX" "$GRUB_FILE" || true
  echo "  Active /proc/cmdline: $(cat /proc/cmdline)"
  echo "  PCIe ASPM policy:     $(cat /sys/module/pcie_aspm/parameters/policy 2>/dev/null || echo n/a)"
  echo "  NVIDIA RelaxedOrder:  $(grep -E '^EnablePCIERelaxedOrderingMode' /proc/driver/nvidia/params 2>/dev/null || echo n/a)"
  echo "  vm.swappiness:        $(sysctl -n vm.swappiness)"
  echo "  sched_autogroup:      $(sysctl -n kernel.sched_autogroup_enabled)"
  echo "  THP enabled/defrag:   $(cat /sys/kernel/mm/transparent_hugepage/enabled) / $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
  echo "  THP shmem_enabled:    $(cat /sys/kernel/mm/transparent_hugepage/shmem_enabled)"
  echo "  C6 disabled?          $(cat /sys/devices/system/cpu/cpu0/cpuidle/state4/disable 2>/dev/null || echo n/a)"
}

do_apply() {
  require_root "$@"
  mkdir -p "$BACKUP_DIR"
  if [ ! -f "$BACKUP_DIR/grub.orig" ]; then
    cp -a "$GRUB_FILE" "$BACKUP_DIR/grub.orig"
    echo "Backed up $GRUB_FILE -> $BACKUP_DIR/grub.orig"
  fi

  # 1. Sysctl (immediate + persistent)
  cat > "$SYSCTL_FILE" <<'EOF'
# Strata local LLM workstation tuning
vm.swappiness = 1
kernel.sched_autogroup_enabled = 0
EOF
  sysctl --system >/dev/null
  echo "Applied $SYSCTL_FILE (vm.swappiness=1, kernel.sched_autogroup_enabled=0)"

  # 2. THP defrag = defer+madvise (immediate + persistent across reboots; avoids compaction stalls on 90+ GiB loads)
  if [ -w /sys/kernel/mm/transparent_hugepage/defrag ]; then
    echo defer+madvise > /sys/kernel/mm/transparent_hugepage/defrag || true
  fi
  cat > "$TMPFILES_FILE" <<'EOF'
w /sys/kernel/mm/transparent_hugepage/defrag - - - - defer+madvise
EOF
  echo "Configured THP defrag=defer+madvise (runtime + $TMPFILES_FILE)"

  # 3. NVIDIA PCIe Relaxed Ordering (effective after reboot / module reload)
  cat > "$MODPROBE_FILE" <<'EOF'
# Enable PCIe Relaxed Ordering on Intel Haswell-EP / Xeon E5 v3 for faster Tesla P100 DMA
options nvidia NVreg_EnablePCIERelaxedOrderingMode=1
EOF
  echo "Wrote $MODPROBE_FILE"

  # 4. GRUB kernel command line (idempotent merge onto original baseline)
  FLAGS="iommu=pt pcie_aspm=off transparent_hugepage=madvise"
  # If P100 supports 256B MPS while BIOS sets 128B, pci=pcie_bus_perf lets Linux try raising MPS safely
  FLAGS="$FLAGS pci=pcie_bus_perf"
  if [ "$MAX_MODE" -eq 1 ]; then
    FLAGS="$FLAGS mitigations=off intel_idle.max_cstate=1 processor.max_cstate=1"
    echo "MAX mode enabled: adding mitigations=off + max_cstate=1 (trusted local workstation only)"
  fi

  # Preserve original user flags (e.g. quiet splash) and append our managed flags cleanly
  ORIG_DEFAULT=$(grep -E '^GRUB_CMDLINE_LINUX_DEFAULT=' "$BACKUP_DIR/grub.orig" | head -n1 | sed -E 's/^GRUB_CMDLINE_LINUX_DEFAULT="(.*)"/\1/')
  NEW_DEFAULT="$ORIG_DEFAULT"
  for f in $FLAGS; do
    key="${f%%=*}"
    if ! echo " $NEW_DEFAULT " | grep -q " ${key}="; then
      NEW_DEFAULT="$NEW_DEFAULT $f"
    fi
  done
  NEW_DEFAULT=$(echo "$NEW_DEFAULT" | xargs)

  python3 - "$GRUB_FILE" "$NEW_DEFAULT" <<'PY'
import sys, re
p, val = sys.argv[1], sys.argv[2]
txt = open(p).read()
txt2 = re.sub(r'^GRUB_CMDLINE_LINUX_DEFAULT=.*$', f'GRUB_CMDLINE_LINUX_DEFAULT="{val}"', txt, flags=re.M)
open(p, "w").write(txt2)
PY

  echo "Updated GRUB_CMDLINE_LINUX_DEFAULT=\"$NEW_DEFAULT\""
  update-grub
  update-initramfs -u
  echo
  echo "DONE. Reboot to activate GRUB and NVIDIA driver changes, then re-run --check to verify."
}

do_undo() {
  require_root "$@"
  if [ -f "$BACKUP_DIR/grub.orig" ]; then
    cp -a "$BACKUP_DIR/grub.orig" "$GRUB_FILE"
    echo "Restored $GRUB_FILE from $BACKUP_DIR/grub.orig"
  fi
  rm -f "$MODPROBE_FILE" "$SYSCTL_FILE" "$TMPFILES_FILE"
  sysctl --system >/dev/null || true
  update-grub
  update-initramfs -u
  echo "Restored original OS config. Reboot to complete rollback."
}

case "$MODE" in
  check) do_check "$@" ;;
  apply) do_apply "$@" ;;
  undo)  do_undo "$@" ;;
esac
