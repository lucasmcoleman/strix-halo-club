#!/usr/bin/env bash
# Preflight diagnostics for Strix Halo LLM inference. Run before any troubleshooting.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

FAIL=0
pass() { c_green  "  PASS  $*"; }
warn() { c_yellow "  WARN  $*"; }
fail() { c_red    "  FAIL  $*"; FAIL=1; }

echo "== strix-halo-club doctor =="

echo "-- Kernel --"
kver=$(uname -r)
pass "kernel $kver"
cmdline=$(cat /proc/cmdline)
if grep -q 'amdgpu.gttsize' <<<"$cmdline"; then
  pass "amdgpu.gttsize set: $(grep -o 'amdgpu.gttsize=[0-9]*' <<<"$cmdline")"
else
  warn "amdgpu.gttsize not set on kernel cmdline (default GTT split; community uses gttsize=126976 for ~124GB)"
fi
grep -q 'amd_iommu=off' <<<"$cmdline" \
  && pass "amd_iommu=off" \
  || warn "amd_iommu not off (community reports better perf with amd_iommu=off; INHERITED advice — untested here)"

echo "-- GPU devices --"
[[ -e /dev/kfd ]] && pass "/dev/kfd present" || fail "/dev/kfd missing (amdgpu/ROCm KFD not loaded)"
[[ -e /dev/dri/renderD128 ]] && pass "/dev/dri/renderD128 present" || fail "renderD128 missing"
for d in /sys/class/drm/card*/device/mem_info_gtt_total; do
  [[ -e "$d" ]] || continue
  gtt=$(( $(cat "$d") / 1073741824 ))
  vram_file="$(dirname "$d")/mem_info_vram_total"
  if [[ -e "$vram_file" ]]; then
    vram=$(( $(cat "$vram_file") / 1073741824 ))
  else
    vram="?"
  fi
  pass "GTT ${gtt}GB / VRAM ${vram}GB ($(dirname "$d"))"
done

echo "-- Groups --"
rgid=$(getent group render | cut -d: -f3)
vgid=$(getent group video  | cut -d: -f3)
if [[ -n "$rgid" && -n "$vgid" ]]; then
  pass "host GIDs: render=$rgid video=$vgid"
else
  fail "render/video group missing on host (render='$rgid' video='$vgid')"
fi
if [[ -f "$ENV_FILE" ]]; then
  envr=$(grep -E '^RENDER_GID=' "$ENV_FILE" | cut -d= -f2)
  envv=$(grep -E '^VIDEO_GID='  "$ENV_FILE" | cut -d= -f2)
  [[ "$envr" == "$rgid" ]] && pass ".env RENDER_GID matches" || fail ".env RENDER_GID=$envr != host $rgid"
  [[ "$envv" == "$vgid" ]] && pass ".env VIDEO_GID matches"  || fail ".env VIDEO_GID=$envv != host $vgid"
else
  warn ".env missing — run: cp .env.example .env"
fi

echo "-- Docker --"
docker info >/dev/null 2>&1 && pass "docker reachable" || fail "docker not reachable"

echo "-- Memory --"
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
total=$(awk '/MemTotal/    {print int($2/1048576)}' /proc/meminfo)
pass "RAM ${avail}GB available of ${total}GB"
(( avail < 30 )) && warn "low available memory — a model is probably loaded somewhere (production llama-swap :4004?)"

echo "-- NPU (XDNA 2) --"
if [[ -e /dev/accel/accel0 ]] && grep -q '^DRIVER=amdxdna' /sys/class/accel/accel0/device/uevent 2>/dev/null; then
  pass "NPU device /dev/accel/accel0 (amdxdna bound)"
elif lsmod | grep -q amdxdna; then
  pass "amdxdna module loaded (no /dev/accel/accel0 yet)"
else
  warn "amdxdna not active (NPU recipes unavailable)"
fi
curl -fsS -m 3 http://127.0.0.1:13305/api/v1/models >/dev/null 2>&1 \
  && pass "Lemonade responding on :13305" \
  || warn "Lemonade not responding on :13305 (NPU recipes unavailable)"

(( FAIL )) && { c_red "doctor: FAILURES detected"; exit 1; }
c_green "doctor: all checks passed (warnings are advisory)"
exit 0
