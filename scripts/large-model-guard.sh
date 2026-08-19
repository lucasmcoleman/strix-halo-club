#!/usr/bin/env bash
# large-model-guard.sh: startup guard for big-model serve scripts on this host.
#
# Source this from a recipe's serve.sh and call `large_model_guard` BEFORE the
# exec that launches the engine. It refuses to start (exit 75) rather than let
# a load proceed into a state this box is known to break in. llama-swap turns
# a non-starting upstream into a 502 for the caller, which is the outcome we
# want: a failed request beats a wedged machine.
#
# Three failure modes it encodes, all learned by causing them (2026-08-14):
#
#  1. MEMORY. A load that doesn't fit OOMs the whole box, not just itself
#     (the 07-31 ds4 incident killed the session and took llama-swap down for
#     3h; the 08-14 morning Ling load with --no-mmap killed the Hermes gateway
#     and user@1000). "Tight" means NO.
#
#  2. RELOAD CHURN. Repeatedly allocating and freeing a 60GiB+ Vulkan
#     allocation kills the device: vk::DeviceLostError, then llama-server hangs
#     in unkillable D-state holding all of its GTT until reboot. A single load
#     is fine; three in five minutes wedged the GPU. Hence the cooldown.
#
#  3. DEVICE LOST IS A STOP CONDITION. Once the engine has thrown
#     vk::DeviceLostError, the next start is what wedges the driver. The guard
#     trips a latch and refuses to start again until a human clears it, so an
#     unattended retry (llama-swap, a cron, another agent) cannot walk the box
#     into the wedge.
#
# Usage:
#   source "$REPO_ROOT/scripts/large-model-guard.sh"
#   large_model_guard <name> <required_gib> <logfile> [cooldown_seconds]
#
# Latch file: <repo>/.run/<name>.devicelost. Delete it deliberately, after
# confirming the GPU is healthy (usually meaning: after a reboot).

large_model_guard() {
    local name="${1:?name required}"
    local required_gib="${2:?required_gib required}"
    local log="${3:-}"
    local cooldown="${4:-180}"

    local repo_root state_dir
    repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    state_dir="$repo_root/.run"
    mkdir -p "$state_dir"

    local latch="$state_dir/$name.devicelost"
    local stamp="$state_dir/$name.laststart"
    local bootfile="$state_dir/$name.bootid"

    # --- 0. boot scoping ----------------------------------------------------
    # A device loss is only meaningful within the boot that produced it: the
    # reboot that recovers the GPU also clears the condition. Without this,
    # the stale error text left in the log would refuse every start forever.
    # On a new boot: drop the latch and rotate the log, so log inspection
    # below only ever sees this boot's output. History is kept in .prev.
    local boot_id prev_boot
    boot_id="$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown)"
    prev_boot="$(cat "$bootfile" 2>/dev/null || echo none)"
    if [[ "$prev_boot" == "none" ]]; then
        # No recorded boot: provenance of any existing log is unknown, so
        # assume it belongs to this boot and let the checks below inspect it.
        # Rotating here would hide a device loss that is still in force.
        echo "$boot_id" > "$bootfile"
        prev_boot="$boot_id"
    fi
    if [[ "$boot_id" != "$prev_boot" ]]; then
        if [[ -f "$latch" ]]; then
            echo "large_model_guard: new boot detected, clearing device-lost latch for $name" >&2
            rm -f "$latch"
        fi
        if [[ -n "$log" && -f "$log" ]]; then
            mv -f "$log" "$log.prev" 2>/dev/null || true
        fi
        rm -f "$stamp"
        echo "$boot_id" > "$bootfile"
    fi

    # --- 3. device-lost latch (checked first: it is the hard stop) ----------
    if [[ -f "$latch" ]]; then
        echo "REFUSING to start $name: device-lost latch is set ($latch)." >&2
        echo "  A previous run threw vk::DeviceLostError. Starting again is what" >&2
        echo "  wedges the amdgpu driver (unkillable D-state, GTT pinned until" >&2
        echo "  reboot). Confirm the GPU is healthy, then remove the latch." >&2
        return 75
    fi

    # Trip the latch if the last run's log ends in a device loss.
    if [[ -n "$log" && -f "$log" ]] && tail -n 200 "$log" 2>/dev/null | grep -q 'DeviceLostError'; then
        date -Is > "$latch"
        echo "REFUSING to start $name: previous run ended in vk::DeviceLostError." >&2
        echo "  Latch set at $latch; see $log. Reboot recovers the GPU." >&2
        return 75
    fi

    # --- 2. reload-churn cooldown ------------------------------------------
    if [[ -f "$stamp" ]]; then
        local last now age
        last="$(cat "$stamp" 2>/dev/null || echo 0)"
        now="$(date +%s)"
        age=$(( now - last ))
        if (( age < cooldown )); then
            echo "REFUSING to start $name: last start was ${age}s ago (cooldown ${cooldown}s)." >&2
            echo "  Rapid reload churn of a large Vulkan allocation causes device loss." >&2
            echo "  If the previous start failed, read the log and diagnose; do not retry." >&2
            return 75
        fi
    fi

    # --- 1. memory fit ------------------------------------------------------
    local avail_kb required_kb
    avail_kb="$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
    required_kb=$(( required_gib * 1048576 ))
    if (( avail_kb < required_kb )); then
        echo "REFUSING to start $name: MemAvailable $(( avail_kb / 1048576 ))GiB < required ${required_gib}GiB." >&2
        echo "  Check for leaked GTT from dead pids before assuming this is real demand:" >&2
        echo "  /sys/class/drm/card*/device/mem_info_gtt_used vs /sys/kernel/debug/dri/0/amdgpu_gem_info" >&2
        return 75
    fi

    date +%s > "$stamp"
    return 0
}
