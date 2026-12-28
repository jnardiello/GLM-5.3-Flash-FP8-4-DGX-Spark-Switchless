#!/usr/bin/env bash
# TP4 serving watchdog — coordinated auto-restart from rank 0 (spark-3).
#
# This is a four-rank TP4 cluster: one rank's engine cannot rejoin three
# running peers, so per-container Docker auto-restart is deliberately NOT
# used. Every recovery is a coordinated `tp4ctl restart` (full-cluster down
# + up, launch order 3->2->1->0, waits for /health 200).
#
# Restart triggers (all require: no tp4ctl/launcher process active, cooldown
# elapsed, pause flag absent):
#   1. the serving container is POSITIVELY observed not Running on some rank
#      (state exited/dead/restarting, not "SSH unreachable"), on two
#      consecutive polls (crash/exit — e.g. the 2026-12-27 structured-outputs
#      engine crash), or
#   2. /health has failed continuously for HEALTH_GRACE seconds (hung
#      engine). The grace is long so a normal multi-minute weight load is
#      never interrupted.
#
# SSH-unreachable ranks are NEVER a restart trigger (hardened 2026-12-27 after
# the tailnet-ACL incident: a policy change broke node SSH, the watchdog read
# three healthy ranks as "unreachable", tore down the RUNNING cluster and
# aborted into a retry loop — full outage 22:12-22:40Z with health 200
# throughout). SSH loss means state UNKNOWN, not container dead; a truly dead
# TP4 worker rank hangs the collectives and /health fails, so trigger 2 still
# catches real deaths without SSH. While unreachable-only, the watchdog logs
# a CRITICAL line for the operator and keeps monitoring.
#
# Pause (maintenance windows):  touch ~/tp4/.watchdog-pause   (rm to resume)
# While paused the watchdog monitors and logs but never restarts.
#
# The watchdog guarantees the service is UP (health 200, four containers
# Running). It does not judge answer quality: the two functional gates run
# after each watchdog-initiated boot and are logged (CRITICAL on failure),
# never auto-remediated.
#
# Crash evidence: BEFORE every restart it captures `docker inspect` state and
# the full `docker logs` of the serving container from ALL FOUR ranks into
# ~/tp4-watchdog/crash-logs/<UTC-timestamp>/ — the launcher's teardown (rm+run)
# would otherwise purge the crashed container's logs, as happened for the
# 2026-12-27 13:39 crash.

set -u

TP4_HOME="$HOME/tp4"
PAUSE_FLAG="$TP4_HOME/.watchdog-pause"
LOCK=/tmp/tp4-watchdog.lock
POLL=30               # seconds between checks
COOLDOWN=300          # minimum seconds between restart attempts
HEALTH_GRACE=1500     # sustained /health failure before restart (25 min)
RESTART_TIMEOUT=2400  # bound for one tp4ctl restart, weight load included

exec 9>"$LOCK" 2>/dev/null || exit 1
flock -n 9 || { echo "tp4-watchdog: another instance holds $LOCK; exiting"; exit 0; }

log() { printf '%s tp4-watchdog: %s\n' "$(date -u +%FT%TZ)" "$*"; }

# --- site values from the node-side recipe (deploy.sh keeps it current) ---
NODES="" CONTAINER="" API_PORT="" SERVED_NAME=""
eval "$(grep -E '^(NODES|CONTAINER|API_PORT|SERVED_NAME)=' "$TP4_HOME/cluster.env" 2>/dev/null)" || true
NODES=${NODES:-"spark-3 spark-4 spark-1 spark-2"}
CONTAINER=${CONTAINER:-glm53_fp8_dflash_tp4}
API_PORT=${API_PORT:-8000}
SERVED_NAME=${SERVED_NAME:-glm-5.3-flash}
BASE="http://127.0.0.1:${API_PORT}"

healthy() { curl -fsS -m 10 -o /dev/null "$BASE/health" 2>/dev/null; }

# Sets RANKS_DOWN / RANKS_UNREACHABLE: "down" counts ranks whose container
# state was POSITIVELY observed as not Running; "unreachable" counts ranks we
# could not query at all (SSH failure — state unknown, never a trigger).
check_ranks() {
  local n r
  RANKS_DOWN=0
  RANKS_UNREACHABLE=0
  for n in $NODES; do
    r=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$n" \
        "sudo -n docker inspect -f '{{.State.Running}}' '$CONTAINER' 2>/dev/null") || r=""
    if [ -z "$r" ]; then
      RANKS_UNREACHABLE=$((RANKS_UNREACHABLE + 1))
      log "rank $n: SSH unreachable (state unknown, not a restart trigger)"
    elif [ "$r" != "true" ]; then
      RANKS_DOWN=$((RANKS_DOWN + 1))
      log "rank $n: container not Running (state: $r)"
    fi
  done
}

controller_busy() {
  pgrep -f 'tp4ctl (up|down|restart|poweroff)|launch-glm53-tp4' >/dev/null 2>&1
}

run_gates() {
  local body ok1=0 ok2=0
  body=$(curl -fsS -m 90 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_NAME\",\"temperature\":0,\"max_tokens\":64,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of Italy? Reply with one sentence.\"}]}" 2>/dev/null)
  grep -q "Rome" <<<"$body" 2>/dev/null && ok1=1
  body=$(curl -fsS -m 90 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_NAME\",\"max_tokens\":256,\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Milan?\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"tool_choice\":\"auto\"}" 2>/dev/null)
  grep -q '"tool_calls"' <<<"$body" 2>/dev/null && ok2=1
  if [ "$ok1" = 1 ] && [ "$ok2" = 1 ]; then
    log "post-restart gates: PASS (coherent response + tool call)"
  else
    log "CRITICAL: post-restart gates FAILED (coherent=$ok1 tool_call=$ok2) — engine is up but answers need operator review"
  fi
}

capture_crash_logs() {
  local ts dir n
  ts=$(date -u +%Y%m%dT%H%M%SZ)
  dir="$HOME/tp4-watchdog/crash-logs/$ts"
  mkdir -p "$dir"
  log "capturing pre-restart evidence (inspect + full logs, all ranks) -> $dir"
  for n in $NODES; do
    {
      echo "=== node $n  captured $(date -u +%FT%TZ) ==="
      ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "$n" \
        "sudo -n docker inspect '$CONTAINER' --format 'State={{json .State}}' 2>/dev/null; sudo -n docker logs --timestamps '$CONTAINER' 2>&1" \
        >"$dir/$n.log" 2>&1 || echo "(capture failed for $n)" >>"$dir/$n.log"
    } &
  done
  wait
  chmod -R go-rwx "$dir" 2>/dev/null || true
}

log "watchdog started: nodes='$NODES' container='$CONTAINER' health=$BASE/health"
log "policy: coordinated tp4ctl restart; cooldown=${COOLDOWN}s; health grace=${HEALTH_GRACE}s; pause flag=$PAUSE_FLAG"

last_restart=0
health_bad_since=0
ranks_bad_streak=0
prev_state=""

while true; do
  sleep "$POLL"
  now=$(date +%s)

  if [ -e "$PAUSE_FLAG" ]; then
    if [ "$prev_state" != "paused" ]; then
      log "PAUSED ($PAUSE_FLAG present): monitoring only, no restarts"
      prev_state="paused"
    fi
    health_bad_since=0
    ranks_bad_streak=0
    continue
  fi

  if healthy; then
    [ "$health_bad_since" -ne 0 ] && log "health recovered"
    health_bad_since=0
    h=ok
  else
    if [ "$health_bad_since" -eq 0 ]; then
      health_bad_since=$now
      log "health failing (grace ${HEALTH_GRACE}s before restart)"
    fi
    h=fail
  fi

  if controller_busy; then
    if [ "$prev_state" != "busy" ]; then
      log "tp4ctl/launcher active (operator or autostart): standing by"
      prev_state="busy"
    fi
    continue
  fi

  check_ranks
  if [ "$RANKS_DOWN" -gt 0 ]; then
    ranks_bad_streak=$((ranks_bad_streak + 1))
  else
    ranks_bad_streak=0
  fi

  trigger=""
  [ "$ranks_bad_streak" -ge 2 ] && trigger="serving container POSITIVELY down on a rank (${ranks_bad_streak} consecutive polls)"
  if [ -z "$trigger" ] && [ "$health_bad_since" -ne 0 ] \
     && [ $((now - health_bad_since)) -ge "$HEALTH_GRACE" ]; then
    trigger="health failed continuously for ${HEALTH_GRACE}s"
  fi

  if [ "$RANKS_UNREACHABLE" -gt 0 ] && [ "$RANKS_DOWN" -eq 0 ] && [ -z "$trigger" ]; then
    if [ "$prev_state" != "ssh-unreachable" ]; then
      log "CRITICAL: $RANKS_UNREACHABLE rank(s) SSH-unreachable but no container positively down and health=$h — NOT restarting (state unknown is not evidence of death; see incident 2026-12-27 tailnet-ACL/watchdog outage)"
      prev_state="ssh-unreachable"
    fi
    continue
  fi

  if [ -z "$trigger" ]; then
    if [ "$prev_state" != "ok" ]; then log "state: healthy (health=$h, ranks positively down=$RANKS_DOWN, unreachable=$RANKS_UNREACHABLE)"; prev_state="ok"; fi
    continue
  fi

  if [ $((now - last_restart)) -lt "$COOLDOWN" ]; then
    log "trigger: $trigger — cooldown active, waiting"
    prev_state="cooldown"
    continue
  fi

  log "TRIGGER: $trigger — coordinated four-rank restart begins"
  capture_crash_logs
  last_restart=$now
  health_bad_since=0
  ranks_bad_streak=0
  prev_state="restarting"
  if (cd "$TP4_HOME" && timeout "$RESTART_TIMEOUT" ./tp4ctl restart) >/tmp/tp4-watchdog-restart.log 2>&1; then
    log "tp4ctl restart finished rc=0"
  else
    log "tp4ctl restart FAILED rc=$? (details: /tmp/tp4-watchdog-restart.log); will retry after cooldown"
  fi
  if healthy; then
    log "health 200 after restart; running functional gates"
    run_gates
  else
    log "health still failing after restart; next attempt after cooldown"
  fi
done
