# TP4 serving watchdog

`tp4-watchdog.sh` runs on rank 0 (spark-3) as the `tp4-watchdog.service`
systemd unit and performs coordinated full-cluster recovery: a four-rank TP4
cluster cannot rejoin one missing rank, so per-container Docker restart is
deliberately not used — every recovery is a `tp4ctl restart` (down + up,
launch order 3→2→1→0, waits for `/health` 200).

Triggers (each also requires no active tp4ctl/launcher, cooldown elapsed, no
pause flag):

1. A serving container is **positively observed** not Running on some rank
   (`exited`/`dead`/`restarting`) on two consecutive polls.
2. `/health` has failed continuously for `HEALTH_GRACE` (1500 s) — long enough
   to never interrupt a normal multi-minute weight load.

Ranks whose state cannot be queried (SSH unreachable) are counted separately
and are **never** a restart trigger: unknown state is not evidence of death,
and a truly dead TP4 worker rank hangs the collectives, so trigger 2 catches
real deaths without SSH. This distinction was added after the 2026-12-27
tailnet-ACL incident, in which a policy change broke node SSH, the watchdog
of that day read three healthy ranks as dead and tore down the running
cluster (see the fork's README Known issues and the site incident docs).

Before every restart it captures pre-restart evidence (`docker inspect` state
plus full container logs from all four ranks) into
`~/tp4-watchdog/crash-logs/<UTC-timestamp>/`, because the launcher's teardown
would otherwise purge the crashed container's logs.

Maintenance pause: `touch ~/tp4/.watchdog-pause` (remove to resume). While
paused the watchdog monitors and logs but never restarts.

Site values (`NODES`, `CONTAINER`, `API_PORT`, `SERVED_NAME`) are read from
`~/tp4/cluster.env`, which `scripts/deploy.sh` keeps current on the ranks.

Install on rank 0:

```sh
sudo install -m 755 scripts/node/watchdog/tp4-watchdog.sh ~/tp4-watchdog/tp4-watchdog.sh
sudo systemctl restart tp4-watchdog.service
```
