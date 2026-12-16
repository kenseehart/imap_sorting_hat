#!/usr/bin/env bash
# Install fish on cyberpower as Ken's user services (Ken, Dec 15: "Yes, start it"):
#   fish-sync.timer  -> fish-sync.service: IMAP sync of all accounts + embedding of new mail with
#                       Qwen3-Embedding-0.6B via DeepInfra (Ken, Dec 15: "Use DeepInfra"), every 15 minutes
#                       after the last run ends
#   fish-mcp.service -> the MCP server on 127.0.0.1:8753 (public address: needs the tunnel and sign-in secrets)
# No sudo; units go in ~/.config/systemd/user. Run from the queue (a job calls this script) or by hand:
#   bash deploy/cyberpower/install.sh [git ref, default origin/main]
# No hidden fallbacks: if DeepInfra (or IMAP) fails, the sync run fails, never switches to local embedding,
# and fish-alert@ puts a red alert on the queue panel (alerts.jsonl).
set -euo pipefail
REF=${1:-origin/main}
REPO=~/ws/imap_sorting_hat
WS=~/ws/fish-deploy
CONF=~/.config/fish
UNITS=~/.config/systemd/user
UV=~/.local/bin/uv

echo "== 1. code ($REF)"
git -C "$REPO" fetch -q origin main
git -C "$WS" checkout -q --detach "$REF"
cd "$WS"
echo "fish code: $(git log --oneline -1)"
VIRTUAL_ENV=$PWD/.venv "$UV" pip install -q --no-sources -e .
PY=$PWD/.venv/bin/python
"$PY" -c 'import ken_mcp' 2>/dev/null && echo "ken_mcp: importable" || echo "ken_mcp: NOT importable (server will not start)"

echo "== 2. tests"
"$PY" -m pytest -q tests 2>&1 | tail -3

echo "== 3. new mail and queries embed via DeepInfra"
[ -f "$CONF/fish.env" ] || { echo "no $CONF/fish.env"; exit 1; }
"$PY" - "$CONF/fish.env" <<'PY'
import os, sys
path = sys.argv[1]
lines = open(path).read().splitlines()
out, seen = [], False
for line in lines:
    if line.startswith("FISH_EMBED_BACKEND="):
        out.append("FISH_EMBED_BACKEND=deepinfra"); seen = True
    else:
        out.append(line)
if not seen:
    out.append("FISH_EMBED_BACKEND=deepinfra")
fd = os.open(path + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f:
    f.write("\n".join(out) + "\n")
os.replace(path + ".new", path)
PY
"$PY" - <<'PY'
from fish.config import load_env, embed_backend, embedding_model
load_env()
from fish.embed import embed_query
assert embed_backend() == "deepinfra", embed_backend()
v = embed_query("test")
print("backend:", embed_backend(), embedding_model(), "- test query embedded,", len(v), "dims")
PY

echo "== 4. keyword index (BM25; kept up to date by sync once built)"
"$PY" -m fish fts-reindex --no-progress 2>&1 | tail -3

echo "== 5. user services"
mkdir -p "$UNITS"
cat > "$UNITS/fish-alert@.service" <<UNIT
# A failed fish unit becomes a red alert on the queue panel (imap_sorting_hat deploy/cyberpower/install.sh)
[Unit]
Description=Alert the queue panel that %i failed

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 -c 'import json, sys, time, pathlib; d = pathlib.Path.home() / ".local/state/cyberpower-jobs"; d.mkdir(parents=True, exist_ok=True); open(d / "alerts.jsonl", "a").write(json.dumps({"at": time.time(), "lane": "fish", "kind": "fish-service-failed", "text": sys.argv[1] + " failed: see journalctl --user -u " + sys.argv[1]}) + chr(10))' %i
UNIT
cat > "$UNITS/fish-sync.service" <<UNIT
# fish: IMAP sync of all accounts + embedding of new mail via DeepInfra (imap_sorting_hat deploy/cyberpower/install.sh)
[Unit]
Description=Fish mail sync and embedding
After=network-online.target
OnFailure=fish-alert@%n.service

[Service]
Type=oneshot
WorkingDirectory=$WS
EnvironmentFile=$CONF/fish.env
Environment=PYTHONUNBUFFERED=1
Nice=5
ExecStart=$PY -m fish sync --no-progress
UNIT
cat > "$UNITS/fish-sync.timer" <<UNIT
# Next sync 15 minutes after the last one ends (imap_sorting_hat deploy/cyberpower/install.sh)
[Unit]
Description=Fish mail sync every 15 minutes

[Timer]
OnBootSec=2min
OnUnitInactiveSec=15min
Persistent=true

[Install]
WantedBy=timers.target
UNIT
cat > "$UNITS/fish-mcp.service" <<UNIT
# fish MCP server (public address mcp-fish.agi.green via the tunnel), local only until the tunnel is set up (imap_sorting_hat deploy/cyberpower/install.sh)
[Unit]
Description=Fish MCP server (127.0.0.1:8753)
After=network-online.target
OnFailure=fish-alert@%n.service
StartLimitIntervalSec=10min
StartLimitBurst=3

[Service]
WorkingDirectory=$WS
EnvironmentFile=$CONF/fish.env
Environment=FISH_MCP_HOST=127.0.0.1
Environment=FISH_MCP_PORT=8753
Environment=PYTHONUNBUFFERED=1
ExecStart=$PY -m fish.http_server
Restart=on-failure
RestartSec=30

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable -q --now fish-sync.timer
systemctl --user start --no-block fish-sync.service
systemctl --user enable -q fish-mcp.service
systemctl --user restart fish-mcp.service
sleep 20
echo "fish-sync.timer: $(systemctl --user is-active fish-sync.timer)"
echo "fish-sync.service: $(systemctl --user show -p ActiveState --value fish-sync.service)"
state=$(systemctl --user show -p ActiveState --value fish-mcp.service)
echo "fish-mcp.service: $state"
if curl -sf -o /dev/null http://127.0.0.1:8753/health; then
  echo "fish-mcp health: ok"
else
  echo "fish-mcp health: NOT answering; last error lines:"
  journalctl --user -u fish-mcp.service -n 40 --no-pager -o cat 2>/dev/null \
    | grep -E 'Error|Exception|error:' | grep -viE 'key|token|secret|password' | tail -5
fi
echo "== done"
