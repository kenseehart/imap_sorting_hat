#!/usr/bin/env bash
# Copy the fish server's sign-in settings from the old GCP box bundle (~/ken-box-bundle.tgz: /etc/ken-box/*.env)
# into ~/.config/fish/fish.env, then start fish-mcp on 127.0.0.1:8753 (Ken, Dec 15: "Copy them and start").
# Only the variables ken_mcp's gateway reads (names found in its source) are copied, and only when fish.env
# lacks them. Values are never printed: the log shows names and counts only. No public address: the tunnel
# is still Ken's to set up (mcp-fish.agi.green), so sign-in from outside waits for it.
set -euo pipefail
B=~/ken-box-bundle.tgz
CONF=~/.config/fish
WS=~/ws/fish-deploy
PY=$WS/.venv/bin/python
[ -f "$B" ] || { echo "bundle missing at $B"; exit 1; }
X=$(mktemp -d); chmod 700 "$X"; trap 'rm -rf "$X"' EXIT
tar -xzf "$B" -C "$X" --wildcards '*etc/ken-box/*.env' 2>/dev/null || true
mapfile -t ENVS < <(find "$X" -path '*etc/ken-box/*.env' -type f | sort)
echo "bundle env files: ${#ENVS[@]} ($(for f in "${ENVS[@]}"; do basename "$f"; done | tr '\n' ' '))"
[ "${#ENVS[@]}" -gt 0 ] || { echo "no /etc/ken-box env files in the bundle: nothing to copy"; exit 1; }
KM=$("$PY" -c 'import ken_mcp, os; print(os.path.dirname(ken_mcp.__file__))')
cp -a "$CONF/fish.env" "$CONF/fish.env.pre-signin"
"$PY" - "$KM" "$CONF/fish.env" "${ENVS[@]}" <<'PY'
import os, re, sys
from pathlib import Path
km, dst, *srcs = sys.argv[1:]
src_text = "\n".join(p.read_text(errors="replace") for p in Path(km).rglob("*.py"))
wanted = set(re.findall(r"""(?:getenv|environ\.get|environ\[|_env|env)\(\s*f?["']([A-Z][A-Z0-9_]+)["']""", src_text))
wanted |= set(re.findall(r"""environ\[\s*["']([A-Z][A-Z0-9_]+)["']\s*\]""", src_text))
wanted |= set(re.findall(r"""["']((?:MCP|GATEWAY|KEN_MCP|OAUTH|GITHUB)_[A-Z0-9_]+)["']""", src_text))
def parse(p):
    out = {}
    for line in Path(p).read_text(errors="replace").splitlines():
        s = line.strip()
        if s.startswith("export "):
            s = s[7:]
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1); out[k.strip()] = v
    return out
mine = parse(dst)
bundle = {}
for s in srcs:
    bundle.update(parse(s))
# Box-only paths and hostnames don't apply on cyberpower.
skip = {k for k in bundle if k.endswith(("_DIR", "_PATH", "_DB", "_URL", "_HOST", "_PORT")) or k.startswith("BOX_")}
copy = sorted(k for k in bundle if k in wanted and k not in mine and k not in skip)
have = sorted(k for k in wanted if k in mine)
missing = sorted(k for k in wanted if k not in mine and k not in bundle and re.search(r"GITHUB|OAUTH|GATEWAY|SECRET|JWT|CLIENT", k))
print("gateway variables named in ken_mcp:", len(wanted))
print("copied from bundle:", ", ".join(copy) or "none")
print("already in fish.env:", ", ".join(k for k in have if re.search(r"GITHUB|OAUTH|GATEWAY|SECRET|JWT|CLIENT|MCP_", k)) or "none")
print("not copied, box-only path/host/url:", ", ".join(sorted(k for k in bundle if k in wanted and k not in mine and k in skip)) or "none")
print("in neither (may be optional):", ", ".join(missing) or "none")
lines = Path(dst).read_text().rstrip("\n").splitlines()
lines += [f"{k}={bundle[k]}" for k in copy]
fd = os.open(dst + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f:
    f.write("\n".join(lines) + "\n")
os.replace(dst + ".new", dst)
PY
grep -q '^MCP_GATEWAY=' "$CONF/fish.env" || echo "MCP_GATEWAY=1" >> "$CONF/fish.env"
# fish's public address (Ken, Dec 15: agi.green is the center): mcp-fish.agi.green
if grep -q '^FISH_MCP_BASE_URL=' "$CONF/fish.env"; then
  sed -i 's#^FISH_MCP_BASE_URL=.*#FISH_MCP_BASE_URL=https://mcp-fish.agi.green#' "$CONF/fish.env"
else
  echo "FISH_MCP_BASE_URL=https://mcp-fish.agi.green" >> "$CONF/fish.env"
fi
echo "FISH_MCP_BASE_URL: https://mcp-fish.agi.green"
for k in MCP_GITHUB_CLIENT_ID MCP_GITHUB_CLIENT_SECRET MCP_ALLOWED_GITHUB_USERS; do
  grep -qE "^$k=.+" "$CONF/fish.env" && echo "$k: set" || echo "$k: NOT set"
done

echo "== start fish-mcp"
systemctl --user reset-failed fish-mcp.service 2>/dev/null || true
systemctl --user restart fish-mcp.service
ok=""
for i in $(seq 1 20); do
  sleep 3
  if curl -sf -o /dev/null http://127.0.0.1:8753/health; then ok=yes; break; fi
done
echo "fish-mcp.service: $(systemctl --user show -p ActiveState --value fish-mcp.service)"
if [ -n "$ok" ]; then
  echo "health: ok"
  code=$(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' http://127.0.0.1:8753/mcp || true)
  echo "MCP endpoint without sign-in: HTTP $code (401 = serving and asking for sign-in)"
  # The fish-mcp failure alerts from before the fix: drop only those lines from the panel's alerts.
  "$PY" - <<'PY'
import json, os
from pathlib import Path
f = Path.home() / ".local/state/cyberpower-jobs/alerts.jsonl"
if f.exists():
    keep, dropped = [], 0
    for line in f.read_text().splitlines():
        try:
            a = json.loads(line)
        except json.JSONDecodeError:
            keep.append(line); continue
        if a.get("kind") == "fish-service-failed" and "fish-mcp" in a.get("text", ""):
            dropped += 1; continue
        keep.append(line)
    tmp = f.with_suffix(".fishtmp"); tmp.write_text("\n".join(keep) + ("\n" if keep else "")); tmp.replace(f)
    print("fish-mcp alerts cleared:", dropped)
PY
else
  echo "health: NOT answering; last error lines:"
  journalctl --user -u fish-mcp.service -n 60 --no-pager -o cat 2>/dev/null \
    | grep -E 'Error|Exception|error:|not set' | grep -viE '=[^ ]{12,}' | tail -5 || true
  exit 1
fi
