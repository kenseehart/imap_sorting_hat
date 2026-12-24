#!/usr/bin/env bash
# Move fish's data on cyberpower from the boot SSD (~/fish-data) to the 1 TB NVMe (/mnt/work/fish-data), then,
# once the 8 TB backup drive is writable, archive the old copy there, check the archive and delete the old copy.
# Ken, Dec 23: "Yes" (move to the NVMe); "first copy to the backup drive ... when the backup is confirmed, go
# ahead and delete it."
#
#   bash move-data.sh          # move (if not done yet), then archive + delete the old copy (if /mnt/backup is writable)
#   bash move-data.sh move     # only the move
#   bash move-data.sh archive  # only archive + delete the old copy
#
# Move: a first copy while fish runs, then fish stops (sync timer, server, Qdrant), a final copy, checks (rsync
# checksum compare, SQLite quick_check, same row count), then ~/fish-data becomes a link to /mnt/work/fish-data
# (so gossip jobs and anything else using ~/fish-data keep working), fish.env points at the new path, Qdrant is
# recreated on it, fish starts, and a sync and a search are run. Any failed check before the switch restarts fish
# on the old copy; any failed check after it switches back. The old copy is kept as ~/fish-data.old-bootdisk.
#
# Archive: ~/fish-data.old-bootdisk -> /mnt/backup/fish-data-bootdisk-<date>/fish-data.tar (a tar keeps Linux owners
# and permissions on the NTFS drive), compared file by file against the old copy (tar --compare), then the old copy
# is deleted. Nothing is deleted unless the compare passes and no process has a file open in the old copy.
# Qdrant runs as root in its container, so its files may be root's: while fish is stopped they are made Ken's
# (chown run inside the Qdrant image) so rsync, tar and rm work as Ken. open_in sees only Ken's processes;
# the only root process using the data is the Qdrant container, which is stopped by then.
# Prints status and counts only.
set -euo pipefail
MODE=${1:-all}
OLD=$HOME/fish-data
KEEP=$HOME/fish-data.old-bootdisk
NEW=/mnt/work/fish-data
ENV=$HOME/.config/fish/fish.env
WS=$HOME/ws/fish-deploy
PY=$WS/.venv/bin/python
QD=fish-qdrant
QIMG=qdrant/qdrant:v1.15.0
U="systemctl --user"
say() { echo "[$(date +%H:%M:%S)] $*"; }
die() { say "STOPPED: $*"; exit 1; }

open_in() {  # processes with a file open under $1 (names only)
  local d=$1 p
  for p in /proc/[0-9]*; do
    if find "$p/fd" -maxdepth 1 -lname "$d/*" 2>/dev/null | grep -q .; then cat "$p/comm" 2>/dev/null; fi
  done | sort | uniq -c | tr '\n' ' '
}

db_count() { "$PY" - "$1" <<'PY'
import sqlite3, sys
c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print(c.execute("pragma quick_check").fetchone()[0], c.execute("select count(*) from corpus_items").fetchone()[0])
PY
}

qdrant_points() {  # "collection=points" for each Qdrant collection
  "$PY" - <<'PY'
import json, urllib.request
base = "http://127.0.0.1:6333/collections"
for c in sorted(x["name"] for x in json.load(urllib.request.urlopen(base))["result"]["collections"]):
    print(c + "=" + str(json.load(urllib.request.urlopen(base + "/" + c))["result"].get("points_count")))
PY
}

qdrant_run() {  # recreate the Qdrant container on data dir $1 (same flags as fish setup)
  docker rm -f "$QD" >/dev/null 2>&1 || true
  docker run -d --name "$QD" --restart unless-stopped --ulimit nofile=65536:65536 \
    -p 127.0.0.1:6333:6333 -v "$1/qdrant:/qdrant/storage" "$QIMG" >/dev/null
  for _ in $(seq 1 60); do curl -sf -o /dev/null http://127.0.0.1:6333/readyz && return 0; sleep 2; done
  return 1
}

own_as_me() {  # make every file under $1 Ken's (Qdrant runs as root in its container and writes root-owned files)
  docker run --rm --entrypoint chown -v "$1:/d" "$QIMG" -R "$(id -u):$(id -g)" /d
}

not_mine() { find "$1" \( ! -user "$(id -u)" -o ! -readable \) -print 2>/dev/null | wc -l; }

fish_stop() {
  $U stop fish-sync.timer
  for _ in $(seq 1 360); do [ "$($U show -p ActiveState --value fish-sync.service)" = activating ] || break; sleep 5; done
  [ "$($U show -p ActiveState --value fish-sync.service)" != activating ] || return 1
  $U stop fish-mcp.service
  docker stop "$QD" >/dev/null
}

fish_start() {  # data dir $1
  qdrant_run "$1" || return 1
  $U start fish-mcp.service
  for _ in $(seq 1 30); do curl -sf -o /dev/null http://127.0.0.1:8753/health && break; sleep 2; done
  curl -sf -o /dev/null http://127.0.0.1:8753/health || return 1
  $U start fish-sync.timer
}

set_env_paths() {  # point FISH_DATA_DIR / FISH_DB_PATH at $1
  "$PY" - "$ENV" "$1" <<'PY'
import os, sys
path, d = sys.argv[1], sys.argv[2]
want = {"FISH_DATA_DIR": d, "FISH_DB_PATH": f"{d}/fish.db"}
out, seen = [], set()
for line in open(path).read().splitlines():
    k = line.split("=", 1)[0]
    if k in want:
        out.append(f"{k}={want[k]}"); seen.add(k)
    else:
        out.append(line)
out += [f"{k}={v}" for k, v in want.items() if k not in seen]
fd = os.open(path + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f:
    f.write("\n".join(out) + "\n")
os.replace(path + ".new", path)
PY
}

do_move() {
  command -v rsync >/dev/null || die "rsync is not installed"
  if [ -L "$OLD" ] && [ "$(readlink -f "$OLD")" = "$NEW" ]; then say "move: already done (~/fish-data -> $NEW)"; return 0; fi
  [ -d "$OLD" ] && [ ! -L "$OLD" ] || die "~/fish-data is not a plain folder"
  [ ! -e "$KEEP" ] || die "$KEEP already exists"
  findmnt -no FSTYPE /mnt/work | grep -qx ext4 || die "/mnt/work is not the mounted ext4 NVMe"
  ! pgrep -x restic >/dev/null || die "the nightly backup (restic) is running; run this again when it is done"
  docker info >/dev/null 2>&1 || die "docker is not usable by $(id -un)"
  docker image inspect "$QIMG" >/dev/null 2>&1 || die "Qdrant image $QIMG is not on this machine"
  if [ -e "$NEW" ]; then [ -w "$NEW" ] || die "$NEW exists but $(id -un) can't write it"
  else [ -w /mnt/work ] || die "$(id -un) can't create $NEW (once: sudo install -d -o $(id -un) -g $(id -gn) -m 700 $NEW)"; fi
  bad_q=$(not_mine "$OLD/qdrant"); bad_rest=$(find "$OLD" -path "$OLD/qdrant" -prune -o \( ! -user "$(id -u)" -o ! -readable \) -print 2>/dev/null | wc -l)
  say "files not owned or not readable by $(id -un): $bad_q under qdrant (made $(id -un)'s while fish is stopped), $bad_rest elsewhere"
  [ "$bad_rest" = 0 ] || die "$bad_rest files outside qdrant aren't $(id -un)'s; nothing changed"
  need=$(du -sk "$OLD" 2>/dev/null | cut -f1); free=$(df -k --output=avail /mnt/work | tail -1)
  say "old copy $((need / 1024 / 1024)) GB; NVMe free $((free / 1024 / 1024)) GB"
  [ "$free" -gt $((need * 13 / 10)) ] || die "not enough room on /mnt/work"
  [ ! -e "$NEW" ] || [ -z "$(ls -A "$NEW")" ] || say "note: $NEW already has files; the copy brings it in line with ~/fish-data"
  say "before (fish running): Qdrant $(qdrant_points | tr '\n' ' ')"
  cp -a "$ENV" "$ENV.pre-move"

  say "first copy (fish still running; Qdrant's index is copied while fish is stopped)"
  mkdir -p "$NEW"; chmod 700 "$NEW"
  rsync -aHAX --delete --exclude /qdrant/ "$OLD/" "$NEW/"

  say "stopping fish (waits for a running sync to finish)"
  fish_stop || { $U start fish-sync.timer; die "a sync did not finish in 30 min; nothing changed"; }
  T0=$(date +%s)
  procs=$(open_in "$OLD")
  if [ -n "$procs" ]; then fish_start "$OLD" || true; die "files under ~/fish-data are still open: $procs; fish restarted on the old copy"; fi
  if ! own_as_me "$OLD/qdrant" || [ "$(not_mine "$OLD")" != 0 ]; then
    fish_start "$OLD" || true; die "could not make Qdrant's files $(id -un)'s; fish restarted on the old copy"
  fi
  read -r chk0 n0 < <(db_count "$OLD/fish.db"); say "old copy with fish stopped: fish.db $chk0, $n0 items"
  [ "$chk0" = ok ] || { fish_start "$OLD" || true; die "the old fish.db fails quick_check ($chk0); nothing moved, fish restarted"; }

  say "final copy"
  rsync -aHAX --delete "$OLD/" "$NEW/"
  diff=$(rsync -aHAXn --checksum --delete --itemize-changes "$OLD/" "$NEW/" | head -5)
  read -r chk1 n1 < <(db_count "$NEW/fish.db")
  if [ -n "$diff" ] || [ "$chk1" != ok ] || [ "$n1" != "$n0" ]; then
    fish_start "$OLD" || true
    die "the new copy did not check out (differences: ${diff:-none}; quick_check $chk1; items $n1 vs $n0); fish restarted on the old copy"
  fi
  say "new copy checks out: same files (checksums), quick_check $chk1, $n1 items"

  say "switching"
  mv "$OLD" "$KEEP"
  ln -s "$NEW" "$OLD"
  set_env_paths "$NEW"
  if ! fish_start "$NEW"; then
    say "fish did not start on the new copy: switching back"
    $U stop fish-mcp.service || true; docker stop "$QD" >/dev/null 2>&1 || true
    rm "$OLD"; mv "$KEEP" "$OLD"; cp -a "$ENV.pre-move" "$ENV"
    fish_start "$OLD" || say "fish did not start on the old copy either: look at it by hand"
    die "back on the boot drive; the new copy is left at $NEW"
  fi
  T1=$(date +%s)
  say "fish down for $(( (T1 - T0) / 60 )) min $(( (T1 - T0) % 60 )) s"

  say "checks on the new drive"
  say "Qdrant $(qdrant_points | tr '\n' ' ')"
  (cd "$WS" && "$PY" - <<'PY'
import time
from fish.config import load_env, data_dir, db_path
load_env()
from fish.search import search_corpus
print("fish data dir:", data_dir(), "| db:", db_path())
t = time.time(); r = search_corpus("covid vaccines", limit=3)["results"]
print(f"search: {len(r)} results in {time.time() - t:.1f}s")
PY
  )
  $U start fish-sync.service
  res=$($U show -p Result --value fish-sync.service)
  read -r chk2 n2 < <(db_count "$NEW/fish.db")
  say "sync: $res; fish.db $chk2, $n2 items (was $n0)"
  [ "$res" = success ] || die "the first sync on the new drive failed (fish-sync.service); fish runs from $NEW, old copy kept"
  say "old copy kept at $KEEP ($(du -sh "$KEEP" | cut -f1))"
}

do_archive() {
  [ -d "$KEEP" ] || { say "archive: no old copy at $KEEP (already deleted?)"; return 0; }
  [ -L "$OLD" ] && [ "$(readlink -f "$OLD")" = "$NEW" ] || die "fish is not running from $NEW yet; archive waits for the move"
  if ! touch /mnt/backup/.fish-write-test 2>/dev/null; then
    say "archive: /mnt/backup is not writable yet (the backup install makes it writable); old copy kept"
    return 0
  fi
  rm -f /mnt/backup/.fish-write-test
  ! pgrep -x restic >/dev/null || die "the nightly backup (restic) is running; run 'move-data.sh archive' when it is done"
  [ "$(not_mine "$KEEP")" = 0 ] || { own_as_me "$KEEP" && [ "$(not_mine "$KEEP")" = 0 ]; } || die "some files in the old copy aren't $(id -un)'s; old copy kept"
  D=/mnt/backup/fish-data-bootdisk-$(date +%Y%m%d)
  [ ! -e "$D/fish-data.tar" ] || die "$D/fish-data.tar already exists"
  mkdir -p "$D"
  need=$(du -sk "$KEEP" | cut -f1); free=$(df -k --output=avail /mnt/backup | tail -1)
  [ "$free" -gt $((need * 11 / 10)) ] || die "not enough room on /mnt/backup"
  say "archiving $((need / 1024 / 1024)) GB to $D/fish-data.tar"
  tar -cf "$D/fish-data.tar" -C "$HOME" fish-data.old-bootdisk
  sync
  say "comparing the archive with the old copy, file by file"
  if ! tar --compare -f "$D/fish-data.tar" -C "$HOME" >/dev/null; then die "the archive does not match the old copy; old copy kept"; fi
  nf=$(find "$KEEP" | wc -l); na=$(tar -tf "$D/fish-data.tar" | wc -l)
  [ "$nf" = "$na" ] || die "archive lists $na entries, old copy has $nf; old copy kept"
  say "archive confirmed: $na entries, $(du -sh "$D/fish-data.tar" | cut -f1)"
  procs=$(open_in "$KEEP")
  [ -z "$procs" ] || die "files in the old copy are open: $procs; old copy kept"
  freed=$(du -sh "$KEEP" | cut -f1)
  [ "$KEEP" = "$HOME/fish-data.old-bootdisk" ] && [ -n "$HOME" ] || die "unexpected old-copy path"
  rm -rf -- "$HOME/fish-data.old-bootdisk"
  say "old copy deleted from the boot drive ($freed freed; boot drive free: $(df -h --output=avail / | tail -1 | tr -d ' '))"
}

case "$MODE" in
  move) do_move ;;
  archive) do_archive ;;
  all) do_move; do_archive ;;
  *) die "usage: move-data.sh [move|archive]" ;;
esac
say "done"
