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
# Move: a first copy while fish runs (Qdrant's index left out), then fish stops (sync timer after any running sync,
# server, Qdrant), Qdrant's files are made Ken's (it runs as root in its container; chown runs inside its image),
# a final copy, checks (rsync checksum compare, SQLite quick_check, same item count as the stopped old copy), then
# ~/fish-data becomes a link to /mnt/work/fish-data (so gossip jobs and anything else using ~/fish-data keep
# working), fish.env points at the new path, Qdrant is recreated on it, fish starts, and a search and a sync run.
# From the moment fish stops until it is healthy on the new drive, ANY failure or interruption (a failed command,
# Ctrl-C, a closed terminal) runs the rollback: the link and fish.env are undone and fish starts on the old copy.
# The old copy is kept as ~/fish-data.old-bootdisk.
#
# Archive: ~/fish-data.old-bootdisk -> /mnt/backup/fish-data-bootdisk-<date>/fish-data.tar (a tar keeps Linux owners
# and permissions on the NTFS drive), compared file by file against the old copy (tar --compare), then the old copy
# is deleted. Nothing is deleted unless the compare passes and no process of Ken's has a file open in it.
# Prints status and counts only. Tested with stubs: deploy/cyberpower/test_move_data.sh.
set -euo pipefail
MODE=${1:-all}
# Overridable only for the stub test (test_move_data.sh); the defaults are cyberpower's real paths.
OLD=${FISH_MOVE_OLD:-$HOME/fish-data}
KEEP=$OLD.old-bootdisk
WORK=${FISH_MOVE_WORK:-/mnt/work}
NEW=$WORK/fish-data
BACKUP=${FISH_MOVE_BACKUP:-/mnt/backup}
ENV=${FISH_MOVE_ENV:-$HOME/.config/fish/fish.env}
WS=${FISH_MOVE_WS:-$HOME/ws/fish-deploy}
PY=${FISH_MOVE_PY:-$WS/.venv/bin/python}
QD=fish-qdrant
QIMG=qdrant/qdrant:v1.15.0
QURL=http://127.0.0.1:6333
U="systemctl --user"
TMPD=$(mktemp -d)
ARMED=0
say() { echo "[$(date +%H:%M:%S)] $*"; }
die() { say "STOPPED: $*"; exit 1; }

open_in() {  # Ken's processes with a file open under $1 (names only)
  local d=$1 p
  for p in /proc/[0-9]*; do
    if find "$p/fd" -maxdepth 1 -lname "$d/*" 2>/dev/null | grep -q .; then cat "$p/comm" 2>/dev/null || true; fi
  done | sort | uniq -c | tr '\n' ' '
}

# Files under $1 that aren't Ken's or that he can't read (an unreadable folder counts once; find can't look in it)
not_mine() { { find "$1" \( ! -user "$(id -u)" -o ! -readable \) -print 2>/dev/null || true; } | wc -l; }
not_mine_outside_qdrant() {
  { find "$1" -path "$1/qdrant" -prune -o \( ! -user "$(id -u)" -o ! -readable \) -print 2>/dev/null || true; } | wc -l
}
size_kb() { { du -sk "$1" 2>/dev/null || true; } | tail -1 | cut -f1; }

db_count() { "$PY" - "$1" <<'PY' || echo "error 0"
import sqlite3, sys
c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print(c.execute("pragma quick_check").fetchone()[0], c.execute("select count(*) from corpus_items").fetchone()[0])
PY
}

qdrant_points() {  # "collection=points ..." for each Qdrant collection
  local names n out=""
  names=$(curl -sf "$QURL/collections" | "$PY" -c 'import json,sys; print(" ".join(c["name"] for c in json.load(sys.stdin)["result"]["collections"]))') || { echo "(not readable)"; return 0; }
  for n in $names; do
    out+="$n=$(curl -sf "$QURL/collections/$n" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["result"].get("points_count"))' || echo '?') "
  done
  echo "${out:-none}"
}

qdrant_run() {  # recreate the Qdrant container on data dir $1 (same flags as fish setup)
  docker rm -f "$QD" >/dev/null 2>&1 || true
  docker run -d --name "$QD" --restart unless-stopped --ulimit nofile=65536:65536 \
    -p 127.0.0.1:6333:6333 -v "$1/qdrant:/qdrant/storage" "$QIMG" >/dev/null || return 1
  for _ in $(seq 1 60); do curl -sf -o /dev/null "$QURL/readyz" && return 0; sleep 2; done
  return 1
}

own_as_me() {  # make every file under $1 Ken's (Qdrant writes root-owned files); chown runs inside the Qdrant image
  docker run --rm --entrypoint chown -v "$1:/d" "$QIMG" -R "$(id -u):$(id -g)" /d
}

fish_stop() {  # called in an `||` test, where set -e is off, so every step checks itself
  $U stop fish-sync.timer || return 1
  for _ in $(seq 1 360); do [ "$($U show -p ActiveState --value fish-sync.service)" = activating ] || break; sleep 5; done
  [ "$($U show -p ActiveState --value fish-sync.service)" != activating ] || return 1
  $U stop fish-mcp.service || return 1
  docker stop "$QD" >/dev/null || return 1
}

fish_start() {  # data dir $1
  qdrant_run "$1" || return 1
  $U start fish-mcp.service || return 1
  for _ in $(seq 1 30); do curl -sf -o /dev/null http://127.0.0.1:8753/health && break; sleep 2; done
  curl -sf -o /dev/null http://127.0.0.1:8753/health || return 1
  $U start fish-sync.timer || return 1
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

on_exit() {  # runs on every exit; while armed (fish stopped, not yet healthy on the new drive) it rolls back
  local rc=$?
  set +e
  if [ "$ARMED" = 1 ]; then
    ARMED=0
    say "the move did not finish (exit $rc): putting fish back on the old copy"
    $U stop fish-sync.timer >/dev/null 2>&1; $U stop fish-mcp.service >/dev/null 2>&1; docker stop "$QD" >/dev/null 2>&1
    if [ -L "$OLD" ]; then rm -f -- "$OLD"; fi
    if [ ! -e "$OLD" ] && [ -d "$KEEP" ]; then mv -- "$KEEP" "$OLD"; fi
    if [ -f "$ENV.pre-move" ]; then cp -a "$ENV.pre-move" "$ENV"; fi
    if [ -d "$OLD" ] && [ ! -L "$OLD" ] && fish_start "$OLD"; then
      say "fish is running on the old copy again (~/fish-data on the boot drive); the partial copy is left at $NEW"
    else
      say "fish did NOT start on the old copy: look at it by hand (old data: $OLD or $KEEP; fish.env backup: $ENV.pre-move)"
    fi
    rc=1
  fi
  rm -rf -- "$TMPD"
  exit "$rc"
}
trap on_exit EXIT
trap 'say "interrupted"; exit 130' INT TERM HUP

do_move() {
  if [ -L "$OLD" ] && [ "$(readlink -f "$OLD")" = "$(readlink -f "$NEW")" ]; then say "move: already done (~/fish-data -> $NEW)"; return 0; fi
  [ -d "$OLD" ] && [ ! -L "$OLD" ] || die "$OLD is not a plain folder"
  [ ! -e "$KEEP" ] || die "$KEEP already exists"
  command -v rsync >/dev/null || die "rsync is not installed"
  findmnt -no FSTYPE "$WORK" | grep -qx ext4 || die "$WORK is not the mounted ext4 NVMe"
  ! pgrep -x restic >/dev/null || die "the nightly backup (restic) is running; run this again when it is done"
  docker info >/dev/null 2>&1 || die "docker is not usable by $(id -un)"
  docker image inspect "$QIMG" >/dev/null 2>&1 || die "Qdrant image $QIMG is not on this machine"
  if [ -e "$NEW" ]; then [ -w "$NEW" ] || die "$NEW exists but $(id -un) can't write it"
  else [ -w "$WORK" ] || die "$(id -un) can't create $NEW (once: sudo install -d -o $(id -un) -g $(id -gn) -m 700 $NEW)"; fi
  bad_q=$(not_mine "$OLD/qdrant"); bad_rest=$(not_mine_outside_qdrant "$OLD")
  say "files not $(id -un)'s or not readable: $bad_q under qdrant (made $(id -un)'s while fish is stopped), $bad_rest elsewhere"
  [ "$bad_rest" = 0 ] || die "$bad_rest files or folders outside qdrant aren't $(id -un)'s or can't be read; nothing changed"
  need=$(size_kb "$OLD"); free=$(df -k --output=avail "$WORK" | tail -1)
  [ -n "$need" ] || die "can't measure $OLD; nothing changed"
  say "old copy $((need / 1024 / 1024)) GB; NVMe free $((free / 1024 / 1024)) GB"
  [ "$free" -gt $((need * 13 / 10)) ] || die "not enough room on $WORK"
  [ ! -e "$NEW" ] || [ -z "$(ls -A "$NEW")" ] || say "note: $NEW already has files; the copy brings it in line with ~/fish-data"
  say "before (fish running): Qdrant $(qdrant_points)"
  cp -a "$ENV" "$ENV.pre-move"

  say "first copy (fish still running; Qdrant's index is copied while fish is stopped)"
  mkdir -p "$NEW"; chmod 700 "$NEW"
  rsync -aHAX --delete --exclude /qdrant/ "$OLD/" "$NEW/" || die "first copy failed; fish still running on the old copy"

  say "stopping fish (waits for a running sync to finish)"
  fish_stop || { $U start fish-sync.timer || true; die "a sync did not finish in 30 min, or fish would not stop; fish left as it was"; }
  ARMED=1   # from here until fish is healthy on the new drive, any failure rolls back (on_exit)
  T0=$(date +%s)
  procs=$(open_in "$OLD")
  [ -z "$procs" ] || die "files under ~/fish-data are still open: $procs"
  own_as_me "$OLD/qdrant" || die "could not make Qdrant's files $(id -un)'s"
  [ "$(not_mine "$OLD")" = 0 ] || die "some files under ~/fish-data are still not $(id -un)'s"
  read -r chk0 n0 < <(db_count "$OLD/fish.db"); say "old copy with fish stopped: fish.db $chk0, $n0 items"
  [ "$chk0" = ok ] || die "the old fish.db fails quick_check ($chk0); nothing moved"

  say "final copy"
  rsync -aHAX --delete "$OLD/" "$NEW/" || die "the final copy failed"
  rsync -aHAXn --checksum --delete --itemize-changes "$OLD/" "$NEW/" > "$TMPD/diff.txt" || die "the checksum compare failed"
  ndiff=$(wc -l < "$TMPD/diff.txt")
  read -r chk1 n1 < <(db_count "$NEW/fish.db")
  if [ "$ndiff" != 0 ] || [ "$chk1" != ok ] || [ "$n1" != "$n0" ]; then
    die "the new copy did not check out ($ndiff differences, e.g. $(head -2 "$TMPD/diff.txt" | tr '\n' ' '); quick_check $chk1; items $n1 vs $n0)"
  fi
  say "new copy checks out: same files (checksums), quick_check $chk1, $n1 items"

  say "switching"
  mv -- "$OLD" "$KEEP"
  ln -s "$NEW" "$OLD"
  set_env_paths "$NEW"
  fish_start "$NEW" || die "fish did not start on the new copy"
  ARMED=0   # fish is healthy on the new drive
  T1=$(date +%s)
  say "fish down for $(( (T1 - T0) / 60 )) min $(( (T1 - T0) % 60 )) s"

  say "checks on the new drive (fish runs from $NEW; the old copy is kept)"
  say "Qdrant $(qdrant_points)"
  (cd "$WS" && "$PY" - <<'PY'
import time
from fish.config import load_env, data_dir, db_path
load_env()
from fish.search import search_corpus
print("fish data dir:", data_dir(), "| db:", db_path())
t = time.time(); r = search_corpus("covid vaccines", limit=3)["results"]
print(f"search: {len(r)} results in {time.time() - t:.1f}s")
PY
  ) || say "the search check FAILED (fish runs from $NEW; look at it)"
  $U start fish-sync.service || true
  res=$($U show -p Result --value fish-sync.service)
  read -r chk2 n2 < <(db_count "$NEW/fish.db")
  say "sync: $res; fish.db $chk2, $n2 items (was $n0)"
  [ "$res" = success ] || die "the first sync on the new drive failed (fish-sync.service); fish runs from $NEW, old copy kept"
  say "old copy kept at $KEEP ($(du -sh "$KEEP" 2>/dev/null | cut -f1))"
}

do_archive() {
  [ -d "$KEEP" ] || { say "archive: no old copy at $KEEP (already deleted?)"; return 0; }
  [ -L "$OLD" ] && [ "$(readlink -f "$OLD")" = "$(readlink -f "$NEW")" ] || die "fish is not running from $NEW yet; archive waits for the move"
  if ! touch "$BACKUP/.fish-write-test" 2>/dev/null; then
    say "archive: $BACKUP is not writable yet (the backup install makes it writable); old copy kept"
    return 0
  fi
  rm -f -- "$BACKUP/.fish-write-test"
  ! pgrep -x restic >/dev/null || die "the nightly backup (restic) is running; run 'move-data.sh archive' when it is done"
  [ "$(not_mine "$KEEP")" = 0 ] || { own_as_me "$KEEP" && [ "$(not_mine "$KEEP")" = 0 ]; } \
    || die "some files in the old copy aren't $(id -un)'s; old copy kept"
  D=$BACKUP/fish-data-bootdisk-$(date +%Y%m%d)
  [ ! -e "$D/fish-data.tar" ] || die "$D/fish-data.tar already exists"
  mkdir -p "$D"
  need=$(size_kb "$KEEP"); free=$(df -k --output=avail "$BACKUP" | tail -1)
  [ "$free" -gt $((need * 11 / 10)) ] || die "not enough room on $BACKUP"
  say "archiving $((need / 1024 / 1024)) GB to $D/fish-data.tar"
  tar -cf "$D/fish-data.tar" -C "$(dirname "$KEEP")" "$(basename "$KEEP")" || die "writing the archive failed; old copy kept"
  sync
  say "comparing the archive with the old copy, file by file"
  tar --compare -f "$D/fish-data.tar" -C "$(dirname "$KEEP")" > "$TMPD/cmp.txt" 2>&1 \
    || die "the archive does not match the old copy ($(head -2 "$TMPD/cmp.txt" | tr '\n' ' ')); old copy kept"
  nf=$(find "$KEEP" | wc -l); na=$(tar -tf "$D/fish-data.tar" | wc -l)
  [ "$nf" = "$na" ] || die "archive lists $na entries, old copy has $nf; old copy kept"
  say "archive confirmed: $na entries, $(du -sh "$D/fish-data.tar" | cut -f1)"
  procs=$(open_in "$KEEP")
  [ -z "$procs" ] || die "files in the old copy are open: $procs; old copy kept"
  freed=$(du -sh "$KEEP" | cut -f1)
  case "$KEEP" in */fish-data.old-bootdisk) ;; *) die "unexpected old-copy path";; esac
  rm -rf -- "$KEEP" || die "deleting the old copy failed partway; the archive at $D has all of it"
  say "old copy deleted from the boot drive ($freed freed; boot drive free: $(df -h --output=avail "$(dirname "$KEEP")" | tail -1 | tr -d ' '))"
}

case "$MODE" in
  move) do_move ;;
  archive) do_archive ;;
  all) do_move; do_archive ;;
  *) die "usage: move-data.sh [move|archive]" ;;
esac
say "done"
