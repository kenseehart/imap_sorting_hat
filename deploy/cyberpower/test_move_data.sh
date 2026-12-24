#!/usr/bin/env bash
# Stub test for move-data.sh: runs it as a throwaway non-root user against throwaway folders, with stubs for
# systemctl, docker, rsync, curl, findmnt and ln, and a root-owned 700 qdrant folder like cyberpower's.
# Needs root (makes the user and the root-owned files) and python3. Run: sudo bash deploy/cyberpower/test_move_data.sh
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run as root"; exit 2; }
SCRIPT=$(readlink -f "$(dirname "$0")/move-data.sh")
TU=fishmovetest
id "$TU" >/dev/null 2>&1 || useradd -m "$TU"
echo "$TU ALL=(root) NOPASSWD: /usr/bin/chown, /bin/chown" > /etc/sudoers.d/fishmovetest
B=/tmp/fishmovetest-run
STUBS=$B/stubs
fails=0

stubs() {
  mkdir -p "$STUBS" "$B/fakefish/fish"
  cat > "$STUBS/systemctl" <<'EOF'
#!/usr/bin/env bash
# systemctl --user {start,stop,show -p X --value} UNIT ; state in $ST/unit.<name>
shift  # --user
cmd=$1; shift
case "$cmd" in
  stop) echo inactive > "$ST/unit.$1" ;;
  start)
    if [ "$1" = fish-mcp.service ]; then [ "$(cat "$ST/qdrant")" = up ] || exit 1; fi
    if [ "$1" = fish-sync.service ]; then echo success > "$ST/sync.result"; exit 0; fi
    echo active > "$ST/unit.$1" ;;
  show) prop=$2; unit=$4
    if [ "$prop" = Result ]; then cat "$ST/sync.result" 2>/dev/null || echo success; else cat "$ST/unit.$unit" 2>/dev/null || echo inactive; fi ;;
esac
EOF
  cat > "$STUBS/docker" <<'EOF'
#!/usr/bin/env bash
case "$1" in
  info|image) exit 0 ;;
  stop) echo down > "$ST/qdrant"; exit 0 ;;
  rm) exit 0 ;;
  run)
    vol=""; chown_mode=0; prev=""
    for a in "$@"; do [ "$prev" = -v ] && vol=$a; [ "$a" = chown ] && chown_mode=1; prev=$a; done
    src=${vol%%:*}
    if [ "$chown_mode" = 1 ]; then exec sudo -n chown -R "$(id -u):$(id -g)" "$src"; fi
    case "$src" in "$FISH_MOVE_WORK"*) [ "${FAIL_QDRANT_NEW:-0}" = 1 ] && exit 1;; esac
    echo up > "$ST/qdrant"; echo "$src" > "$ST/qdrant.path"; exit 0 ;;
esac
EOF
  cat > "$STUBS/rsync" <<'EOF'
#!/usr/bin/env bash
# rsync -aHAX[n] [--checksum] [--delete] [--exclude /qdrant/] [--itemize-changes] SRC/ DST/
dry=0; excl=0; args=()
for a in "$@"; do case "$a" in -aHAXn) dry=1;; --exclude) excl=1;; -*|/qdrant/) ;; *) args+=("$a");; esac; done
src=${args[0]%/}; dst=${args[1]%/}
if [ "$dry" = 1 ]; then
  diff -rq "$src" "$dst" 2>/dev/null | sed 's/^/>f+++++++++ /'
  for i in $(seq 1 "${FAKE_DIFFS:-0}"); do echo ">fc.t...... fake/diff$i"; done
  exit 0
fi
if [ "$excl" = 0 ]; then
  [ "${FAIL_RSYNC_FINAL:-0}" = 1 ] && { echo "rsync: simulated failure" >&2; exit 23; }
  [ "${SIGINT_FINAL:-0}" = 1 ] && { kill -INT "$PPID"; sleep 2; exit 0; }
fi
find "$dst" -mindepth 1 -maxdepth 1 ! -name qdrant -exec rm -rf {} +
[ "$excl" = 1 ] || rm -rf "$dst/qdrant"
for f in "$src"/* "$src"/.[!.]*; do
  [ -e "$f" ] || continue
  [ "$excl" = 1 ] && [ "$(basename "$f")" = qdrant ] && continue
  cp -a "$f" "$dst/" || exit 23
done
EOF
  cat > "$STUBS/curl" <<'EOF'
#!/usr/bin/env bash
url=${*: -1}
case "$url" in
  *8753/health) [ "$(cat "$ST/unit.fish-mcp.service" 2>/dev/null)" = active ] ;;
  *6333/readyz) [ "$(cat "$ST/qdrant")" = up ] ;;
  *6333/collections) [ "$(cat "$ST/qdrant")" = up ] && echo '{"result":{"collections":[{"name":"fish_q"}]}}' ;;
  *6333/collections/*) echo '{"result":{"points_count":3}}' ;;
  *) exit 1 ;;
esac
EOF
  printf '#!/usr/bin/env bash\necho ext4\n' > "$STUBS/findmnt"
  printf '#!/usr/bin/env bash\n[ "${FAIL_LN:-0}" = 1 ] && { echo "ln: simulated failure" >&2; exit 1; }\nexec /bin/ln "$@"\n' > "$STUBS/ln"
  chmod +x "$STUBS"/*
  : > "$B/fakefish/fish/__init__.py"
  printf 'import os\ndef load_env(): pass\ndef data_dir(): return os.environ["FISH_MOVE_WORK"] + "/fish-data"\ndef db_path(): return data_dir() + "/fish.db"\n' > "$B/fakefish/fish/config.py"
  printf 'def search_corpus(q, limit=3): return {"results": [1, 2, 3]}\n' > "$B/fakefish/fish/search.py"
}

setup_case() {  # fresh old copy with a fish.db (5 items) and a root-owned 700 qdrant folder
  rm -rf /tmp/fishmovetest-run/case
  local H=$B/case
  mkdir -p "$H/home/fish-data/qdrant/collections/c1" "$H/work" "$H/backup" "$H/state" "$H/conf"
  python3 -c "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); c.execute('create table corpus_items(id)'); c.executemany('insert into corpus_items values (?)', [(i,) for i in range(5)]); c.commit()" "$H/home/fish-data/fish.db"
  echo seg > "$H/home/fish-data/qdrant/collections/c1/seg"; echo meta > "$H/home/fish-data/qdrant/meta.json"
  printf 'FISH_DATA_DIR=%s\nFISH_DB_PATH=%s/fish.db\nOTHER=1\n' "$H/home/fish-data" "$H/home/fish-data" > "$H/conf/fish.env"
  echo active > "$H/state/unit.fish-mcp.service"; echo active > "$H/state/unit.fish-sync.timer"
  echo up > "$H/state/qdrant"; echo "$H/home/fish-data/qdrant" > "$H/state/qdrant.path"
  chown -R "$TU:$TU" "$H"
  chown -R root:root "$H/home/fish-data/qdrant"; chmod 700 "$H/home/fish-data/qdrant" "$H/home/fish-data/qdrant/collections"
}

run_case() {  # name, mode, extra env...
  local name=$1 mode=$2; shift 2
  local H=$B/case
  runuser -u "$TU" -- env PATH="$STUBS:/usr/bin:/bin" PYTHONPATH="$B/fakefish" ST="$H/state" \
    FISH_MOVE_OLD="$H/home/fish-data" FISH_MOVE_WORK="$H/work" FISH_MOVE_BACKUP="$H/backup" \
    FISH_MOVE_ENV="$H/conf/fish.env" FISH_MOVE_WS="$B" FISH_MOVE_PY=python3 "$@" \
    bash "$SCRIPT" "$mode" > "$B/out.$name" 2>&1 && echo 0 > "$B/rc.$name" || echo $? > "$B/rc.$name"
}

check() {  # name, description, condition (bash expression)
  if eval "$3"; then echo "  ok   $2"; else echo "  FAIL $2"; fails=$((fails + 1)); fi
}

rolled_back() {  # fish back on the old copy, nothing switched
  local H=$B/case
  [ -d "$H/home/fish-data" ] && [ ! -L "$H/home/fish-data" ] && [ ! -e "$H/home/fish-data.old-bootdisk" ] \
    && grep -q "^FISH_DATA_DIR=$H/home/fish-data$" "$H/conf/fish.env" \
    && [ "$(cat "$H/state/qdrant")" = up ] && [ "$(cat "$H/state/qdrant.path")" = "$H/home/fish-data/qdrant" ] \
    && [ "$(cat "$H/state/unit.fish-mcp.service")" = active ] && [ "$(cat "$H/state/unit.fish-sync.timer")" = active ] \
    && [ -f "$H/home/fish-data/fish.db" ]
}

stubs
H=$B/case

echo "1. final copy fails (fish stopped)"
setup_case; run_case finalfail move FAIL_RSYNC_FINAL=1
check finalfail "exits non-zero" '[ "$(cat $B/rc.finalfail)" != 0 ]'
check finalfail "fish back on the old copy, nothing switched" rolled_back
check finalfail "says it rolled back" 'grep -q "putting fish back on the old copy" $B/out.finalfail'

echo "2. more than five differences in the checksum compare"
setup_case; run_case manydiffs move FAKE_DIFFS=8
check manydiffs "exits non-zero" '[ "$(cat $B/rc.manydiffs)" != 0 ]'
check manydiffs "reports the count" 'grep -q "did not check out (8 differences" $B/out.manydiffs'
check manydiffs "fish back on the old copy" rolled_back

echo "3. failure between mv and fish_start (ln fails)"
setup_case; run_case lnfail move FAIL_LN=1
check lnfail "exits non-zero" '[ "$(cat $B/rc.lnfail)" != 0 ]'
check lnfail "old copy moved back, fish on it" rolled_back

echo "4. fish won't start on the new drive (after link + fish.env changed)"
setup_case; run_case newfail move FAIL_QDRANT_NEW=1
check newfail "exits non-zero" '[ "$(cat $B/rc.newfail)" != 0 ]'
check newfail "link and fish.env undone, fish on the old copy" rolled_back

echo "5. Ctrl-C during the final copy"
setup_case; run_case sigint move SIGINT_FINAL=1
check sigint "exits non-zero" '[ "$(cat $B/rc.sigint)" != 0 ]'
check sigint "fish back on the old copy" rolled_back

echo "6. unreadable root-owned folder outside qdrant (before anything stops)"
setup_case; mkdir -p "$H/home/fish-data/secret"; echo x > "$H/home/fish-data/secret/f"; chmod 700 "$H/home/fish-data/secret"
run_case unreadable move
check unreadable "exits non-zero" '[ "$(cat $B/rc.unreadable)" != 0 ]'
check unreadable "prints the count and why" 'grep -q "1 files or folders outside qdrant" $B/out.unreadable'
check unreadable "fish never stopped" '[ "$(cat $H/state/unit.fish-mcp.service)" = active ] && [ ! -e $H/home/fish-data.old-bootdisk ]'

echo "7. clean run, 8 TB not writable yet: moves, keeps the old copy"
setup_case; chmod 555 "$H/backup"; run_case nobackup all
check nobackup "exits 0" '[ "$(cat $B/rc.nobackup)" = 0 ]'
check nobackup "old copy kept" '[ -d $H/home/fish-data.old-bootdisk ]'
check nobackup "says backup not writable" 'grep -q "not writable yet" $B/out.nobackup'

echo "8. clean run through to the delete"
setup_case; run_case clean all
check clean "exits 0" '[ "$(cat $B/rc.clean)" = 0 ]'
check clean "~/fish-data links to the NVMe copy" '[ "$(readlink $H/home/fish-data)" = $H/work/fish-data ]'
check clean "fish.env points at the NVMe" 'grep -q "^FISH_DATA_DIR=$H/work/fish-data$" $H/conf/fish.env && grep -q "^FISH_DB_PATH=$H/work/fish-data/fish.db$" $H/conf/fish.env && grep -q "^OTHER=1$" $H/conf/fish.env'
check clean "Qdrant runs on the NVMe copy" '[ "$(cat $H/state/qdrant.path)" = $H/work/fish-data/qdrant ]'
check clean "new copy has the data (5 items, qdrant files)" '[ "$(python3 -c "import sqlite3;print(sqlite3.connect(\"$H/work/fish-data/fish.db\").execute(\"select count(*) from corpus_items\").fetchone()[0])")" = 5 ] && [ -f $H/work/fish-data/qdrant/collections/c1/seg ]'
check clean "archive on the 8 TB, old copy deleted" 'ls $H/backup/fish-data-bootdisk-*/fish-data.tar >/dev/null && [ ! -e $H/home/fish-data.old-bootdisk ]'
check clean "archive holds the old copy (qdrant included)" 'tar -tf $H/backup/fish-data-bootdisk-*/fish-data.tar | grep -q "fish-data.old-bootdisk/qdrant/collections/c1/seg"'
check clean "reports downtime, search and sync" 'grep -q "fish down for" $B/out.clean && grep -q "search: 3 results" $B/out.clean && grep -q "sync: success" $B/out.clean'

echo "9. running again after it's done changes nothing"
run_case again all
check again "exits 0, says already done" '[ "$(cat $B/rc.again)" = 0 ] && grep -q "move: already done" $B/out.again'

if [ "$fails" = 0 ]; then echo "ALL PASSED"; else echo "$fails FAILED (outputs in $B/out.*)"; fi
rm -f /etc/sudoers.d/fishmovetest
[ "$fails" = 0 ]
