#!/usr/bin/env bash
# Grades a picture with an installed Crispen: packaging/try.sh [FOLDER WITH PROGRAMS]
set -euo pipefail
programs=${1:-/usr/bin}
work=$(mktemp -d)
server=
trap '[[ -z $server ]] || kill "$server" 2>/dev/null; rm -rf "$work"' EXIT

"$programs/crispen" --version
"$programs/crispen-rpc" --version
"$programs/crispen-models" --help >/dev/null

# A gray picture, 64 pixels wide.
python3 - "$work/gray.png" <<'PY'
import struct, sys, zlib
side = 64
rows = b"".join(b"\0" + bytes([100] * 3 * side) for _ in range(side))
part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
head = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
open(sys.argv[1], "wb").write(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", head) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b""))
PY

"$programs/crispen-rpc" serve --port 0 >"$work/address" &
server=$!
for _ in {1..100}; do
    [[ -s $work/address ]] && break
    sleep 0.2
done
port=$(grep -oE '[0-9]+(/.*)?$' "$work/address" | head -1 | grep -oE '^[0-9]+')
call() { "$programs/crispen-rpc" call "$1" "$2" --port "$port"; }
clip=$(call import_media "{\"path\": \"$work/gray.png\"}" | python3 -c 'import json, sys; print(json.load(sys.stdin)["clip"])')
red() { call sample_color "{\"clip\": $clip, \"frame\": 0, \"x\": 0.5, \"y\": 0.5}" | tee "$work/color" >&2; }
red
cp "$work/color" "$work/before"
call adjust_node "{\"clip\": $clip, \"node\": 1, \"params\": {\"primaries\": {\"contrast\": 1.5}}}" >/dev/null
red
if cmp -s "$work/before" "$work/color"; then
    echo "the grade changed nothing" >&2
    exit 1
fi
echo "Crispen works"
