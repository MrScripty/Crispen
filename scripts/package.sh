#!/usr/bin/env bash
# Builds Crispen for others to install: an archive and a Debian package, with checksums.
set -euo pipefail
umask 022
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "packages are made for Linux on x86_64 only" >&2
    exit 2
fi
for tool in cargo rustc python3 objdump dpkg-deb; do
    command -v "$tool" >/dev/null || {
        echo "$tool is needed" >&2
        exit 2
    }
done

out=$PWD/target/package
version=$(cargo metadata --locked --no-deps --format-version 1 | python3 -c '
import json, sys
packages = json.load(sys.stdin)["packages"]
print(next(p["version"] for p in packages if p["name"] == "crispen-ui"))')
name=crispen-$version-linux-x86_64
tree=$out/$name
# Files carry the time of the commit.
SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}
export SOURCE_DATE_EPOCH

# Programs name their source files in error messages. Those need no folders of this computer.
# This variable allows spaces in them.
folders=(
    "--remap-path-prefix=$PWD=/crispen"
    "--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
    "--remap-path-prefix=$(rustc --print sysroot)=/rust"
)
CARGO_ENCODED_RUSTFLAGS=$(IFS=$'\x1f' && echo "${folders[*]}") CARGO_PROFILE_RELEASE_STRIP=debuginfo \
    cargo build --release --locked --target-dir "$out/build" -p crispen-ui -p crispen-rpc

rm -rf "$tree" "$out/deb"
install -D -t "$tree/bin" "$out/build/release/"{crispen,crispen-rpc}
install -D scripts/models.sh "$tree/bin/crispen-models"
install -D -m 644 packaging/crispen.desktop "$tree/share/applications/crispen.desktop"
install -D -m 644 crates/crispen-ui/assets/icon.png \
    "$tree/share/icons/hicolor/512x512/apps/crispen.png"
install -D -m 644 -t "$tree/share/doc/crispen" README.md CHANGELOG.md docs/agents.md
{ printf 'Crispen\nCopyright 2026 Jeremy Bayley (a.k.a. Puma)\n\n'; cat LICENSE; } >"$tree/share/doc/crispen/copyright"
install -D -m 644 crates/crispen/assets/UbuntuSans-LICENSE.txt \
    "$tree/share/doc/crispen/UbuntuSans-LICENSE.txt"
python3 scripts/licenses.py x86_64-unknown-linux-gnu >"$tree/share/doc/crispen/packages.txt"

if grep -qF -e "$HOME/" -e "$PWD" "$tree"/bin/*; then
    echo "the programs contain the path of a private folder" >&2
    exit 1
fi

archive=$name.tar.gz
tar --create --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
    --directory "$out" "$name" | gzip --no-name -9 >"$out/$archive"

# The oldest C library that has all that the programs use.
libc=$(objdump -T "$tree"/bin/crispen{,-rpc} | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)
package=crispen_${version}_amd64.deb
mkdir -p "$out/deb/DEBIAN" "$out/deb/usr"
cp -r "$tree/." "$out/deb/usr/"
cat >"$out/deb/DEBIAN/control" <<TEXT
Package: crispen
Version: $version
Architecture: amd64
Maintainer: The Crispen authors <https://github.com/MrScripty/Crispen/issues>
Installed-Size: $(du -sk "$out/deb/usr" | cut -f1)
Depends: libc6 (>= ${libc#GLIBC_}), libgcc-s1, libvulkan1, libwayland-client0, libwayland-egl1, libx11-6, libx11-xcb1, libxcursor1, libxi6, libxkbcommon0, libxkbcommon-x11-0
Recommends: ffmpeg, curl
Suggests: blender
Section: video
Priority: optional
Homepage: https://github.com/MrScripty/Crispen
Description: color grading for film, pictures and 3D scenes
 Primaries, curves, qualifiers, windows, object masks, tracking and scopes in a
 node graph, in a window or without one. The program crispen-rpc offers all
 tools to other programs and agents. crispen-models downloads the networks that
 select objects, judge depth and remove noise.
TEXT
dpkg-deb --root-owner-group -Zxz --build "$out/deb" "$out/$package" >/dev/null

(cd "$out" && sha256sum "$archive" "$package" >SHA256SUMS)
rm -rf "$out/deb"
echo "In target/package:"
(cd "$out" && ls -l "$archive" "$package" SHA256SUMS)
