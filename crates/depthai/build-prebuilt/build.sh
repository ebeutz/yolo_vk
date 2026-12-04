#!/usr/bin/env bash
# Builds ../prebuilt/aarch64-unknown-linux-gnu/libdepthai_prebuilt.a from source:
# depthai-core v2 with all its dependencies, plus the C shim (../shim), cross-compiled for 64-bit ARM
# with Debian bookworm's gcc 12 and glibc 2.36, so the result links on Raspberry Pi OS bookworm and trixie.
#
# Host: x86_64 Debian or Ubuntu with git, cmake (>= 3.16), ninja, curl, xz, dpkg-deb and rustc.
# Network: deb.debian.org (the cross toolchain), git clones from github.com, and artifacts.luxonis.com
# (the device firmware that depthai-core embeds). Everything goes into $WORK (default ./_work).
#
# Environment: WORK, OUT (output directory), DEPTHAI_TAG (default v2.34.0), JOBS.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
CRATE=$(dirname "$HERE")
WORK=${WORK:-$HERE/_work}
OUT=${OUT:-$CRATE/prebuilt/aarch64-unknown-linux-gnu}
DEPTHAI_TAG=${DEPTHAI_TAG:-v2.34.0}
JOBS=${JOBS:-$(nproc)}
DEBIAN=https://deb.debian.org/debian
mkdir -p "$WORK" "$OUT"
log() { printf '\n== %s\n' "$*"; }

# 1. Cross toolchain: Debian bookworm's aarch64 gcc 12, binutils and glibc 2.36, unpacked into $WORK/xbookworm.
export XBOOKWORM=$WORK/xbookworm
X=$XBOOKWORM
if [ ! -x "$X/usr/bin/aarch64-linux-gnu-g++-12" ]; then
  log "cross toolchain (Debian bookworm)"
  mkdir -p "$WORK/debs"
  curl -fsS "$DEBIAN/dists/bookworm/main/binary-amd64/Packages.xz" | xz -d > "$WORK/debs/Packages"
  for p in binutils-aarch64-linux-gnu libbinutils gcc-12-aarch64-linux-gnu g++-12-aarch64-linux-gnu \
           cpp-12-aarch64-linux-gnu libgcc-12-dev-arm64-cross libstdc++-12-dev-arm64-cross libgcc-s1-arm64-cross \
           libstdc++6-arm64-cross libatomic1-arm64-cross libgomp1-arm64-cross libc6-dev-arm64-cross \
           libc6-arm64-cross linux-libc-dev-arm64-cross; do
    f=$(awk -v RS= -F '\n' -v p="$p" '$1 == "Package: " p { for (i = 2; i <= NF; i++) if (index($i, "Filename: ") == 1) print substr($i, 11) }' "$WORK/debs/Packages")
    [ -n "$f" ] || { echo "package $p not found" >&2; exit 1; }
    curl -fsS -o "$WORK/debs/$(basename "$f")" "$DEBIAN/$f"
    dpkg-deb -x "$WORK/debs/$(basename "$f")" "$X"
  done
  for t in gcc g++ cpp gcc-ar gcc-nm gcc-ranlib; do ln -sf "aarch64-linux-gnu-$t-12" "$X/usr/bin/aarch64-linux-gnu-$t"; done
fi
# binutils' private libraries (libbfd, libctf, libsframe)
export LD_LIBRARY_PATH="$X/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$X/usr/bin:$PATH"
aarch64-linux-gnu-g++ --version | head -1

# 2. Sources: depthai-core, and every Hunter dependency as a local tarball made with git archive.
log "sources"
SRC=$WORK/depthai-core
if [ ! -d "$SRC/.git" ]; then
  git clone -q --depth 1 --branch "$DEPTHAI_TAG" --recurse-submodules --shallow-submodules https://github.com/luxonis/depthai-core "$SRC"
fi
git -C "$SRC" checkout -q -- .
mkdir -p "$WORK/git" "$WORK/tar"
: > "$WORK/sums.txt"
grep -v '^#' "$HERE/deps.txt" | while read -r name url ref; do
  [ -n "$name" ] || continue
  d=$WORK/git/$name
  if [ ! -d "$d/.git" ]; then git init -q "$d"; git -C "$d" remote add origin "$url"; fi
  git -C "$d" fetch -q --depth 1 origin "$ref"
  tarball=$WORK/tar/$name-$ref.tar.gz
  git -C "$d" archive --format=tar --prefix="$name-$ref/" FETCH_HEAD | gzip -n > "$tarball"
  echo "$name $(sha1sum "$tarball" | cut -d' ' -f1) $tarball" >> "$WORK/sums.txt"
done
rm -rf "$WORK/psimd" && mkdir -p "$WORK/psimd"
git -C "$WORK/git/psimd" archive FETCH_HEAD | tar -x -C "$WORK/psimd"
rustc --edition 2024 -O -o "$WORK/patch_hunter" "$HERE/patch_hunter.rs"
"$WORK/patch_hunter" "$SRC" "$WORK/sums.txt" "$WORK/psimd"

# 3. depthai-core (static, no OpenCV / CURL / backtraces), installed into $WORK/install.
log "depthai-core $DEPTHAI_TAG"
export HUNTER_ROOT=$WORK/hunter
TC=$HERE/aarch64-bookworm.cmake
rm -rf "$WORK/build" "$WORK/install"
cmake -S "$SRC" -B "$WORK/build" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$TC" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DDEPTHAI_ENABLE_CURL=OFF -DDEPTHAI_ENABLE_BACKWARD=OFF -DDEPTHAI_OPENCV_SUPPORT=OFF \
  -DDEPTHAI_BUILD_TESTS=OFF -DDEPTHAI_BUILD_EXAMPLES=OFF -DDEPTHAI_CLANG_FORMAT=OFF \
  -DCMAKE_INSTALL_PREFIX="$WORK/install" > "$WORK/configure.log" 2>&1 || { tail -40 "$WORK/configure.log"; exit 1; }
cmake --build "$WORK/build" -j "$JOBS"
cmake --install "$WORK/build" > /dev/null

# 4. The C shim.
log "shim"
rm -rf "$WORK/shim"
cmake -S "$CRATE/shim" -B "$WORK/shim" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$TC" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$WORK/install" > /dev/null
cmake --build "$WORK/shim"

# 5. One archive with everything (no link-order questions), without debug info.
log "archive"
L=$WORK/install/lib
DEP=$L/cmake/depthai/dependencies/lib
A=$OUT/libdepthai_prebuilt.a
rm -f "$A"
{
  echo "CREATE $A"
  for l in "$WORK/shim/libdepthai_shim.a" "$L/libdepthai-core.a" "$L/libdepthai-resources.a" "$DEP/libXLink.a" \
           "$DEP/libusb-1.0.a" "$DEP/libspdlog.a" "$DEP/libarchive_static.a" "$DEP/liblzma.a" "$DEP/libbz2.a" "$DEP/libz.a"; do
    echo "ADDLIB $l"
  done
  echo SAVE
  echo END
} | aarch64-linux-gnu-ar -M
aarch64-linux-gnu-strip --strip-debug "$A"
aarch64-linux-gnu-ranlib "$A"

# 6. Check that it links and runs (under qemu-user, if installed), then record what went in.
log "check"
printf '#include <stdio.h>\n#include "dai_shim.h"\nint main(void){dai_device_info d[4]; int n = dai_list_devices(d, 4); printf("depthai %%s, %%d device(s)\\n", dai_version(), n); return n < 0;}\n' > "$WORK/check.c"
aarch64-linux-gnu-gcc --sysroot="$X" -I"$CRATE/shim" "$WORK/check.c" -o "$WORK/check" "$A" -lstdc++ -lm -lpthread
QEMU=$(command -v qemu-aarch64-static || command -v qemu-aarch64 || true)
[ -n "$QEMU" ] && "$QEMU" -L "$X/usr/aarch64-linux-gnu" "$WORK/check" 2>/dev/null || true
NEEDS=$(aarch64-linux-gnu-objdump -T "$WORK/check" | grep -o 'GLIBC_[0-9.]*\|GLIBCXX_[0-9.]*' | sort -uV | awk -F_ '{v[$1]=$0} END {print v["GLIBC"], v["GLIBCXX"]}')

mkdir -p "$OUT/licenses"
for name in depthai-core $(grep -v '^#' "$HERE/deps.txt" | awk 'NF {print $1}' | grep -v '^hunter$'); do
  if [ "$name" = depthai-core ]; then dir=$SRC; else dir=$WORK/git/$name; fi
  if [ "$name" = depthai-core ]; then rev=HEAD; else rev=FETCH_HEAD; fi
  files=$(git -C "$dir" ls-tree --name-only "$rev")
  lic=$(printf '%s\n' $files | grep -i -E '^(licen[cs]e|copying|notice)' || true)
  # zlib has its licence in the README
  [ -n "$lic" ] || lic=$(printf '%s\n' $files | grep -E '^README$' || true)
  for f in $lic; do git -C "$dir" show "$rev:$f" > "$OUT/licenses/$name.$f"; done
done
{
  echo "libdepthai_prebuilt.a: depthai-core $DEPTHAI_TAG ($(git -C "$SRC" rev-parse HEAD)) + shim, aarch64-unknown-linux-gnu"
  echo "Built $(date -u +%Y-%m-%d) by crates/depthai/build-prebuilt/build.sh with $(aarch64-linux-gnu-g++ --version | head -1), glibc 2.36 headers"
  echo "A program linked with it needs at least: $NEEDS"
  echo "Device firmware embedded:"
  (cd "$WORK/build/resources" && ls *.tar.xz | sed 's/^/  /')
  echo "Dependencies (name, sha1 of the git-archive tarball, source):"
  grep -v '^#' "$HERE/deps.txt" | awk 'NF {print $1, $2, $3}' | while read -r n u r; do
    echo "  $n $(awk -v n="$n" '$1 == n {print $2}' "$WORK/sums.txt") $u@$r"
  done
  echo "sha256 $(sha256sum "$A" | cut -d' ' -f1)"
} > "$OUT/BUILD_INFO.txt"
cat "$OUT/BUILD_INFO.txt"
ls -la "$A"
