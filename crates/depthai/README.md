# depthai (Rust)

Rust bindings to [depthai-core](https://github.com/luxonis/depthai-core) v2.34.0 for Luxonis OAK
cameras, with depthai-core **prebuilt for 64-bit ARM Linux** and linked statically, so a Raspberry Pi
needs neither Python nor a C++ toolchain nor a depthai install to use the camera.

| Path | What it is |
|---|---|
| `src/lib.rs` | Safe API: `version()`, `devices()`, `RgbCamera` (colour preview as interleaved RGB8) |
| `src/ffi.rs` | Declarations of the C shim |
| `shim/` | C interface over the depthai C++ API (`dai_shim.h`), and the CMake file that builds it |
| `prebuilt/aarch64-unknown-linux-gnu/libdepthai_prebuilt.a` | shim + depthai-core + all its dependencies and the device firmware, in one archive |
| `prebuilt/aarch64-unknown-linux-gnu/BUILD_INFO.txt` | What went into it: versions, commits, sha1 of every source, sha256 |
| `prebuilt/aarch64-unknown-linux-gnu/licenses/` | Licences of depthai-core and its dependencies |
| `build-prebuilt/` | The script that makes the archive from source |

## Using it

```rust
let mut cam = depthai::RgbCamera::open(&depthai::RgbConfig { width: 640, height: 360, fps: 25.0, ..Default::default() })?;
let mut buf = vec![0u8; cam.frame_len()];
let info = cam.next_frame(&mut buf, None)?;
```

`build.rs` links `prebuilt/<target>/libdepthai_prebuilt.a`; only `aarch64-unknown-linux-gnu` is shipped.
`DEPTHAI_PREBUILT_DIR` points it at another directory. The archive was compiled against glibc 2.36 and
GCC 12's C++ runtime: a program that uses it needs glibc 2.34 and libstdc++ `GLIBCXX_3.4.30` or newer
(Raspberry Pi OS bookworm and trixie). The C++ runtime is linked by its soname, so no `-dev` package is
needed.

As with depthai in Python, a user other than root needs Luxonis' udev rule to open the camera:

```
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

## Rebuilding the archive

```
crates/depthai/build-prebuilt/build.sh
```

It runs on an x86_64 Debian or Ubuntu host (git, cmake, ninja, curl, xz, dpkg-deb, rustc) and takes a
few minutes. It:

1. unpacks Debian bookworm's aarch64 cross compiler (gcc 12, glibc 2.36) from deb.debian.org;
2. clones depthai-core at the tag and every dependency it pins (`build-prebuilt/deps.txt`) with git, and
   points depthai's Hunter package manager at local tarballs made from them (`patch_hunter.rs`, a
   single-file Rust program that `build.sh` compiles with `rustc`);
   most of these tarballs have the same SHA1 as GitHub's archives, which depthai pins;
3. builds depthai-core statically (no OpenCV, CURL or backtrace support; libusb static, without udev),
   with the device firmware from artifacts.luxonis.com embedded as depthai does by default;
4. builds the shim, merges everything into one archive without debug info, links and runs a small
   check program (under qemu-user, if installed), and writes `BUILD_INFO.txt` and `licenses/`.

`DEPTHAI_TAG` builds another v2 release (`deps.txt` then has to match its `cmake/Hunter/config.cmake`).
