//! Links the prebuilt depthai-core (and the C shim around it) from `prebuilt/<target>/`.
//! `DEPTHAI_PREBUILT_DIR` points at another directory holding `libdepthai_prebuilt.a`,
//! for example one made by `build-prebuilt/build.sh` for another target.
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=DEPTHAI_PREBUILT_DIR");
    let target = std::env::var("TARGET").unwrap();
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let dir = match std::env::var_os("DEPTHAI_PREBUILT_DIR") {
        Some(d) => PathBuf::from(d),
        None => manifest.join("prebuilt").join(&target),
    };
    let lib = dir.join("libdepthai_prebuilt.a");
    if !lib.exists() {
        panic!(
            "no prebuilt depthai for target {target} (looked for {}).\n\
             The repository ships one for aarch64-unknown-linux-gnu (Raspberry Pi OS 64-bit, glibc >= 2.34).\n\
             For another target, build one with crates/depthai/build-prebuilt/build.sh and set DEPTHAI_PREBUILT_DIR.",
            lib.display()
        );
    }
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=depthai_prebuilt");
    // The C++ runtime by its soname, so no libstdc++ -dev package (or g++) is needed to link.
    println!("cargo:rustc-link-lib=dylib:+verbatim=libstdc++.so.6");
    println!("cargo:rustc-link-lib=dylib=m");
    println!("cargo:rustc-link-lib=dylib=pthread");
}
