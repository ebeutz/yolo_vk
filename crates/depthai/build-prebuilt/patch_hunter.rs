//! patch_hunter DEPTHAI_SRC SUMS_FILE PSIMD_DIR
//!
//! Points depthai-core's HunterGate and every hunter_config at local file:// tarballs (SUMS_FILE lines:
//! name sha1 path), so that no archive is downloaded from GitHub, and makes the build static:
//! - packages that Hunter already knows at the same version get a "-local" version suffix (Hunter refuses
//!   a URL for a version it has);
//! - FP16 gets PSIMD_SOURCE_DIR instead of downloading psimd itself;
//! - libusb is built as a static library (depthai's default is shared).
//!
//! A single file with no dependencies: build.sh compiles it with `rustc -O patch_hunter.rs`.
use std::fs;
use std::path::Path;
use std::process::exit;

const KNOWN_TO_HUNTER: [&str; 3] = ["nlohmann_json", "BZip2", "lzma"];

fn die(msg: &str) -> ! {
    eprintln!("patch_hunter: {msg}");
    exit(1)
}

fn ws_len(s: &str) -> usize { s.len() - s.trim_start().len() }

/// The quoted string at the start of `s`: (its contents, bytes up to and including the closing quote).
fn quoted(s: &str) -> Option<(&str, usize)> {
    let rest = s.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some((&rest[..end], end + 2))
}

/// `HunterGate( URL "..." SHA1 "..."`: the URL and SHA1 replaced; there must be exactly one.
fn patch_gate(t: &str, url: &str, sha: &str) -> String {
    let mut out = String::new();
    let (mut pos, mut n) = (0, 0);
    while let Some(i) = t[pos..].find("HunterGate(") {
        let start = pos + i;
        let parse = |mut j: usize| -> Option<(usize, usize, usize, usize)> {
            j += ws_len(&t[j..]);
            j += t[j..].starts_with("URL").then_some(3)?;
            j += ws_len(&t[j..]);
            let (url_at, (_, ul)) = (j, quoted(&t[j..])?);
            j += ul;
            j += ws_len(&t[j..]);
            j += t[j..].starts_with("SHA1").then_some(4)?;
            j += ws_len(&t[j..]);
            Some((url_at, ul, j, quoted(&t[j..])?.1))
        };
        match parse(start + "HunterGate(".len()) {
            Some((ua, ul, sa, sl)) => {
                out.push_str(&t[pos..ua]);
                out.push_str(&format!("\"{url}\""));
                out.push_str(&t[ua + ul..sa]);
                out.push_str(&format!("\"{sha}\""));
                pos = sa + sl;
                n += 1;
            }
            None => {
                out.push_str(&t[pos..start + 1]);
                pos = start + 1;
            }
        }
    }
    out.push_str(&t[pos..]);
    if n != 1 { die("HunterGate not found"); }
    out
}

/// Drops every line `\n<space>KEY<space>"..."` from a hunter_config block.
fn drop_key(body: &str, key: &str) -> String {
    let mut out = String::new();
    let mut pos = 0;
    while let Some(i) = body[pos..].find('\n') {
        let nl = pos + i;
        let mut j = nl + 1 + ws_len(&body[nl + 1..]);
        // (`\s*` after the newline may itself span newlines, as in the regular expression this replaces)
        let found = body[j..].starts_with(key) && {
            j += key.len();
            let w = ws_len(&body[j..]);
            w > 0 && quoted(&body[j + w..]).map(|(_, l)| { j += w + l; }).is_some()
        };
        if found {
            out.push_str(&body[pos..nl]);
            pos = j;
        } else {
            out.push_str(&body[pos..nl + 1]);
            pos = nl + 1;
        }
    }
    out.push_str(&body[pos..]);
    out
}

/// One `hunter_config(name ... \n)` block, pointed at its tarball.
fn fix_block(body: &str, name: &str, sha: &str, path: &str, psimd: &str) -> String {
    let mut body = drop_key(&drop_key(body, "URL"), "SHA1");
    let suffix = if KNOWN_TO_HUNTER.contains(&name) { "-local" } else { "" };
    // the first `VERSION "x"` becomes `VERSION "x<suffix>"` + URL + SHA1
    let mut pos = 0;
    while let Some(i) = body[pos..].find("VERSION") {
        let k = pos + i + "VERSION".len();
        let w = ws_len(&body[k..]);
        if let (true, Some((ver, l))) = (w > 0, quoted(&body[k + w..])) {
            let new = format!("\"{ver}{suffix}\"\n    URL \"file://{path}\"\n    SHA1 \"{sha}\"");
            body = format!("{}{}{}", &body[..k + w], new, &body[k + w + l..]);
            break;
        }
        pos = k;
    }
    if name == "FP16" {
        body = body.replace("FP16_BUILD_TESTS=OFF", &format!("FP16_BUILD_TESTS=OFF\n        PSIMD_SOURCE_DIR={psimd}"));
    }
    if name == "libusb-luxonis" {
        body = body.replace("BUILD_SHARED_LIBS=ON", "BUILD_SHARED_LIBS=OFF");
    }
    body
}

/// The version in a tarball name: "lzma-v5.2.3-p4.tar.gz" -> "5.2.3-p4".
fn tar_version(path: &str) -> Option<String> {
    for (i, _) in path.match_indices('-') {
        let Some(core) = path[i + 1..].strip_suffix(".tar.gz") else { continue };
        let ok = |a: &str| !a.is_empty() && !a.contains('-');
        let good = ok(core) || core.rsplit_once("-p").is_some_and(|(a, d)| ok(a) && !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
        if good { return Some(core.trim_start_matches('v').to_string()); }
    }
    None
}

fn is_name_char(c: char) -> bool { c.is_ascii_alphanumeric() || c == '_' || c == '-' }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 { die("usage: patch_hunter DEPTHAI_SRC SUMS_FILE PSIMD_DIR"); }
    let (src, psimd) = (Path::new(&a[1]), a[3].as_str());
    let read = |p: &Path| fs::read_to_string(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display())));
    let write = |p: &Path, t: &str| fs::write(p, t).unwrap_or_else(|e| die(&format!("{}: {e}", p.display())));
    // (name, sha1, path) in file order
    let mut sums: Vec<(String, String, String)> = read(Path::new(&a[2])).lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() != 3 { die(&format!("bad sums line: {l}")); }
        (f[0].to_string(), f[1].to_string(), f[2].to_string())
    }).collect();
    let mut take = |name: &str| sums.iter().position(|s| s.0 == name).map(|i| sums.remove(i));
    take("psimd");

    let cm = src.join("CMakeLists.txt");
    let (_, sha, path) = take("hunter").unwrap_or_else(|| die("no hunter in the sums file"));
    write(&cm, &patch_gate(&read(&cm), &format!("file://{path}"), &sha));

    let cfg = src.join("cmake/Hunter/config.cmake");
    let t = read(&cfg);
    let mut out = String::new();
    let mut pos = 0;
    while let Some(i) = t[pos..].find("hunter_config(") {
        let start = pos + i;
        let n0 = start + "hunter_config(".len();
        let n0 = n0 + ws_len(&t[n0..]);
        let n1 = n0 + t[n0..].find(|c: char| !is_name_char(c)).unwrap_or(t.len() - n0);
        let end = t[n1..].find("\n)").map(|e| n1 + e + 2);
        match end {
            Some(end) if n1 > n0 => {
                let name = &t[n0..n1];
                out.push_str(&t[pos..start]);
                match take(name) {
                    Some((_, sha, path)) => out.push_str(&fix_block(&t[start..end], name, &sha, &path, psimd)),
                    None => out.push_str(&t[start..end]),
                }
                pos = end;
            }
            _ => {
                out.push_str(&t[pos..start + 1]);
                pos = start + 1;
            }
        }
    }
    out.push_str(&t[pos..]);
    for (name, sha, path) in &sums { // packages left at Hunter's default version (lzma)
        let ver = tar_version(path).unwrap_or_else(|| die(&format!("no version in {path}")));
        let suffix = if KNOWN_TO_HUNTER.contains(&name.as_str()) { "-local" } else { "" };
        out.push_str(&format!("\nhunter_config(\n    {name}\n    VERSION \"{ver}{suffix}\"\n    URL \"file://{path}\"\n    SHA1 \"{sha}\"\n)\n"));
    }
    write(&cfg, &out);
}
