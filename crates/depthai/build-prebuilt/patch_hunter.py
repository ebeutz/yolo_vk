"""patch_hunter.py DEPTHAI_SRC SUMS_FILE PSIMD_DIR

Points depthai-core's HunterGate and every hunter_config at local file:// tarballs (SUMS_FILE lines:
name sha1 path), so that no archive is downloaded from GitHub, and makes the build static:
- packages that Hunter already knows at the same version get a "-local" version suffix (Hunter refuses
  a URL for a version it has);
- FP16 gets PSIMD_SOURCE_DIR instead of downloading psimd itself;
- libusb is built as a static library (depthai's default is shared)."""
import pathlib, re, sys

src, sums_file, psimd = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sums = {}
for line in open(sums_file):
    name, sha, path = line.split()
    sums[name] = (sha, path)
sums.pop("psimd", None)

cm = src / "CMakeLists.txt"
t = cm.read_text()
sha, path = sums.pop("hunter")
t, n = re.subn(r'(HunterGate\(\s*URL\s*)"[^"]*"(\s*SHA1\s*)"[^"]*"', lambda m: f'{m.group(1)}"file://{path}"{m.group(2)}"{sha}"', t)
assert n == 1, "HunterGate not found"
cm.write_text(t)

cfg = src / "cmake/Hunter/config.cmake"
t = cfg.read_text()
KNOWN_TO_HUNTER = {"nlohmann_json", "BZip2", "lzma"}


def fix(m):
    body, name = m.group(0), m.group(1)
    if name not in sums:
        return body
    sha, path = sums.pop(name)
    body = re.sub(r'\n\s*URL\s+"[^"]*"', "", body)
    body = re.sub(r'\n\s*SHA1\s+"[^"]*"', "", body)
    suffix = "-local" if name in KNOWN_TO_HUNTER else ""
    body = re.sub(r'(VERSION\s+")([^"]*)"', lambda v: f'{v.group(1)}{v.group(2)}{suffix}"\n    URL "file://{path}"\n    SHA1 "{sha}"', body, count=1)
    if name == "FP16":
        body = body.replace("FP16_BUILD_TESTS=OFF", f"FP16_BUILD_TESTS=OFF\n        PSIMD_SOURCE_DIR={psimd}")
    if name == "libusb-luxonis":
        body = body.replace("BUILD_SHARED_LIBS=ON", "BUILD_SHARED_LIBS=OFF")
    return body


t = re.sub(r"hunter_config\(\s*([A-Za-z0-9_\-]+)\b.*?\n\)", fix, t, flags=re.S)
for name, (sha, path) in sums.items():  # packages left at Hunter's default version (lzma)
    ver = re.search(r"-(v?[^-]+(?:-p\d+)?)\.tar\.gz$", path).group(1).lstrip("v")
    suffix = "-local" if name in KNOWN_TO_HUNTER else ""
    t += f'\nhunter_config(\n    {name}\n    VERSION "{ver}{suffix}"\n    URL "file://{path}"\n    SHA1 "{sha}"\n)\n'
cfg.write_text(t)
