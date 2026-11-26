"""Build dist/mobile_mocap-<version>.zip (installable via Blender > Preferences > Add-ons/Extensions > Install from Disk).

The zip contains a single top-level `mobile_mocap/` folder, which both Blender 4.2+ extension installs and
legacy add-on installs accept.  Nothing is installed by this script.
"""
import os
import re
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "mobile_mocap")
EXCLUDE_DIRS = {"__pycache__", "_certs"}
EXCLUDE_EXT = {".pyc", ".pyo", ".pem", ".key", ".log"}
EXCLUDE_FILES = {"anatomy.bin", "anatomy.json"}


def main():
    manifest = open(os.path.join(PKG, "blender_manifest.toml"), encoding="utf-8").read()
    version = re.search(r'^version\s*=\s*"([^"]+)"', manifest, re.M).group(1)
    init = open(os.path.join(PKG, "__init__.py"), encoding="utf-8").read()
    bl = re.search(r'"version":\s*\((\d+),\s*(\d+),\s*(\d+)\)', init).groups()
    assert ".".join(bl) == version, f"bl_info version {bl} != manifest {version}"
    out_dir = os.path.join(ROOT, "dist")
    os.makedirs(out_dir, exist_ok=True)
    # Remove any old zip files in dist/ so only the freshly built addon zip remains
    for existing in os.listdir(out_dir):
        if existing.endswith(".zip"):
            old_path = os.path.join(out_dir, existing)
            os.remove(old_path)
            print(f"Removed old zip: {old_path}")
    out = os.path.join(out_dir, f"mobile_mocap-{version}.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for base, dirs, files in os.walk(PKG):
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS)
            for f in sorted(files):
                if f in EXCLUDE_FILES or os.path.splitext(f)[1] in EXCLUDE_EXT:
                    continue
                full = os.path.join(base, f)
                arc = os.path.join("mobile_mocap", os.path.relpath(full, PKG)).replace(os.sep, "/")
                z.write(full, arc)
                n += 1
    print(f"Built {out} ({n} files, {os.path.getsize(out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
