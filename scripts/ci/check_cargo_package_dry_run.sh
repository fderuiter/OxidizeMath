#!/usr/bin/env bash
set -euo pipefail

EXTRA_ARGS=()
if [ "${1:-}" = "--allow-dirty" ]; then
  EXTRA_ARGS+=("--allow-dirty")
fi

mapfile -t PACKAGES < <(
  python3 - <<'PY'
import pathlib, tomllib
from collections import deque

root = pathlib.Path(".")
ws = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
pkg_info = {}
for m in ws["workspace"]["members"]:
    data = tomllib.loads((root / m / "Cargo.toml").read_text(encoding="utf-8"))
    pkg = data["package"]
    name = pkg["name"]
    role = pkg.get("metadata", {}).get("oxidize", {}).get("release_role")
    publishable = pkg.get("publish", True) is not False
    deps = []
    for sec in ("dependencies", "build-dependencies"):
        for dn, dv in data.get(sec, {}).items():
            if isinstance(dv, dict) and "path" in dv:
                deps.append(dv.get("package", dn))
    for tval in data.get("target", {}).values():
        for sec in ("dependencies", "build-dependencies"):
            for dn, dv in tval.get(sec, {}).items():
                if isinstance(dv, dict) and "path" in dv:
                    deps.append(dv.get("package", dn))
    pkg_info[name] = {"role": role, "publishable": publishable, "deps": deps}

# Start from all publishable release crates and traverse their transitive path dependencies
q = deque(
    n
    for n, info in pkg_info.items()
    if info["role"] == "release" and info["publishable"]
)
seen = set()
while q:
    cur = q.popleft()
    if cur in seen or cur not in pkg_info or not pkg_info[cur]["publishable"]:
        continue
    seen.add(cur)
    for dep in pkg_info[cur]["deps"]:
        if dep in pkg_info and dep not in seen and pkg_info[dep]["publishable"]:
            q.append(dep)

for name in sorted(seen):
    print(name)
PY
)

PKG_FLAGS=()
for pkg in "${PACKAGES[@]}"; do
  PKG_FLAGS+=("-p" "${pkg}")
done

echo "Running cargo package --no-verify across ${#PACKAGES[@]} publishable workspace crates..."
cargo package --no-verify "${PKG_FLAGS[@]}" "${EXTRA_ARGS[@]}"
echo "All ${#PACKAGES[@]} crates passed cargo package --no-verify."
