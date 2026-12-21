#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREPARE_SCRIPT="${SCRIPT_DIR}/prepare_release_assets.sh"

if command -v sha256sum >/dev/null 2>&1; then
  SHACMD=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
  SHACMD=(shasum -a 256)
else
  echo "Error: Neither sha256sum nor shasum is available" >&2
  exit 1
fi

WORK_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

write_bundle() {
  local root="$1"
  local bundle="$2"
  local filename="$3"
  local content="$4"
  local crlf="${5:-false}"

  local bundle_dir="${root}/artifacts/${bundle}"
  mkdir -p "$bundle_dir"
  printf '%s\n' "$content" > "${bundle_dir}/${filename}"
  (
    cd "$bundle_dir" || exit 1
    "${SHACMD[@]}" -- "$filename" > SHA256SUMS
  )
  if [ "$crlf" = "true" ]; then
    awk '{ printf "%s\r\n", $0 }' "${bundle_dir}/SHA256SUMS" > "${bundle_dir}/SHA256SUMS.crlf"
    mv -- "${bundle_dir}/SHA256SUMS.crlf" "${bundle_dir}/SHA256SUMS"
  fi
}

create_valid_fixture() {
  local root="$1"
  rm -rf "${root}/artifacts" "${root}/release-assets"

  write_bundle "$root" "math_explorer-deb" "math-explorer_0.4.0_amd64.deb" "deb-payload"
  write_bundle "$root" "math_explorer-dmg" "Math_Explorer_0.4.0_aarch64.dmg" "dmg-payload"
  write_bundle "$root" "math_explorer-wix" "Math_Explorer_0.4.0_x64.msi" "msi-payload" "true"

  # papers-release-bundle is a real tar.gz archive without Verification_Certificate.json;
  # SHA256SUMS includes unpacked paper files alongside papers-bundle.tar.gz
  local papers_bundle_dir="${root}/artifacts/papers-release-bundle"
  local papers_src_dir="${root}/tmp-papers-src"
  mkdir -p "$papers_bundle_dir" "${papers_src_dir}/html"
  printf '%%PDF-1.4\n' > "${papers_src_dir}/paper_01.pdf"
  printf '<html></html>\n' > "${papers_src_dir}/index.html"
  printf '<html></html>\n' > "${papers_src_dir}/html/paper_01.html"
  (
    cd "$papers_src_dir" || exit 1
    tar -czf "${papers_bundle_dir}/papers-bundle.tar.gz" -- index.html paper_01.pdf html/paper_01.html
  )
  rm -rf "$papers_src_dir"
  (
    cd "$papers_bundle_dir" || exit 1
    "${SHACMD[@]}" -- papers-bundle.tar.gz > SHA256SUMS
  )
  printf '0000000000000000000000000000000000000000000000000000000000000000  paper_01.pdf\n' \
    >> "${papers_bundle_dir}/SHA256SUMS"

  write_bundle "$root" "oxidize-wasm-sdk" "oxidize-wasm-npm-sdk.tar.gz" "wasm-sdk-payload"

  write_bundle "$root" "oxidize-py-wheels-linux-x86_64" "oxidize_py-0.4.0-cp38-abi3-manylinux.whl" "wheel-linux"
  write_bundle "$root" "oxidize-py-wheels-macos-arm64" "oxidize_py-0.4.0-cp38-abi3-macosx.whl" "wheel-macos"
  write_bundle "$root" "oxidize-py-wheels-windows-x86_64" "oxidize_py-0.4.0-cp38-abi3-win_amd64.whl" "wheel-windows" "true"

  write_bundle "$root" "oxidize-ffi-linux-x86_64" "oxidize-ffi-linux-x86_64.tar.gz" "ffi-linux"
  write_bundle "$root" "oxidize-ffi-macos-arm64" "oxidize-ffi-macos-arm64.tar.gz" "ffi-macos"
  write_bundle "$root" "oxidize-ffi-windows-x86_64" "oxidize-ffi-windows-x86_64.tar.gz" "ffi-windows" "true"

  write_bundle "$root" "oxidize-cli-deb" "oxidize-cli-linux-x86_64.tar.gz" "cli-linux"
  write_bundle "$root" "oxidize-cli-dmg" "oxidize-cli-macos-arm64.tar.gz" "cli-macos"
  write_bundle "$root" "oxidize-cli-wix" "oxidize-cli-windows-x86_64.zip" "cli-windows" "true"

  mkdir -p "${root}/artifacts/verification-certificate-linux_artifact"
  printf '{"status":"verified"}\n' > "${root}/artifacts/verification-certificate-linux_artifact/Verification_Certificate.json"
}

assert_fails() {
  local case_name="$1"
  local root="$2"
  local expected_msg="$3"

  local output=""
  if output="$(cd "$root" && bash "$PREPARE_SCRIPT" 2>&1)"; then
    echo "FAIL [${case_name}]: expected prepare_release_assets.sh to fail, but it succeeded" >&2
    exit 1
  fi

  if [[ "$output" != *"$expected_msg"* ]]; then
    echo "FAIL [${case_name}]: expected stderr containing '${expected_msg}', got:" >&2
    echo "$output" >&2
    exit 1
  fi
  echo "PASS: ${case_name}"
}

# Case 1: Complete valid fixture (including CRLF Windows manifests and extra papers entries)
case_dir="${WORK_DIR}/complete"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
(
  cd "$case_dir" || exit 1
  bash "$PREPARE_SCRIPT"
)
expected_staged=(
  "math-explorer_0.4.0_amd64.deb"
  "Math_Explorer_0.4.0_aarch64.dmg"
  "Math_Explorer_0.4.0_x64.msi"
  "papers-bundle.tar.gz"
  "oxidize-wasm-npm-sdk.tar.gz"
  "oxidize_py-0.4.0-cp38-abi3-manylinux.whl"
  "oxidize_py-0.4.0-cp38-abi3-macosx.whl"
  "oxidize_py-0.4.0-cp38-abi3-win_amd64.whl"
  "oxidize-ffi-linux-x86_64.tar.gz"
  "oxidize-ffi-macos-arm64.tar.gz"
  "oxidize-ffi-windows-x86_64.tar.gz"
  "oxidize-cli-linux-x86_64.tar.gz"
  "oxidize-cli-macos-arm64.tar.gz"
  "oxidize-cli-windows-x86_64.zip"
  "Verification_Certificate.json"
  "SHA256SUMS-deb"
  "SHA256SUMS-dmg"
  "SHA256SUMS-wix"
  "SHA256SUMS-papers"
  "SHA256SUMS-wasm-sdk"
  "SHA256SUMS-oxidize-py-wheels-linux-x86_64"
  "SHA256SUMS-oxidize-py-wheels-macos-arm64"
  "SHA256SUMS-oxidize-py-wheels-windows-x86_64"
  "SHA256SUMS-oxidize-ffi-linux-x86_64"
  "SHA256SUMS-oxidize-ffi-macos-arm64"
  "SHA256SUMS-oxidize-ffi-windows-x86_64"
  "SHA256SUMS-cli-linux"
  "SHA256SUMS-cli-macos"
  "SHA256SUMS-cli-windows"
)
for expected in "${expected_staged[@]}"; do
  if [ ! -s "${case_dir}/release-assets/${expected}" ]; then
    echo "FAIL [complete]: missing or empty staged file release-assets/${expected}" >&2
    exit 1
  fi
done
embedded_cert="$(tar -xOzf "${case_dir}/release-assets/papers-bundle.tar.gz" Verification_Certificate.json)"
if [ "$embedded_cert" != '{"status":"verified"}' ]; then
  echo "FAIL [complete]: embedded Verification_Certificate.json mismatch: ${embedded_cert}" >&2
  exit 1
fi
if ! grep -q 'Verification_Certificate.json' "${case_dir}/release-assets/SHA256SUMS-papers"; then
  echo "FAIL [complete]: SHA256SUMS-papers missing Verification_Certificate.json entry" >&2
  exit 1
fi
printf '{"status":"release-signed"}\n' > "${case_dir}/signed_papers_cert.json"
(
  cd "$case_dir" || exit 1
  bash "$PREPARE_SCRIPT" --embed-papers-cert "${case_dir}/signed_papers_cert.json"
)
reembedded_cert="$(tar -xOzf "${case_dir}/release-assets/papers-bundle.tar.gz" Verification_Certificate.json)"
if [ "$reembedded_cert" != '{"status":"release-signed"}' ]; then
  echo "FAIL [complete]: --embed-papers-cert did not update Verification_Certificate.json: ${reembedded_cert}" >&2
  exit 1
fi
echo "PASS: complete valid fixture stages all required assets, embeds certificate, and updates checksum manifests"

# Case 2: Missing required matrix bundle directory
case_dir="${WORK_DIR}/missing-bundle"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
rm -rf "${case_dir}/artifacts/oxidize-py-wheels-macos-arm64"
assert_fails "missing required bundle directory" "$case_dir" "Missing required artifact bundle directory: artifacts/oxidize-py-wheels-macos-arm64"

# Case 3: Missing Verification_Certificate.json
case_dir="${WORK_DIR}/missing-cert"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
rm -f "${case_dir}/artifacts/verification-certificate-linux_artifact/Verification_Certificate.json"
assert_fails "missing Verification_Certificate.json" "$case_dir" "Missing required release artifact: artifacts/verification-certificate-linux_artifact/Verification_Certificate.json"

# Case 4: Existing bundle directory with zero matching payload files
case_dir="${WORK_DIR}/empty-bundle-dir"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
rm -f "${case_dir}/artifacts/oxidize-ffi-linux-x86_64"/oxidize-ffi-*.tar.gz
assert_fails "empty bundle directory (zero matching payloads)" "$case_dir" "No matching payload files found in required bundle directory: artifacts/oxidize-ffi-linux-x86_64"

# Case 5: Missing SHA256SUMS manifest
case_dir="${WORK_DIR}/missing-sha256sums"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
rm -f "${case_dir}/artifacts/math_explorer-dmg/SHA256SUMS"
assert_fails "missing SHA256SUMS manifest" "$case_dir" "Missing required checksum manifest: artifacts/math_explorer-dmg/SHA256SUMS"

# Case 6: Empty SHA256SUMS manifest
case_dir="${WORK_DIR}/empty-sha256sums"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
: > "${case_dir}/artifacts/oxidize-wasm-sdk/SHA256SUMS"
assert_fails "empty SHA256SUMS manifest" "$case_dir" "Checksum manifest is empty: artifacts/oxidize-wasm-sdk/SHA256SUMS"

# Case 7: Corrupted payload file (checksum mismatch)
case_dir="${WORK_DIR}/checksum-mismatch"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
printf 'tampered-payload\n' > "${case_dir}/artifacts/oxidize-cli-wix/oxidize-cli-windows-x86_64.zip"
assert_fails "checksum mismatch on corrupted payload" "$case_dir" "Checksum verification failed for artifacts/oxidize-cli-wix/SHA256SUMS"

# Case 8: papers-release-bundle SHA256SUMS missing papers-bundle.tar.gz entry
case_dir="${WORK_DIR}/papers-missing-entry"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
printf '0000000000000000000000000000000000000000000000000000000000000000  paper_01.pdf\n' \
  > "${case_dir}/artifacts/papers-release-bundle/SHA256SUMS"
assert_fails "papers SHA256SUMS missing papers-bundle.tar.gz entry" "$case_dir" "missing required entry for papers-bundle.tar.gz"

# Case 9: Zero-byte payload file
case_dir="${WORK_DIR}/empty-payload"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
: > "${case_dir}/artifacts/math_explorer-deb/math-explorer_0.4.0_amd64.deb"
assert_fails "zero-byte payload file" "$case_dir" "Payload file is empty: artifacts/math_explorer-deb/math-explorer_0.4.0_amd64.deb"

# Case 10: Missing Windows installer class
case_dir="${WORK_DIR}/missing-windows-installer"
mkdir -p "$case_dir"
create_valid_fixture "$case_dir"
rm -rf "${case_dir}/artifacts/math_explorer-wix"
assert_fails "missing Windows installer bundle" "$case_dir" "Missing required artifact bundle directory: artifacts/math_explorer-wix"

echo "All prepare_release_assets.sh tests passed."
