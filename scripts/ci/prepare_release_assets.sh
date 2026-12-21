#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

if command -v sha256sum >/dev/null 2>&1; then
  SHACMD=(sha256sum)
  SHACHECK=(sha256sum -c)
elif command -v shasum >/dev/null 2>&1; then
  SHACMD=(shasum -a 256)
  SHACHECK=(shasum -a 256 -c)
else
  echo "Error: Neither sha256sum nor shasum is available" >&2
  exit 1
fi

embed_papers_certificate() {
  local papers_tar="$1"
  local cert_path="$2"
  local sums_dest="$3"

  if [ ! -f "$papers_tar" ] || [ ! -s "$papers_tar" ]; then
    echo "Error: Missing or empty papers bundle archive: $papers_tar" >&2
    exit 1
  fi
  if [ ! -f "$cert_path" ] || [ ! -s "$cert_path" ]; then
    echo "Error: Missing or empty verification certificate to embed: $cert_path" >&2
    exit 1
  fi

  local stage_dir
  stage_dir="$(mktemp -d)"
  (
    trap 'rm -rf "$stage_dir"' EXIT
    tar -xzf "$papers_tar" -C "$stage_dir"
    cp -- "$cert_path" "${stage_dir}/Verification_Certificate.json"

    local files=()
    local rel
    while IFS= read -r rel; do
      [ -n "$rel" ] && files+=("$rel")
    done < <(
      cd "$stage_dir" || exit 1
      find . -mindepth 1 -type f ! -name 'SHA256SUMS' ! -name 'papers-bundle.tar.gz' \
        | sed 's|^\./||' | LC_ALL=C sort
    )
    if [ "${#files[@]}" -eq 0 ]; then
      echo "Error: Papers archive contains no files after extraction: $papers_tar" >&2
      exit 1
    fi

    (
      cd "$stage_dir" || exit 1
      tar -czf papers-bundle.tar.gz -- "${files[@]}"
      "${SHACMD[@]}" -- papers-bundle.tar.gz "${files[@]}" > SHA256SUMS
      "${SHACHECK[@]}" -- SHA256SUMS >/dev/null
    )

    cp -- "${stage_dir}/papers-bundle.tar.gz" "$papers_tar"
    cp -- "${stage_dir}/SHA256SUMS" "$sums_dest"
  )
}

if [ "${1:-}" = "--embed-papers-cert" ]; then
  if [ "$#" -ne 2 ] || [ -z "${2:-}" ]; then
    echo "Usage: $0 --embed-papers-cert <certificate_path>" >&2
    exit 1
  fi
  embed_papers_certificate \
    "release-assets/papers-bundle.tar.gz" \
    "$2" \
    "release-assets/SHA256SUMS-papers"
  echo "Embedded verification certificate into release-assets/papers-bundle.tar.gz and updated release-assets/SHA256SUMS-papers."
  exit 0
fi

verify_bundle_checksums() {
  local bundle_dir="$1"
  local filter_filename="${2:-}"
  local sums_file="${bundle_dir}/SHA256SUMS"

  if [ ! -f "$sums_file" ]; then
    echo "Error: Missing required checksum manifest: $sums_file" >&2
    exit 1
  fi

  if [ ! -s "$sums_file" ]; then
    echo "Error: Checksum manifest is empty: $sums_file" >&2
    exit 1
  fi

  local normalized_sums
  normalized_sums="$(tr -d '\r' < "$sums_file")"

  local sums_to_check
  if [ -n "$filter_filename" ]; then
    sums_to_check="$(
      printf '%s\n' "$normalized_sums" | awk -v target="$filter_filename" '
        /^[0-9a-fA-F]{64}[[:space:]]+\*?/ {
          name = $0
          sub(/^[0-9a-fA-F]{64}[[:space:]]+\*?/, "", name)
          if (name == target) {
            print $0
          }
        }
      '
    )"
    if [ -z "$sums_to_check" ]; then
      echo "Error: Checksum manifest $sums_file is missing required entry for $filter_filename" >&2
      exit 1
    fi
  else
    sums_to_check="$normalized_sums"
    if ! grep -q '[^[:space:]]' <<< "$sums_to_check"; then
      echo "Error: Checksum manifest contains no checksum entries: $sums_file" >&2
      exit 1
    fi
  fi

  if ! (
    cd "$bundle_dir" || exit 1
    printf '%s\n' "$sums_to_check" | "${SHACHECK[@]}" -
  ); then
    echo "Error: Checksum verification failed for $sums_file" >&2
    exit 1
  fi
}

stage_checksummed_bundle() {
  local bundle_dir="$1"
  local sums_dest="$2"
  local filter_filename="$3"
  shift 3

  if [ ! -d "$bundle_dir" ]; then
    echo "Error: Missing required artifact bundle directory: $bundle_dir" >&2
    exit 1
  fi

  local find_expr=()
  local pat
  for pat in "$@"; do
    if [ "${#find_expr[@]}" -gt 0 ]; then
      find_expr+=(-o)
    fi
    find_expr+=(-name "$pat")
  done

  local matched_files=()
  local file
  while IFS= read -r -d '' file; do
    matched_files+=("$file")
  done < <(find "$bundle_dir" -type f \( "${find_expr[@]}" \) -print0)

  if [ "${#matched_files[@]}" -eq 0 ]; then
    echo "Error: No matching payload files found in required bundle directory: $bundle_dir" >&2
    exit 1
  fi

  for file in "${matched_files[@]}"; do
    if [ ! -s "$file" ]; then
      echo "Error: Payload file is empty: $file" >&2
      exit 1
    fi
  done

  verify_bundle_checksums "$bundle_dir" "$filter_filename"

  cp -- "${matched_files[@]}" release-assets/
  cp -- "${bundle_dir}/SHA256SUMS" "release-assets/${sums_dest}"
}

stage_required_file() {
  local src_path="$1"
  local dest_name="$2"

  if [ ! -f "$src_path" ]; then
    echo "Error: Missing required release artifact: $src_path" >&2
    exit 1
  fi

  if [ ! -s "$src_path" ]; then
    echo "Error: Required release artifact is empty: $src_path" >&2
    exit 1
  fi

  cp -- "$src_path" "release-assets/${dest_name}"
}

mkdir -p release-assets

# Stage GUI installers (Linux .deb, macOS .dmg, Windows WiX)
stage_checksummed_bundle "artifacts/math_explorer-deb" "SHA256SUMS-deb" "" "*.deb"
stage_checksummed_bundle "artifacts/math_explorer-dmg" "SHA256SUMS-dmg" "" "*.dmg"
stage_checksummed_bundle "artifacts/math_explorer-wix" "SHA256SUMS-wix" "" "*.msi" "*.exe" "*.wix"

# Stage academic papers bundle (filter SHA256SUMS to papers-bundle.tar.gz since unpacked files are omitted)
stage_checksummed_bundle "artifacts/papers-release-bundle" "SHA256SUMS-papers" "papers-bundle.tar.gz" "papers-bundle.tar.gz"

# Stage standalone oxidize_wasm JS/TS WebAssembly SDK bundle
stage_checksummed_bundle "artifacts/oxidize-wasm-sdk" "SHA256SUMS-wasm-sdk" "" "oxidize-wasm-npm-sdk.tar.gz"

# Stage Python abi3 wheels and C FFI header/library archives across all required matrix targets
for target in linux-x86_64 macos-arm64 windows-x86_64; do
  stage_checksummed_bundle "artifacts/oxidize-py-wheels-${target}" "SHA256SUMS-oxidize-py-wheels-${target}" "" "*.whl"
  stage_checksummed_bundle "artifacts/oxidize-ffi-${target}" "SHA256SUMS-oxidize-ffi-${target}" "" "oxidize-ffi-*.tar.gz"
done

# Stage standalone oxidize-cli archives (Linux, macOS, Windows)
stage_checksummed_bundle "artifacts/oxidize-cli-deb" "SHA256SUMS-cli-linux" "" "oxidize-cli-*.tar.gz" "oxidize-cli-*.zip"
stage_checksummed_bundle "artifacts/oxidize-cli-dmg" "SHA256SUMS-cli-macos" "" "oxidize-cli-*.tar.gz" "oxidize-cli-*.zip"
stage_checksummed_bundle "artifacts/oxidize-cli-wix" "SHA256SUMS-cli-windows" "" "oxidize-cli-*.tar.gz" "oxidize-cli-*.zip"

# Stage signed/attested Verification_Certificate.json for offline air-gapped CLI verification
stage_required_file "artifacts/verification-certificate-linux_artifact/Verification_Certificate.json" "Verification_Certificate.json"

# Embed the verified verify-suite Verification_Certificate.json into papers-bundle.tar.gz
embed_papers_certificate \
  "release-assets/papers-bundle.tar.gz" \
  "release-assets/Verification_Certificate.json" \
  "release-assets/SHA256SUMS-papers"

require_staged_class() {
  local class_label="$1"
  shift
  local find_expr=()
  local pat
  for pat in "$@"; do
    if [ "${#find_expr[@]}" -gt 0 ]; then
      find_expr+=(-o)
    fi
    find_expr+=(-name "$pat")
  done
  local found=()
  local f
  while IFS= read -r -d '' f; do
    if [ -s "$f" ]; then
      found+=("$f")
    fi
  done < <(find release-assets -maxdepth 1 -type f \( "${find_expr[@]}" \) -print0)
  if [ "${#found[@]}" -eq 0 ]; then
    echo "Error: Missing required staged release asset class: ${class_label}" >&2
    exit 1
  fi
}

require_staged_class "Linux .deb installer" "*.deb"
require_staged_class "macOS .dmg installer" "*.dmg"
require_staged_class "Windows installer" "*.msi" "*.exe" "*.wix"
require_staged_class "CLI archives" "oxidize-cli-*.tar.gz" "oxidize-cli-*.zip"
require_staged_class "Python wheels" "*.whl"
require_staged_class "C FFI archives" "oxidize-ffi-*.tar.gz"
require_staged_class "WASM SDK" "oxidize-wasm-npm-sdk.tar.gz"
require_staged_class "Academic papers bundle" "papers-bundle.tar.gz"
require_staged_class "Verification certificate" "Verification_Certificate.json"
for sums_name in \
  SHA256SUMS-deb \
  SHA256SUMS-dmg \
  SHA256SUMS-wix \
  SHA256SUMS-papers \
  SHA256SUMS-wasm-sdk \
  SHA256SUMS-oxidize-py-wheels-linux-x86_64 \
  SHA256SUMS-oxidize-py-wheels-macos-arm64 \
  SHA256SUMS-oxidize-py-wheels-windows-x86_64 \
  SHA256SUMS-oxidize-ffi-linux-x86_64 \
  SHA256SUMS-oxidize-ffi-macos-arm64 \
  SHA256SUMS-oxidize-ffi-windows-x86_64 \
  SHA256SUMS-cli-linux \
  SHA256SUMS-cli-macos \
  SHA256SUMS-cli-windows; do
  require_staged_class "Component checksum manifest (${sums_name})" "$sums_name"
done

staged_files=(release-assets/*)
echo "Verified and staged ${#staged_files[@]} required release asset files in release-assets/."
