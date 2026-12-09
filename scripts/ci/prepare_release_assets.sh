#!/usr/bin/env bash
set -euo pipefail

mkdir -p release-assets

# Copy Debian packages
if [ -d artifacts/math_explorer-deb ]; then
  find artifacts/math_explorer-deb -type f -name "*.deb" -exec cp {} release-assets/ \;
fi

# Copy macOS disk images
if [ -d artifacts/math_explorer-dmg ]; then
  find artifacts/math_explorer-dmg -type f -name "*.dmg" -exec cp {} release-assets/ \;
fi

# Copy Windows WiX installers (.msi or .exe)
if [ -d artifacts/math_explorer-wix ]; then
  find artifacts/math_explorer-wix -type f \( -name "*.msi" -o -name "*.exe" -o -name "*.wix" \) -exec cp {} release-assets/ \;
fi

# Copy academic paper bundles
if [ -d artifacts/papers-release-bundle ]; then
  find artifacts/papers-release-bundle -type f -name "papers-bundle.tar.gz" -exec cp {} release-assets/ \;
fi

# Copy standalone oxidize_wasm JS/TS WebAssembly SDK bundle
if [ -d artifacts/oxidize-wasm-sdk ]; then
  find artifacts/oxidize-wasm-sdk -type f -name "oxidize-wasm-npm-sdk.tar.gz" -exec cp {} release-assets/ \;
fi

# Copy Python abi3 wheels and C FFI header/library archives
for dir in artifacts/oxidize-py-wheels-*; do
  if [ -d "$dir" ]; then
    label="$(basename "$dir")"
    find "$dir" -type f -name "*.whl" -exec cp {} release-assets/ \;
    if [ -f "$dir/SHA256SUMS" ]; then
      cp "$dir/SHA256SUMS" "release-assets/SHA256SUMS-${label}"
    fi
  fi
done
for dir in artifacts/oxidize-ffi-*; do
  if [ -d "$dir" ]; then
    label="$(basename "$dir")"
    find "$dir" -type f -name "oxidize-ffi-*.tar.gz" -exec cp {} release-assets/ \;
    if [ -f "$dir/SHA256SUMS" ]; then
      cp "$dir/SHA256SUMS" "release-assets/SHA256SUMS-${label}"
    fi
  fi
done

# Copy standalone oxidize-cli archives (Linux, macOS, Windows)
for cli_dir in artifacts/oxidize-cli-deb artifacts/oxidize-cli-dmg artifacts/oxidize-cli-wix; do
  if [ -d "${cli_dir}" ]; then
    find "${cli_dir}" -type f \( -name "oxidize-cli-*.tar.gz" -o -name "oxidize-cli-*.zip" \) -exec cp {} release-assets/ \;
  fi
done

# Copy signed/attested Verification_Certificate.json for offline air-gapped CLI verification
if [ -f artifacts/verification-certificate-linux_artifact/Verification_Certificate.json ]; then
  cp artifacts/verification-certificate-linux_artifact/Verification_Certificate.json release-assets/Verification_Certificate.json
fi
# Attach component-specific checksum manifests to avoid filename collision
if [ -f artifacts/math_explorer-deb/SHA256SUMS ]; then
  cp artifacts/math_explorer-deb/SHA256SUMS release-assets/SHA256SUMS-deb
fi
if [ -f artifacts/math_explorer-dmg/SHA256SUMS ]; then
  cp artifacts/math_explorer-dmg/SHA256SUMS release-assets/SHA256SUMS-dmg
fi
if [ -f artifacts/math_explorer-wix/SHA256SUMS ]; then
  cp artifacts/math_explorer-wix/SHA256SUMS release-assets/SHA256SUMS-wix
fi
if [ -f artifacts/papers-release-bundle/SHA256SUMS ]; then
  cp artifacts/papers-release-bundle/SHA256SUMS release-assets/SHA256SUMS-papers
fi
if [ -f artifacts/oxidize-wasm-sdk/SHA256SUMS ]; then
  cp artifacts/oxidize-wasm-sdk/SHA256SUMS release-assets/SHA256SUMS-wasm-sdk
fi
if [ -f artifacts/oxidize-cli-deb/SHA256SUMS ]; then
  cp artifacts/oxidize-cli-deb/SHA256SUMS release-assets/SHA256SUMS-cli-linux
fi
if [ -f artifacts/oxidize-cli-dmg/SHA256SUMS ]; then
  cp artifacts/oxidize-cli-dmg/SHA256SUMS release-assets/SHA256SUMS-cli-macos
fi
if [ -f artifacts/oxidize-cli-wix/SHA256SUMS ]; then
  cp artifacts/oxidize-cli-wix/SHA256SUMS release-assets/SHA256SUMS-cli-windows
fi
