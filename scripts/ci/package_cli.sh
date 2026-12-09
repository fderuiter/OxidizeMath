#!/usr/bin/env bash
set -euo pipefail

target="${MATRIX_TARGET:-deb}"
out_dir="target/cli-release"
stage_dir="target/cli-stage"

rm -rf "${out_dir}" "${stage_dir}"
mkdir -p "${out_dir}" "${stage_dir}"

cargo build --release -p oxidize-cli --all-features

case "${target}" in
  deb)
    archive_name="oxidize-cli-linux-x86_64.tar.gz"
    cp target/release/oxidize-cli "${stage_dir}/oxidize-cli"
    chmod +x "${stage_dir}/oxidize-cli"
    cp LICENSE apps/oxidize-cli/README.md "${stage_dir}/"
    tar -C "${stage_dir}" -czf "${out_dir}/${archive_name}" oxidize-cli LICENSE README.md
    ;;
  dmg)
    archive_name="oxidize-cli-macos-aarch64.tar.gz"
    cp target/release/oxidize-cli "${stage_dir}/oxidize-cli"
    chmod +x "${stage_dir}/oxidize-cli"
    cp LICENSE apps/oxidize-cli/README.md "${stage_dir}/"
    tar -C "${stage_dir}" -czf "${out_dir}/${archive_name}" oxidize-cli LICENSE README.md
    ;;
  wix)
    archive_name="oxidize-cli-windows-x86_64.zip"
    cp target/release/oxidize-cli.exe "${stage_dir}/oxidize-cli.exe"
    cp LICENSE apps/oxidize-cli/README.md "${stage_dir}/"
    if command -v 7z >/dev/null 2>&1; then
      (cd "${stage_dir}" && 7z a -tzip "../../${out_dir}/${archive_name}" oxidize-cli.exe LICENSE README.md >/dev/null)
    else
      powershell.exe -NoProfile -Command "Compress-Archive -Path '${stage_dir}/*' -DestinationPath '${out_dir}/${archive_name}' -Force"
    fi
    ;;
  *)
    echo "Unsupported MATRIX_TARGET for oxidize-cli packaging: ${target}" >&2
    exit 1
    ;;
esac

echo "Packaged ${out_dir}/${archive_name}"
