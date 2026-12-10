#!/usr/bin/env bash
# Stage precomputed traceability manifest, generated shell contract data, local paper artifacts
# (when present), favicon, exact WASM byte sizes, and content-derived Service Worker cache digest.
set -euo pipefail

STAGING_DIR="${1:-${TRUNK_STAGING_DIR:-apps/math_explorer_gui/dist}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BOOTSTRAP_JS="$STAGING_DIR/bootstrap.js"
SW_JS="$STAGING_DIR/sw.js"

find_cargo_artifact() {
    local filename="$1"
    local cand=""
    for cand in \
        "${CARGO_TARGET_DIR:-}/wasm32-unknown-unknown/wasm-release/${filename}" \
        "${CARGO_TARGET_DIR:-}/wasm32-unknown-unknown/release/${filename}" \
        "${CARGO_TARGET_DIR:-}/wasm32-unknown-unknown/debug/${filename}" \
        "${CARGO_TARGET_DIR:-}/${filename}" \
        "$REPO_ROOT/target/wasm32-unknown-unknown/wasm-release/${filename}" \
        "$REPO_ROOT/target/wasm32-unknown-unknown/release/${filename}" \
        "$REPO_ROOT/target/wasm32-unknown-unknown/debug/${filename}" \
        "$REPO_ROOT/target/debug/${filename}" \
        "$REPO_ROOT/target/release/${filename}" \
        "$REPO_ROOT/target/${filename}"; do
        if [ -n "$cand" ] && [ -f "$cand" ]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    local out_cand=""
    for out_cand in \
        "${CARGO_TARGET_DIR:-}"/wasm32-unknown-unknown/wasm-release/build/gui_framework-*/out/"${filename}" \
        "${CARGO_TARGET_DIR:-}"/wasm32-unknown-unknown/release/build/gui_framework-*/out/"${filename}" \
        "${CARGO_TARGET_DIR:-}"/wasm32-unknown-unknown/debug/build/gui_framework-*/out/"${filename}" \
        "${CARGO_TARGET_DIR:-}"/debug/build/gui_framework-*/out/"${filename}" \
        "${CARGO_TARGET_DIR:-}"/release/build/gui_framework-*/out/"${filename}" \
        "$REPO_ROOT"/target/wasm32-unknown-unknown/wasm-release/build/gui_framework-*/out/"${filename}" \
        "$REPO_ROOT"/target/wasm32-unknown-unknown/release/build/gui_framework-*/out/"${filename}" \
        "$REPO_ROOT"/target/wasm32-unknown-unknown/debug/build/gui_framework-*/out/"${filename}" \
        "$REPO_ROOT"/target/debug/build/gui_framework-*/out/"${filename}" \
        "$REPO_ROOT"/target/release/build/gui_framework-*/out/"${filename}" \
        "${CARGO_TARGET_DIR:-}"/wasm32-unknown-unknown/wasm-release/build/math_explorer_gui-*/out/"${filename}" \
        "${CARGO_TARGET_DIR:-}"/wasm32-unknown-unknown/release/build/math_explorer_gui-*/out/"${filename}" \
        "${CARGO_TARGET_DIR:-}"/wasm32-unknown-unknown/debug/build/math_explorer_gui-*/out/"${filename}" \
        "$REPO_ROOT"/target/wasm32-unknown-unknown/wasm-release/build/math_explorer_gui-*/out/"${filename}" \
        "$REPO_ROOT"/target/wasm32-unknown-unknown/release/build/math_explorer_gui-*/out/"${filename}" \
        "$REPO_ROOT"/target/wasm32-unknown-unknown/debug/build/math_explorer_gui-*/out/"${filename}" \
        "$REPO_ROOT"/target/debug/build/math_explorer_gui-*/out/"${filename}" \
        "$REPO_ROOT"/target/release/build/math_explorer_gui-*/out/"${filename}"; do
        if [ -f "$out_cand" ]; then
            printf '%s\n' "$out_cand"
            return 0
        fi
    done
    return 1
}

MANIFEST_SRC="$(find_cargo_artifact traceability_manifest.json || true)"
if [ -z "$MANIFEST_SRC" ]; then
    echo "Error: traceability_manifest.json not found in Cargo target directory" >&2
    exit 1
fi
cp -f "$MANIFEST_SRC" "$STAGING_DIR/traceability_manifest.json"

CONTRACT_JS_SRC="$(find_cargo_artifact shell_contract_data.js || true)"
if [ -n "$CONTRACT_JS_SRC" ]; then
    cp -f "$CONTRACT_JS_SRC" "$STAGING_DIR/shell_contract_data.js"
elif [ ! -f "$STAGING_DIR/shell_contract_data.js" ]; then
    echo "Error: shell_contract_data.js not found in Cargo target directory" >&2
    exit 1
fi

if [ -d "$REPO_ROOT/papers/output" ]; then
    shopt -s nullglob
    pdfs=("$REPO_ROOT"/papers/output/*.pdf)
    if [ ${#pdfs[@]} -gt 0 ]; then
        cp -f -- "${pdfs[@]}" "$STAGING_DIR/"
    fi
    if [ -s "$REPO_ROOT/papers/output/pages-index.html" ]; then
        mkdir -p "$STAGING_DIR/papers"
        cp -f -- "$REPO_ROOT/papers/output/pages-index.html" "$STAGING_DIR/papers/index.html"
    fi
    html_papers=("$REPO_ROOT"/papers/output/html/*.html)
    if [ ${#html_papers[@]} -gt 0 ]; then
        mkdir -p "$STAGING_DIR/papers"
        cp -f -- "${html_papers[@]}" "$STAGING_DIR/papers/"
    fi
    if [ -s "$REPO_ROOT/papers/output/html/paper-embed.js" ]; then
        mkdir -p "$STAGING_DIR/papers"
        cp -f -- "$REPO_ROOT/papers/output/html/paper-embed.js" "$STAGING_DIR/papers/paper-embed.js"
    fi
    shopt -u nullglob
elif [ -d "$REPO_ROOT/docs/papers" ]; then
    shopt -s nullglob
    html_papers=("$REPO_ROOT"/docs/papers/*.html)
    if [ ${#html_papers[@]} -gt 0 ]; then
        mkdir -p "$STAGING_DIR/papers"
        cp -f -- "${html_papers[@]}" "$STAGING_DIR/papers/"
    fi
    if [ -s "$REPO_ROOT/docs/papers/paper-embed.js" ]; then
        mkdir -p "$STAGING_DIR/papers"
        cp -f -- "$REPO_ROOT/docs/papers/paper-embed.js" "$STAGING_DIR/papers/paper-embed.js"
    fi
    shopt -u nullglob
fi

if [ -f "$STAGING_DIR/icon.ico" ]; then
    mv "$STAGING_DIR/icon.ico" "$STAGING_DIR/favicon.ico"
fi

bash "$SCRIPT_DIR/compress_dist.sh" "$STAGING_DIR" wasm

wasm_size=0
wasm_brotli_size=0
wasm_gzip_size=0
for wf in "$STAGING_DIR"/*.wasm; do
    if [ -f "$wf" ]; then
        wasm_size=$(wc -c < "$wf" | tr -d '[:space:]')
        if [ -f "${wf}.br" ]; then
            wasm_brotli_size=$(wc -c < "${wf}.br" | tr -d '[:space:]')
        fi
        if [ -f "${wf}.gz" ]; then
            wasm_gzip_size=$(wc -c < "${wf}.gz" | tr -d '[:space:]')
        fi
        break
    fi
done

if [ -f "$BOOTSTRAP_JS" ] && [ "$wasm_size" -gt 0 ]; then
    awk \
        -v wasm_size="$wasm_size" \
        -v wasm_brotli_size="$wasm_brotli_size" \
        -v wasm_gzip_size="$wasm_gzip_size" \
        '
        /^const WASM_SOURCE_SIZE = [0-9]+;$/ {
            print "const WASM_SOURCE_SIZE = " wasm_size ";"
            next
        }
        /^const WASM_BROTLI_SIZE = [0-9]+;$/ {
            print "const WASM_BROTLI_SIZE = " wasm_brotli_size ";"
            next
        }
        /^const WASM_GZIP_SIZE = [0-9]+;$/ {
            print "const WASM_GZIP_SIZE = " wasm_gzip_size ";"
            next
        }
        { print }
    ' "$BOOTSTRAP_JS" > "${BOOTSTRAP_JS}.tmp" && mv "${BOOTSTRAP_JS}.tmp" "$BOOTSTRAP_JS"
fi

compute_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print $1}'
    else
        shasum -a 256 | awk '{print $1}'
    fi
}

if [ -f "$SW_JS" ]; then
    if [ -f "$STAGING_DIR/shell_contract_data.js" ] && grep -Fq "importScripts('./shell_contract_data.js');" "$SW_JS"; then
        awk -v contract_file="$STAGING_DIR/shell_contract_data.js" '
            index($0, "importScripts(") == 1 && index($0, "shell_contract_data.js") > 0 {
                while ((getline line < contract_file) > 0) {
                    print line
                }
                close(contract_file)
                next
            }
            { print }
        ' "$SW_JS" > "${SW_JS}.tmp" && mv "${SW_JS}.tmp" "$SW_JS"
    fi

    stamped_bundle_files=()
    for rel in math_explorer_gui.js traceability_manifest.json; do
        if [ -f "$STAGING_DIR/$rel" ]; then
            stamped_bundle_files+=("$rel")
        fi
    done
    shopt -s nullglob
    for wf in "$STAGING_DIR"/*.wasm; do
        if [ -f "$wf" ]; then
            stamped_bundle_files+=("$(basename "$wf")")
        fi
    done
    shopt -u nullglob

    stamped_js_entries=""
    for rel in "${stamped_bundle_files[@]}"; do
        stamped_js_entries="${stamped_js_entries}    './${rel}',\n"
    done
    if [ -n "$stamped_js_entries" ]; then
        awk -v entries="$stamped_js_entries" '
            /^const STAMPED_BUNDLE_PATHS = \[/ {
                print "const STAMPED_BUNDLE_PATHS = ["
                printf "%s", entries
                in_block = 1
                next
            }
            in_block && /^\];$/ {
                print "];"
                in_block = 0
                next
            }
            in_block { next }
            { print }
        ' "$SW_JS" > "${SW_JS}.tmp" && mv "${SW_JS}.tmp" "$SW_JS"
    fi

    SHELL_DIGEST_FILES_SRC="$(find_cargo_artifact shell_digest_files.txt || true)"
    if [ -z "$SHELL_DIGEST_FILES_SRC" ] && [ -f "$STAGING_DIR/shell_digest_files.txt" ]; then
        SHELL_DIGEST_FILES_SRC="$STAGING_DIR/shell_digest_files.txt"
    fi
    if [ -z "$SHELL_DIGEST_FILES_SRC" ]; then
        echo "Error: shell_digest_files.txt not found in Cargo target directory" >&2
        exit 1
    fi
    shell_files=()
    while IFS= read -r rel; do
        [ -n "$rel" ] && shell_files+=("$rel")
    done < "$SHELL_DIGEST_FILES_SRC"
    shell_files+=("${stamped_bundle_files[@]}")
    shell_digest="$(
        {
            for rel in "${shell_files[@]}"; do
                if [ -f "$STAGING_DIR/$rel" ]; then
                    printf 'FILE:%s\n' "$rel"
                    cat "$STAGING_DIR/$rel"
                    printf '\n'
                fi
            done
            printf 'FILE:sw.js\n'
            awk '
                /^const SHELL_CACHE_NAME = / {
                    print "const SHELL_CACHE_NAME = '\''math-explorer-shell-__DIGEST__'\'';"
                    next
                }
                { print }
            ' "$SW_JS"
        } | compute_sha256 | cut -c1-16
    )"
    awk -v cache_name="math-explorer-shell-${shell_digest}" '
        /^const SHELL_CACHE_NAME = / {
            print "const SHELL_CACHE_NAME = '\''" cache_name "'\'';"
            next
        }
        { print }
    ' "$SW_JS" > "${SW_JS}.tmp" && mv "${SW_JS}.tmp" "$SW_JS"
fi

bash "$SCRIPT_DIR/compress_dist.sh" "$STAGING_DIR" js html css svg webmanifest json
