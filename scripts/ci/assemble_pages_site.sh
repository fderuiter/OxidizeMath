#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "pages_dist" ]; then
  echo "Error: pages_dist directory does not exist" >&2
  exit 1
fi

CERT_FILE="verification_certificate/Verification_Certificate.json"
if [ ! -s "$CERT_FILE" ]; then
  echo "Error: Missing or empty live verification certificate at $CERT_FILE" >&2
  exit 1
fi

if ! jq -e '
  type == "object"
  and (keys | sort) == [
    "artifact_digests",
    "certified_solvers",
    "commit_timestamp",
    "git_commit_sha",
    "interval_bounds",
    "lean4_proof_bindings",
    "lean4_proof_digests",
    "max_interval_width",
    "native_execution_coverage_pct",
    "passed",
    "public_key",
    "schema_version",
    "signature",
    "test_assertion_density",
    "tier_counts",
    "total_assertion_density",
    "total_production_assertion_density",
    "unverified_modules_density",
    "verified_modules_density",
    "verified_production_assertion_density",
    "wasm_path_coverage_pct"
  ]
  and (.schema_version | type == "number" and . >= 2)
  and (.git_commit_sha | type == "string" and test("^[0-9a-f]{40}$"))
  and (.commit_timestamp | type == "string" and length > 0)
  and (.artifact_digests | type == "object" and ([.[]] | all(type == "string" and test("^[0-9a-f]{64}$"))))
  and (.public_key | type == "string" and test("^[0-9a-f]{64}$"))
  and (.signature | type == "string" and test("^[0-9a-f]{128}$"))
  and (.native_execution_coverage_pct | type == "number" and . >= 0 and . <= 100)
  and (.wasm_path_coverage_pct | type == "number" and . >= 0 and . <= 100)
  and (.total_assertion_density | type == "number" and . >= 0)
  and (.verified_modules_density | type == "number" and . >= 0)
  and (.unverified_modules_density | type == "number" and . >= 0)
  and (.total_production_assertion_density | type == "number" and . >= 0)
  and (.verified_production_assertion_density | type == "number" and . >= 0)
  and (.test_assertion_density | type == "number" and . >= 0)
  and (.certified_solvers | type == "number" and . >= 55)
  and (.max_interval_width | type == "number" and . >= 0 and . < 1e-9)
  and (.tier_counts | type == "object" and (keys | sort) == [
    "Tier1_Convergence",
    "Tier2_Property",
    "Tier3_Golden",
    "Tier4_Stochastic",
    "Tier5_Interval",
    "Tier6_Formal"
  ] and ([.[]] | all(type == "number" and . > 0)))
  and (.interval_bounds | type == "object" and length > 0 and ([.[]] | all(type == "array" and length == 2 and .[0] <= .[1])))
  and (.lean4_proof_digests | type == "object" and length >= 6 and ([.[]] | all(type == "string" and test("^[0-9a-f]{64}$"))))
  and (.lean4_proof_bindings | type == "object" and length >= 6 and ([.[]] | all(type == "object" and .kernel_verified == true and (.rust_modules | type == "array" and length > 0) and (.theorems | type == "array" and length > 0))))
  and (.passed | type == "boolean")
  and .passed == true
' "$CERT_FILE" >/dev/null; then
  echo "Error: Invalid or failing Verification_Certificate.json schema in $CERT_FILE" >&2
  exit 1
fi

MANIFEST_FILE="pages_dist/traceability_manifest.json"
if [ ! -s "$MANIFEST_FILE" ]; then
  echo "Error: Required static traceability file $MANIFEST_FILE is missing or empty" >&2
  exit 1
fi

jq -c --slurpfile cert "$CERT_FILE" '
  if type != "object" or (.paper_coverage | type) != "object" then
    error("Invalid traceability_manifest.json structure")
  else
    .certificate = $cert[0]
  end
' "$MANIFEST_FILE" > "${MANIFEST_FILE}.tmp"
mv -f "${MANIFEST_FILE}.tmp" "$MANIFEST_FILE"
find pages_dist -type f \( -name '*.gz' -o -name '*.br' -o -name 'Verification_Certificate.json' \) -delete

pdfs=()
while IFS= read -r -d '' pdf; do
  pdfs+=("$pdf")
done < <(find compiled_papers -type f -name "*.pdf" -print0)
if [ "${#pdfs[@]}" -eq 0 ]; then
  echo "Error: No compiled PDFs found in compiled_papers artifact" >&2
  exit 1
fi
for pdf in "${pdfs[@]}"; do
  if [ ! -s "$pdf" ]; then
    echo "Error: Compiled PDF $pdf is empty" >&2
    exit 1
  fi
done

cp -f -- "${pdfs[@]}" pages_dist/

pages_index="$(find compiled_papers -type f -name "pages-index.html" -print -quit)"
if [ -z "$pages_index" ] || [ ! -s "$pages_index" ]; then
  echo "Error: Missing or empty pages-index.html in compiled_papers artifact" >&2
  exit 1
fi

mkdir -p pages_dist/papers
cp -f -- "$pages_index" pages_dist/papers/index.html
if [ ! -s "pages_dist/papers/index.html" ]; then
  echo "Error: Missing or empty staged catalog at pages_dist/papers/index.html" >&2
  exit 1
fi

html_src_dir=""
if [ -d "compiled_papers/html" ]; then
  html_src_dir="compiled_papers/html"
elif [ -d "docs/papers" ]; then
  html_src_dir="docs/papers"
fi
if [ -n "$html_src_dir" ]; then
  shopt -s nullglob
  html_docs=("$html_src_dir"/*.html)
  if [ "${#html_docs[@]}" -gt 0 ]; then
    cp -f -- "${html_docs[@]}" pages_dist/papers/
  fi
  if [ -s "$html_src_dir/paper-embed.js" ]; then
    cp -f -- "$html_src_dir/paper-embed.js" pages_dist/papers/paper-embed.js
  fi
  shopt -u nullglob
fi
if [ ! -s "pages_dist/papers/paper-embed.js" ]; then
  echo "Error: Missing or empty staged paper-embed.js at pages_dist/papers/paper-embed.js" >&2
  exit 1
fi

mkdir -p pages_dist/adr
python3 "$SCRIPT_DIR/generate_adr_index.py"
if [ ! -s "pages_dist/adr/index.html" ]; then
  echo "Error: Missing or empty generated ADR index at pages_dist/adr/index.html" >&2
  exit 1
fi

shopt -s nullglob
tex_files=(papers/*.tex)
if [ "${#tex_files[@]}" -lt 28 ]; then
  echo "Error: Expected at least 28 academic .tex manuscripts in papers/, found ${#tex_files[@]}" >&2
  exit 1
fi

for tex in "${tex_files[@]}"; do
  stem="$(basename "$tex" .tex)"
  pdf_path="pages_dist/${stem}.pdf"
  if [ ! -s "$pdf_path" ]; then
    echo "Error: Missing or empty staged PDF for ${tex} at ${pdf_path}" >&2
    exit 1
  fi
  html_path="pages_dist/papers/${stem}.html"
  if [ ! -s "$html_path" ]; then
    echo "Error: Missing or empty staged interactive HTML for ${tex} at ${html_path}" >&2
    exit 1
  fi
done

duplicate_pdfs=(pages_dist/papers/*.pdf)
if [ "${#duplicate_pdfs[@]}" -gt 0 ]; then
  echo "Error: Unexpected duplicate PDFs in pages_dist/papers/: ${duplicate_pdfs[*]}" >&2
  exit 1
fi

if [ -n "$(find pages_dist -type f \( -name '*.gz' -o -name '*.br' -o -name 'Verification_Certificate.json' \) -print -quit)" ]; then
  echo "Error: Unexpected sidecar or standalone certificate file in pages_dist" >&2
  exit 1
fi
