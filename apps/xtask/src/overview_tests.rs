use super::*;
use std::env;
use std::sync::atomic::{AtomicUsize, Ordering};

static OVERVIEW_TEST_NONCE: AtomicUsize = AtomicUsize::new(0);

#[test]
fn real_system_overview_matches_generated_blocks_with_zero_diff() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let overview_path = ws_root.join(OVERVIEW_REL_PATH);
    let current = fs::read_to_string(&overview_path).expect("read system_overview.md");
    let regenerated =
        regenerate_overview_content(&ws_root, &current).expect("regenerate system_overview.md");
    assert_eq!(
        regenerated, current,
        "docs/architecture/system_overview.md drifted from `cargo run -p xtask -- generate-overview`"
    );
}

#[test]
fn overview_generator_is_deterministic_and_enrolls_synthetic_domain_crate() {
    let id = OVERVIEW_TEST_NONCE.fetch_add(1, Ordering::SeqCst);
    let temp = env::temp_dir().join(format!(
        "xtask_overview_synth_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&temp);

    fs::create_dir_all(temp.join("crates/00_foundation/core_base/src")).unwrap();
    fs::create_dir_all(temp.join("crates/03_domains/domain_synthetic/src")).unwrap();
    fs::write(
        temp.join("Cargo.toml"),
        "[workspace]\nmembers = [\n  \"crates/00_foundation/core_base\",\n  \"crates/03_domains/domain_synthetic\",\n]\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/00_foundation/core_base/Cargo.toml"),
        "[package]\nname = \"core_base\"\nversion = \"0.1.0\"\ndescription = \"Foundational base\"\n[package.metadata.oxidize]\ntier = \"00_foundation\"\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/00_foundation/core_base/src/lib.rs"),
        "pub fn base() {}\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/03_domains/domain_synthetic/Cargo.toml"),
        "[package]\nname = \"domain_synthetic\"\nversion = \"0.1.0\"\ndescription = \"Synthetic domain models\"\n[package.metadata.oxidize]\ntier = \"03_domains\"\nfacade_role = \"domain\"\nfacade_module = \"synthetic\"\n[dependencies]\ncore_base = { path = \"../../00_foundation/core_base\" }\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/03_domains/domain_synthetic/README.md"),
        "# domain_synthetic\n\nSynthetic domain models.\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/03_domains/domain_synthetic/src/lib.rs"),
        "pub fn synth() {}\n",
    )
    .unwrap();

    let template = format!(
        "# Overview\n\n{TOPOLOGY_BEGIN}\nstale\n{TOPOLOGY_END}\n\n{CATALOG_BEGIN}\nstale\n{CATALOG_END}\n"
    );
    let first = regenerate_overview_content(&temp, &template).expect("first pass");
    let second = regenerate_overview_content(&temp, &first).expect("second pass");
    let _ = fs::remove_dir_all(&temp);

    assert_eq!(first, second, "Generator output must be idempotent");
    assert!(first.contains("pkg_domain_synthetic[domain_synthetic]"));
    assert!(first.contains("pkg_domain_synthetic --> pkg_core_base"));
    assert!(first.contains("| `crates/03_domains/domain_synthetic` | Synthetic domain models | [domain_synthetic](../../crates/03_domains/domain_synthetic/README.md) |"));
}
