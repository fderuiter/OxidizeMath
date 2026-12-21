use super::{camel_to_screaming_snake, parse_ffi_types_rs, render_julia_abi};
use crate::gates::resolve_workspace_root;
use std::fs;

#[test]
fn parses_all_oxidize_ffi_enums_and_structs() {
    let root = resolve_workspace_root();
    let src = fs::read_to_string(root.join("crates/04_bindings/oxidize_ffi/src/types.rs"))
        .expect("read types.rs");
    let spec = parse_ffi_types_rs(&src).expect("parse types.rs");

    assert_eq!(spec.enums.len(), 3);
    assert_eq!(spec.enums[0].name, "OxidizeStatus");
    assert_eq!(spec.enums[0].variants.len(), 11);
    assert!(
        spec.enums[0]
            .variants
            .contains(&("InternalError".to_string(), 99))
    );

    assert_eq!(spec.enums[1].name, "OxidizeFitModel");
    assert_eq!(spec.enums[1].variants.len(), 9);

    assert_eq!(spec.enums[2].name, "OxidizeBoundaryCondition");
    assert_eq!(spec.enums[2].variants.len(), 3);

    assert_eq!(spec.structs.len(), 10);
    let rendered = render_julia_abi(&spec).expect("render julia abi");
    assert!(rendered.contains("const OXIDIZE_STATUS_INTERNAL_ERROR = Int32(99)"));
    assert!(rendered.contains("const OXIDIZE_FIT_MODEL_SINUSOIDAL = Int32(8)"));
    assert!(rendered.contains("const OXIDIZE_BOUNDARY_CONDITION_DIRICHLET = Int32(2)"));
    assert!(rendered.contains("struct OxidizeSliceF32"));
    assert!(rendered.contains("struct OxidizeMutSliceF32"));
    assert!(rendered.contains("struct OxidizeSliceUsize"));
    assert!(rendered.contains("struct OxidizeMutSliceUsize"));
    assert!(rendered.contains("struct OxidizeBatteryFitResult"));
    assert!(rendered.contains("struct OxidizeLossTriangleResult"));
    assert!(rendered.contains("valid_points::Csize_t"));
    assert!(rendered.contains("row_count::Csize_t"));
    assert!(rendered.contains("origin_years::Csize_t"));
}

#[test]
fn detects_enum_and_struct_mutations() {
    let root = resolve_workspace_root();
    let src = fs::read_to_string(root.join("crates/04_bindings/oxidize_ffi/src/types.rs"))
        .expect("read types.rs");
    let baseline = render_julia_abi(&parse_ffi_types_rs(&src).expect("baseline")).expect("render");

    let mutated = src.replace("InternalError = 99,", "InternalError = 100,");
    let after = render_julia_abi(&parse_ffi_types_rs(&mutated).expect("mutated")).expect("render");
    assert_ne!(baseline, after);
}

#[test]
fn converts_camel_case_to_screaming_snake() {
    assert_eq!(camel_to_screaming_snake("Ok"), "OK");
    assert_eq!(camel_to_screaming_snake("PowerLaw"), "POWER_LAW");
    assert_eq!(
        camel_to_screaming_snake("NotPositiveDefinite"),
        "NOT_POSITIVE_DEFINITE"
    );
    assert_eq!(
        camel_to_screaming_snake("OxidizeBoundaryCondition"),
        "OXIDIZE_BOUNDARY_CONDITION"
    );
}

#[test]
fn rejects_unknown_rust_field_types() {
    let bad = r#"
#[repr(i32)]
pub enum SampleEnum {
    Ok = 0,
}

#[repr(C)]
pub struct BadStruct {
    pub weird: UnsupportedType,
}
"#;
    let spec = parse_ffi_types_rs(bad).expect("parse");
    assert!(render_julia_abi(&spec).is_err());
}
