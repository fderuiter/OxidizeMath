#![cfg(all(test, target_arch = "wasm32"))]
#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
fn wasm_sim_worker_state_default_is_uninitialized() {
    assert_eq!(SimWorkerState::default(), SimWorkerState::Uninitialized);
}
