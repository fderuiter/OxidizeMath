use super::*;

impl Default for CodingLabTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn default() -> Self {
        Self {
            mode: CodingMode::ReedSolomon,
            payload: "OxidizeMath-CS".into(),
            hamming_nibble: 0x0A,
            flip_bit_mask: 0x10,
            rs_nsym: 6,
            rs_errors: 2,
            ldpc_snr_db: 2.5,
            ldpc_max_iters: 20,
            scratch: CsScratch::with_capacity(SCRATCH_BYTES),
        }
    }
}
