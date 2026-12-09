//! Shared optional `--input` / `--output` flag support for `oxidize-cli` examples.

use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;

/// Parsed optional `--input` JSON payload, `--output` path, and `MATH_EXPLORER_SMOKE` flag.
pub struct ExampleIo {
    pub input: Option<Value>,
    pub output: Option<PathBuf>,
    pub smoke: bool,
}

impl ExampleIo {
    /// Parses optional `--input <json_path>` / `--output <path>` flags and `MATH_EXPLORER_SMOKE`.
    pub fn from_args() -> Self {
        let smoke = std::env::var("MATH_EXPLORER_SMOKE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut input = None;
        let mut output = None;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--input" | "-i" => {
                    i += 1;
                    if let Some(p) = args.get(i) {
                        let raw = fs::read_to_string(p).unwrap_or_else(|e| {
                            panic!("Failed reading --input `{p}`: {e}");
                        });
                        let val: Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
                            panic!("Invalid JSON in --input `{p}`: {e}");
                        });
                        input = Some(val);
                    }
                }
                "--output" | "-o" => {
                    i += 1;
                    if let Some(p) = args.get(i) {
                        output = Some(PathBuf::from(p));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        Self {
            input,
            output,
            smoke,
        }
    }

    /// Writes a JSON summary to `--output` when requested.
    pub fn finish(&self, example: &str, result: Value) {
        if let Some(path) = &self.output {
            let payload = json!({
                "example": example,
                "smoke": self.smoke,
                "input_provided": self.input.is_some(),
                "result": result,
            });
            let text = serde_json::to_string_pretty(&payload).expect("serialize example summary");
            fs::write(path, format!("{text}\n")).unwrap_or_else(|e| {
                panic!("Failed writing --output `{}`: {e}", path.display());
            });
        }
    }
}
