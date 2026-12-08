//! Validated `serde::Deserialize` implementation for [`CompiledExpr`] postfix bytecode.
// [cite:math_commons]

use super::{CompiledExpr, Instruction, verify_bytecode};
use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Deserializer};

#[derive(Deserialize)]
#[serde(rename = "CompiledExpr")]
struct CompiledExprWire {
    instructions: Vec<Instruction>,
    var_names: Vec<String>,
    axis_count: usize,
}

fn validate_wire(wire: &CompiledExprWire) -> Result<(), &'static str> {
    verify_bytecode(&wire.instructions, wire.var_names.len(), wire.axis_count)
        .map_err(|_| "CompiledExpr bytecode violates stack, local, or variable slot invariants")
}

impl<'de> Deserialize<'de> for CompiledExpr {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = CompiledExprWire::deserialize(deserializer)?;
        validate_wire(&wire).map_err(serde::de::Error::custom)?;
        Ok(Self {
            instructions: wire.instructions,
            var_names: wire.var_names,
            axis_count: wire.axis_count,
        })
    }
}
