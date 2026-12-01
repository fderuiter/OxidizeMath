use crate::latex_parser::MathOp;
use std::collections::HashSet;
use syn::visit::Visit;

struct RustOpVisitor {
    ops: HashSet<MathOp>,
}

impl RustOpVisitor {
    fn record_intrinsic(&mut self, ident_name: &str) {
        match ident_name {
            "powi" | "powf" | "powu" | "sqrt" | "exp" => {
                self.ops.insert(MathOp::Pow);
            }
            "mul_add" => {
                self.ops.insert(MathOp::Mul);
                self.ops.insert(MathOp::Add);
            }
            _ => {}
        }
    }
}

impl<'ast> Visit<'ast> for RustOpVisitor {
    fn visit_expr_binary(&mut self, node: &'ast syn::ExprBinary) {
        match node.op {
            syn::BinOp::Add(_) | syn::BinOp::AddAssign(_) => {
                self.ops.insert(MathOp::Add);
            }
            syn::BinOp::Sub(_) | syn::BinOp::SubAssign(_) => {
                self.ops.insert(MathOp::Sub);
            }
            syn::BinOp::Mul(_) | syn::BinOp::MulAssign(_) => {
                self.ops.insert(MathOp::Mul);
            }
            syn::BinOp::Div(_) | syn::BinOp::DivAssign(_) => {
                self.ops.insert(MathOp::Div);
            }
            _ => {}
        }
        syn::visit::visit_expr_binary(self, node);
    }

    fn visit_expr_unary(&mut self, node: &'ast syn::ExprUnary) {
        if let syn::UnOp::Neg(_) = node.op {
            self.ops.insert(MathOp::Sub);
        }
        syn::visit::visit_expr_unary(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        self.record_intrinsic(&node.method.to_string());
        syn::visit::visit_expr_method_call(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if let syn::Expr::Path(ref ep) = *node.func
            && let Some(last) = ep.path.segments.last()
        {
            self.record_intrinsic(&last.ident.to_string());
        }
        syn::visit::visit_expr_call(self, node);
    }
}

pub fn verify_block_semantic_integrity(latex_str: &str, block: &syn::Block) -> Result<(), String> {
    let latex_ops: HashSet<MathOp> = crate::latex_parser::parse_latex_math(latex_str)
        .into_iter()
        .collect();

    let mut visitor = RustOpVisitor {
        ops: HashSet::new(),
    };
    visitor.visit_block(block);

    for op in &latex_ops {
        if !visitor.ops.contains(op) {
            return Err(format!(
                "Missing operation in Rust implementation: expected {:?} based on LaTeX formula",
                op
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
pub fn verify_semantic_integrity(latex_str: &str, rust_fn: &syn::ItemFn) -> Result<(), String> {
    verify_block_semantic_integrity(latex_str, &rust_fn.block)
}

#[cfg(test)]
mod tests {
    use super::verify_semantic_integrity;

    #[test]
    fn test_verify_matching_operations() {
        let func: syn::ItemFn = syn::parse_quote! {
            fn compute(a: f64, b: f64, c: f64, d: f64) -> f64 {
                ((a * b + c - d) / 2.0).powi(2)
            }
        };
        let latex = r"$$\frac{a \times b + c - d}{2}^2$$";
        assert_eq!(verify_semantic_integrity(latex, &func), Ok(()));
    }

    #[test]
    fn test_verify_unary_negation_exponential_sqrt_mul_add_and_compound_assign() {
        let func: syn::ItemFn = syn::parse_quote! {
            fn decay(x: f64, k: f64) -> f64 {
                (-k * x).exp()
            }
        };
        assert_eq!(
            verify_semantic_integrity(r"$\exp(-k \cdot x)$", &func),
            Ok(())
        );
        assert_eq!(verify_semantic_integrity(r"$e^{-k * x}$", &func), Ok(()));

        let fma_sqrt: syn::ItemFn = syn::parse_quote! {
            fn step(mut acc: f64, a: f64, b: f64) -> f64 {
                acc -= 1.0;
                acc /= 2.0;
                a.mul_add(b, acc).sqrt()
            }
        };
        assert_eq!(
            verify_semantic_integrity(r"$\sqrt{\frac{a b + c - 1}{2}}$", &fma_sqrt),
            Ok(())
        );
    }

    #[test]
    fn test_rejects_bitxor_for_exponentiation_and_missing_ops() {
        let xor_fn: syn::ItemFn = syn::parse_quote! {
            fn bad_pow(x: u64) -> u64 {
                x ^ 2
            }
        };
        let xor_err = verify_semantic_integrity(r"$x^2$", &xor_fn).unwrap_err();
        assert!(xor_err.contains("Pow"));

        let func: syn::ItemFn = syn::parse_quote! {
            fn wrong_range(beat: f64, bw: f64) -> f64 {
                beat * bw
            }
        };
        let err = verify_semantic_integrity(r"$$\frac{f}{2 B}$$", &func).unwrap_err();
        assert!(err.contains("Missing operation in Rust implementation"));
        assert!(err.contains("Div"));
    }
}
