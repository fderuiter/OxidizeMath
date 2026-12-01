use proc_macro2::TokenStream;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;

pub(crate) struct ExprCounter {
    pub(crate) arithmetic: usize,
    pub(crate) loads: usize,
}

impl<'ast> Visit<'ast> for ExprCounter {
    fn visit_expr_binary(&mut self, node: &'ast syn::ExprBinary) {
        use syn::BinOp::*;
        if matches!(
            node.op,
            Add(_)
                | Sub(_)
                | Mul(_)
                | Div(_)
                | Rem(_)
                | BitXor(_)
                | BitAnd(_)
                | BitOr(_)
                | Shl(_)
                | Shr(_)
                | AddAssign(_)
                | SubAssign(_)
                | MulAssign(_)
                | DivAssign(_)
                | RemAssign(_)
                | BitXorAssign(_)
                | BitAndAssign(_)
                | BitOrAssign(_)
                | ShlAssign(_)
                | ShrAssign(_)
        ) {
            self.arithmetic += 1;
        }
        syn::visit::visit_expr_binary(self, node);
    }

    fn visit_expr_index(&mut self, node: &'ast syn::ExprIndex) {
        self.loads += 1;
        syn::visit::visit_expr_index(self, node);
    }

    fn visit_block(&mut self, _node: &'ast syn::Block) {
        // Nested blocks are instrumented by InjectorVisitor::visit_block_mut.
    }

    fn visit_expr_closure(&mut self, _node: &'ast syn::ExprClosure) {
        // Closures are instrumented dynamically per invocation by InjectorVisitor::visit_expr_closure_mut.
    }

    fn visit_item(&mut self, _node: &'ast syn::Item) {
        // Nested items have their own scope and are not executed at item declaration time.
    }
}

pub(crate) struct InjectorVisitor {
    pub(crate) ve_path: TokenStream,
    pub(crate) in_closure: bool,
}

fn push_outer_metric_stmt(
    stmts: &mut Vec<syn::Stmt>,
    ve_path: &TokenStream,
    arith: u64,
    loads: u64,
) {
    if arith > 0 && loads > 0 {
        stmts.push(syn::parse_quote! {
            if __ve_active {
                #ve_path::metrics::increment_arithmetic(#arith);
                #ve_path::metrics::increment_memory_loads(#loads);
            }
        });
    } else if arith > 0 {
        stmts.push(syn::parse_quote! {
            if __ve_active {
                #ve_path::metrics::increment_arithmetic(#arith);
            }
        });
    } else if loads > 0 {
        stmts.push(syn::parse_quote! {
            if __ve_active {
                #ve_path::metrics::increment_memory_loads(#loads);
            }
        });
    }
}

fn push_closure_metric_stmts(
    stmts: &mut Vec<syn::Stmt>,
    ve_path: &TokenStream,
    arith: u64,
    loads: u64,
) {
    if arith > 0 {
        stmts.push(syn::parse_quote! {
            #ve_path::metrics::increment_arithmetic(#arith);
        });
    }
    if loads > 0 {
        stmts.push(syn::parse_quote! {
            #ve_path::metrics::increment_memory_loads(#loads);
        });
    }
}

impl VisitMut for InjectorVisitor {
    fn visit_item_mut(&mut self, _item: &mut syn::Item) {
        // Nested items have their own scope and do not capture `__ve_active`.
    }

    fn visit_expr_closure_mut(&mut self, closure: &mut syn::ExprClosure) {
        if !matches!(&*closure.body, syn::Expr::Block(_)) {
            let inner = &closure.body;
            *closure.body = syn::parse_quote!({ #inner });
        }
        let prev_in_closure = self.in_closure;
        self.in_closure = true;
        syn::visit_mut::visit_expr_closure_mut(self, closure);
        self.in_closure = prev_in_closure;
    }

    fn visit_block_mut(&mut self, block: &mut syn::Block) {
        let ve_path = self.ve_path.clone();
        let mut new_stmts = Vec::new();
        for mut stmt in std::mem::take(&mut block.stmts) {
            let mut counter = ExprCounter {
                arithmetic: 0,
                loads: 0,
            };
            counter.visit_stmt(&stmt);

            let arith = counter.arithmetic as u64;
            let loads = counter.loads as u64;
            if self.in_closure {
                push_closure_metric_stmts(&mut new_stmts, &ve_path, arith, loads);
            } else {
                push_outer_metric_stmt(&mut new_stmts, &ve_path, arith, loads);
            }

            syn::visit_mut::visit_stmt_mut(self, &mut stmt);
            new_stmts.push(stmt);
        }
        block.stmts = new_stmts;
    }
}
