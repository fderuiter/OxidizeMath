use proc_macro2::TokenStream;
use quote::quote;
use syn::visit::{self, Visit};
use syn::visit_mut::{self, VisitMut};

fn is_pure_arith_or_bitwise(op: &syn::BinOp) -> bool {
    use syn::BinOp::*;
    matches!(
        op,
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
    )
}

fn is_compound_assign(op: &syn::BinOp) -> bool {
    use syn::BinOp::*;
    matches!(
        op,
        AddAssign(_)
            | SubAssign(_)
            | MulAssign(_)
            | DivAssign(_)
            | RemAssign(_)
            | BitXorAssign(_)
            | BitAndAssign(_)
            | BitOrAssign(_)
            | ShlAssign(_)
            | ShrAssign(_)
    )
}

fn contains_expr_let(expr: &syn::Expr) -> bool {
    struct LetFinder(bool);
    impl<'ast> Visit<'ast> for LetFinder {
        fn visit_expr(&mut self, node: &'ast syn::Expr) {
            if self.0 {
                return;
            }
            match node {
                syn::Expr::Let(_) => self.0 = true,
                syn::Expr::Block(_) | syn::Expr::Closure(_) => {}
                _ => visit::visit_expr(self, node),
            }
        }
    }
    let mut finder = LetFinder(false);
    finder.visit_expr(expr);
    finder.0
}

fn expr_has_instrumentable_ops(expr: &syn::Expr) -> bool {
    struct AnyOpsFinder(bool);
    impl<'ast> Visit<'ast> for AnyOpsFinder {
        fn visit_item(&mut self, _node: &'ast syn::Item) {}
        fn visit_expr_binary(&mut self, node: &'ast syn::ExprBinary) {
            if is_pure_arith_or_bitwise(&node.op) || is_compound_assign(&node.op) {
                self.0 = true;
                return;
            }
            visit::visit_expr_binary(self, node);
        }
        fn visit_expr_index(&mut self, _node: &'ast syn::ExprIndex) {
            self.0 = true;
        }
    }
    let mut finder = AnyOpsFinder(false);
    finder.visit_expr(expr);
    finder.0
}

fn unwrap_parens(mut expr: &syn::Expr) -> &syn::Expr {
    while let syn::Expr::Paren(p) = expr {
        expr = &p.expr;
    }
    expr
}

fn strip_outer_parens(mut expr: syn::Expr) -> syn::Expr {
    while let syn::Expr::Paren(p) = expr {
        expr = *p.expr;
    }
    expr
}

fn wrap_expr_in_block(expr: &mut syn::Expr) {
    if matches!(expr, syn::Expr::Block(_)) {
        return;
    }
    let placeholder: syn::Expr = syn::parse_quote!(());
    let inner = strip_outer_parens(std::mem::replace(expr, placeholder));
    *expr = syn::parse_quote!({ #inner });
}

/// Pre-wraps short-circuit RHS operands, `match` arm bodies/guards, and `else if` branches with
/// conditional metrics into `Expr::Block` nodes within the current block.
struct BranchBlockWrapper;

impl VisitMut for BranchBlockWrapper {
    fn visit_item_mut(&mut self, _node: &mut syn::Item) {}

    fn visit_block_mut(&mut self, _node: &mut syn::Block) {
        // Child blocks are processed when `InjectorVisitor::visit_block_mut` descends into them.
    }

    fn visit_expr_closure_mut(&mut self, _node: &mut syn::ExprClosure) {
        // Closures are wrapped and instrumented in `InjectorVisitor::visit_expr_closure_mut`.
    }

    fn visit_expr_binary_mut(&mut self, node: &mut syn::ExprBinary) {
        visit_mut::visit_expr_binary_mut(self, node);
        if matches!(node.op, syn::BinOp::And(_) | syn::BinOp::Or(_))
            && !matches!(*node.right, syn::Expr::Block(_))
            && !contains_expr_let(&node.right)
            && expr_has_instrumentable_ops(&node.right)
        {
            wrap_expr_in_block(&mut node.right);
        }
    }

    fn visit_expr_match_mut(&mut self, node: &mut syn::ExprMatch) {
        self.visit_expr_mut(&mut node.expr);
        for arm in &mut node.arms {
            if let syn::Pat::Guard(ref mut pat_guard) = arm.pat {
                self.visit_expr_mut(&mut pat_guard.guard);
                if !matches!(*pat_guard.guard, syn::Expr::Block(_))
                    && !contains_expr_let(&pat_guard.guard)
                    && expr_has_instrumentable_ops(&pat_guard.guard)
                {
                    wrap_expr_in_block(&mut pat_guard.guard);
                }
            }
            if !matches!(*arm.body, syn::Expr::Block(_)) && expr_has_instrumentable_ops(&arm.body) {
                wrap_expr_in_block(&mut arm.body);
            } else {
                self.visit_expr_mut(&mut arm.body);
            }
        }
    }

    fn visit_expr_if_mut(&mut self, node: &mut syn::ExprIf) {
        self.visit_expr_mut(&mut node.cond);
        if let Some((_, ref mut else_expr)) = node.else_branch
            && let syn::Expr::If(ref mut else_if) = **else_expr
        {
            self.visit_expr_mut(&mut else_if.cond);
            let mut cond_counter = ExprCounter::default();
            cond_counter.visit_expr(&else_if.cond);
            if cond_counter.has_any() {
                wrap_expr_in_block(else_expr);
            } else {
                self.visit_expr_if_mut(else_if);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct ExprCounter {
    pub arithmetic: usize,
    pub loads: usize,
    pub stores: usize,
}

impl ExprCounter {
    fn has_any(&self) -> bool {
        self.arithmetic > 0 || self.loads > 0 || self.stores > 0
    }

    fn visit_assign_lhs(&mut self, lhs: &syn::Expr, is_compound: bool) {
        match unwrap_parens(lhs) {
            syn::Expr::Index(idx) => {
                if is_compound {
                    self.loads += 1;
                }
                self.stores += 1;
                self.visit_expr(&idx.expr);
                self.visit_expr(&idx.index);
            }
            syn::Expr::Field(fld) => {
                self.visit_assign_lhs(&fld.base, is_compound);
            }
            syn::Expr::Tuple(tup) => {
                for elem in &tup.elems {
                    self.visit_assign_lhs(elem, is_compound);
                }
            }
            syn::Expr::Array(arr) => {
                for elem in &arr.elems {
                    self.visit_assign_lhs(elem, is_compound);
                }
            }
            other => {
                self.visit_expr(other);
            }
        }
    }
}

impl<'ast> Visit<'ast> for ExprCounter {
    fn visit_item(&mut self, _node: &'ast syn::Item) {}

    fn visit_block(&mut self, _node: &'ast syn::Block) {
        // Nested blocks are instrumented independently by `InjectorVisitor::visit_block_mut`.
    }

    fn visit_expr_closure(&mut self, _node: &'ast syn::ExprClosure) {
        // Closure bodies execute on invocation, not at closure construction time.
    }

    fn visit_expr_if(&mut self, node: &'ast syn::ExprIf) {
        self.visit_expr(&node.cond);
    }

    fn visit_expr_match(&mut self, node: &'ast syn::ExprMatch) {
        self.visit_expr(&node.expr);
    }

    fn visit_expr_assign(&mut self, node: &'ast syn::ExprAssign) {
        self.visit_assign_lhs(&node.left, false);
        self.visit_expr(&node.right);
    }

    fn visit_expr_binary(&mut self, node: &'ast syn::ExprBinary) {
        if is_compound_assign(&node.op) {
            self.arithmetic += 1;
            self.visit_assign_lhs(&node.left, true);
            self.visit_expr(&node.right);
            return;
        }
        if is_pure_arith_or_bitwise(&node.op) {
            self.arithmetic += 1;
        }
        visit::visit_expr_binary(self, node);
    }

    fn visit_expr_index(&mut self, node: &'ast syn::ExprIndex) {
        self.loads += 1;
        visit::visit_expr_index(self, node);
    }
}

pub(super) struct InjectorVisitor {
    pub ve_path: TokenStream,
}

impl InjectorVisitor {
    fn build_metric_stmt(&self, counter: &ExprCounter) -> Option<syn::Stmt> {
        if !counter.has_any() {
            return None;
        }
        let ve_path = &self.ve_path;
        let mut calls = Vec::new();
        if counter.arithmetic > 0 {
            let arith = counter.arithmetic as u64;
            calls.push(quote! { #ve_path::metrics::increment_arithmetic(#arith); });
        }
        if counter.loads > 0 {
            let loads = counter.loads as u64;
            calls.push(quote! { #ve_path::metrics::increment_memory_loads(#loads); });
        }
        if counter.stores > 0 {
            let stores = counter.stores as u64;
            calls.push(quote! { #ve_path::metrics::increment_memory_stores(#stores); });
        }
        Some(syn::parse_quote! {
            if __ve_active {
                #(#calls)*
            }
        })
    }
}

impl VisitMut for InjectorVisitor {
    fn visit_item_mut(&mut self, _item: &mut syn::Item) {
        // Nested items have their own scope and do not capture `__ve_active`.
    }

    fn visit_expr_closure_mut(&mut self, closure: &mut syn::ExprClosure) {
        let should_instrument = expr_has_instrumentable_ops(&closure.body);
        if should_instrument && !matches!(*closure.body, syn::Expr::Block(_)) {
            wrap_expr_in_block(&mut closure.body);
        }
        visit_mut::visit_expr_closure_mut(self, closure);
        if should_instrument && let syn::Expr::Block(ref mut expr_block) = *closure.body {
            let ve_path = &self.ve_path;
            let bind_stmt: syn::Stmt = syn::parse_quote! {
                let __ve_active = #ve_path::metrics::is_verification_enabled();
            };
            let suppress_unused: syn::Stmt = syn::parse_quote! {
                let _ = __ve_active;
            };
            expr_block.block.stmts.insert(0, suppress_unused);
            expr_block.block.stmts.insert(0, bind_stmt);
        }
    }

    fn visit_block_mut(&mut self, block: &mut syn::Block) {
        let mut wrapper = BranchBlockWrapper;
        let mut new_stmts = Vec::new();
        for mut stmt in std::mem::take(&mut block.stmts) {
            wrapper.visit_stmt_mut(&mut stmt);

            let mut counter = ExprCounter::default();
            counter.visit_stmt(&stmt);
            if let Some(metric_stmt) = self.build_metric_stmt(&counter) {
                new_stmts.push(metric_stmt);
            }

            visit_mut::visit_stmt_mut(self, &mut stmt);
            new_stmts.push(stmt);
        }
        block.stmts = new_stmts;
    }
}
