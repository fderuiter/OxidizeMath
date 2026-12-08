use super::ApiItem;
use super::traversal::{
    UseTarget, child_module_dir_for_file, flatten_use_tree, has_cfg_test, resolve_child_mod_file,
};
use oxidize_core::traceability::AstCache;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use syn::visit::Visit;

#[path = "facade_context.rs"]
mod facade_context;
#[path = "facade_errors.rs"]
mod facade_errors;
#[path = "facade_signatures.rs"]
mod facade_signatures;

pub(super) use facade_context::{
    FacadeContext, is_any_facade_pkg_file, is_facade_reachable_file, is_tier2_engine_file,
    split_api_key,
};
use facade_errors::check_crate_error_reexports;
#[cfg(test)]
use facade_signatures::parse_signature_ast_counted;
use facade_signatures::{ParsedSignatureMap, build_parsed_signatures_counted};

const REQUIRED_ROOT_EXPORTS: &[&str] = &[
    "ast",
    "constants",
    "diagnostics",
    "fit",
    "math_kernel",
    "math_types",
    "mesh",
    "nalgebra",
    "num_complex",
    "petgraph",
    "poi",
    "primitives",
    "pure_math",
    "rand",
    "registry",
    "rng",
    "series",
    "wigner",
];

#[rustfmt::skip]
const STD_AND_REEXPORTED_TYPES: &[&str] = &[
    // Core / std / serde types & traits
    "Add", "AddAssign", "Any", "Arc", "AsMut", "AsRef", "BTreeMap", "BTreeSet", "BinaryHeap",
    "Borrow", "BorrowMut", "Box", "BufRead", "BufReader", "BufWriter", "Cell", "Clone", "Cmp",
    "Copy", "Cow", "Debug", "Default", "Deref", "DerefMut", "Deserialize", "Deserializer",
    "Display", "Div", "DivAssign", "DoubleEndedIterator", "Drop", "Duration", "Eq", "Error",
    "ExactSizeIterator", "Extend", "File", "Fn", "FnMut", "FnOnce", "Formatter", "From",
    "FromIterator", "FromStr", "Future", "Hash", "HashMap", "HashSet", "Hasher", "Index",
    "IndexMut", "Instant", "Into", "IntoIterator", "IoError", "Iter", "IterMut", "Iterator",
    "LowerExp", "Mul", "MulAssign", "Mutex", "Neg", "NonZeroU32", "NonZeroU64", "NonZeroUsize",
    "Not", "OnceLock", "Option", "Ord", "Ordering", "Output", "PartialEq", "PartialOrd", "Path",
    "PathBuf", "Peekable", "PhantomData", "Pin", "Product", "Range", "RangeBounds",
    "RangeInclusive", "Rc", "Read", "Ref", "RefCell", "RefMut", "Rem", "RemAssign", "Result",
    "RwLock", "Seek", "Self", "Send", "Serialize", "Serializer", "Sized", "SliceIndex", "String",
    "Sub", "SubAssign", "Sum", "Sync", "SystemTime", "ToOwned", "ToString", "TryFrom", "TryInto",
    "TypeId", "UpperExp", "Vec", "VecDeque", "Write",
    // Re-exported crate types (nalgebra, num_complex, petgraph, rand)
    "Allocator", "Cholesky", "Complex", "Complex32", "Complex64", "ComplexField", "Const",
    "CsMatrix", "DMatrix", "DMatrixSlice", "DMatrixView", "DMatrixViewMut", "DVector",
    "DVectorSlice", "DVectorView", "DVectorViewMut", "Data", "DefaultAllocator", "DiGraph", "Dim",
    "DimMin", "DimName", "Directed", "Dyn", "EdgeIndex", "EdgeRef", "Field", "Graph",
    "IntoEdgeReferences", "IntoEdges", "IntoNeighbors", "IntoNodeIdentifiers", "Isometry2",
    "Isometry3", "LU", "Matrix", "Matrix2", "Matrix3", "Matrix4", "Matrix6", "MatrixView",
    "MatrixViewMut", "NodeIndex", "OMatrix", "OVector", "Owned", "Point2", "Point3", "QR",
    "RealField", "Rng", "RngCore", "Rotation2", "Rotation3", "RowDVector", "RowSVector",
    "RowVector2", "RowVector3", "RowVector4", "SMatrix", "SVD", "SVector", "Scalar",
    "SeedableRng", "SimdComplexField", "SimdRealField", "Storage", "StorageMut", "StdRng",
    "SymmetricEigen", "Translation2", "Translation3", "U1", "U2", "U3", "U4", "U6", "UnGraph",
    "Undirected", "Unit", "UnitComplex", "UnitQuaternion", "UnitVector3", "Vector2", "Vector3",
    "Vector4", "Vector6", "VectorView", "VectorViewMut", "VisitMap", "Visitable",
];

fn parse_exported_idents_in_file(path: &Path, cache: &mut AstCache) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let Some(ast) = cache.get_or_load_fs(path).and_then(|e| e.ast.as_ref()) else {
        return out;
    };
    for item in &ast.items {
        match item {
            syn::Item::Enum(e) if matches!(e.vis, syn::Visibility::Public(_)) => {
                out.insert(e.ident.to_string());
            }
            syn::Item::Struct(s) if matches!(s.vis, syn::Visibility::Public(_)) => {
                out.insert(s.ident.to_string());
            }
            syn::Item::Trait(t) if matches!(t.vis, syn::Visibility::Public(_)) => {
                out.insert(t.ident.to_string());
            }
            syn::Item::Type(ty) if matches!(ty.vis, syn::Visibility::Public(_)) => {
                out.insert(ty.ident.to_string());
            }
            syn::Item::Mod(m) if matches!(m.vis, syn::Visibility::Public(_)) => {
                out.insert(m.ident.to_string());
            }
            syn::Item::Use(u) if matches!(u.vis, syn::Visibility::Public(_)) => {
                for leaf in flatten_use_tree(&u.tree) {
                    if let Some(id) = leaf.exported_ident() {
                        out.insert(id.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn collect_pub_use_crates_in_items(
    items: &[syn::Item],
    module_dir: &Path,
    pub_use_crates: &mut BTreeSet<String>,
    child_files: &mut Vec<PathBuf>,
) {
    for item in items {
        match item {
            syn::Item::Use(u)
                if matches!(u.vis, syn::Visibility::Public(_)) && !has_cfg_test(&u.attrs) =>
            {
                for leaf in flatten_use_tree(&u.tree) {
                    let root_seg = leaf
                        .prefix
                        .first()
                        .map(String::as_str)
                        .or(match &leaf.target {
                            UseTarget::Name(n) => Some(n.as_str()),
                            UseTarget::Rename { ident, .. } => Some(ident.as_str()),
                            UseTarget::Glob => None,
                        });
                    if let Some(seg) = root_seg
                        && !matches!(seg, "crate" | "self" | "super")
                    {
                        pub_use_crates.insert(seg.to_string());
                    }
                }
            }
            syn::Item::Mod(m)
                if matches!(m.vis, syn::Visibility::Public(_)) && !has_cfg_test(&m.attrs) =>
            {
                if let Some((_, inline_items)) = &m.content {
                    let sub_dir = module_dir.join(m.ident.to_string());
                    collect_pub_use_crates_in_items(
                        inline_items,
                        &sub_dir,
                        pub_use_crates,
                        child_files,
                    );
                } else if let Some(child_path) =
                    resolve_child_mod_file(module_dir, &m.ident.to_string(), &m.attrs)
                {
                    child_files.push(child_path);
                }
            }
            _ => {}
        }
    }
}

fn collect_facade_pub_use_crates(
    workspace_root: &Path,
    facade_dir: &str,
    cache: &mut AstCache,
) -> BTreeSet<String> {
    let mut pub_use_crates = BTreeSet::new();
    let mut visited = BTreeSet::new();
    let mut worklist = vec![workspace_root.join(facade_dir).join("src/lib.rs")];
    while let Some(file_path) = worklist.pop() {
        if !visited.insert(file_path.clone()) {
            continue;
        }
        let mod_dir = child_module_dir_for_file(&file_path);
        let mut child_files = Vec::new();
        if let Some(ast) = cache
            .get_or_load_fs(&file_path)
            .and_then(|e| e.ast.as_ref())
        {
            collect_pub_use_crates_in_items(
                &ast.items,
                &mod_dir,
                &mut pub_use_crates,
                &mut child_files,
            );
        }
        worklist.extend(child_files);
    }
    pub_use_crates
}

fn check_root_facade_modules(
    ctx: &FacadeContext,
    workspace_root: &Path,
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    let facade_lib_rel = format!("{}/src/lib.rs", ctx.facade_dir);
    let root_exports = parse_exported_idents_in_file(&workspace_root.join(&facade_lib_rel), cache);
    for required in ["error", "prelude"] {
        if !root_exports.contains(required) {
            violations.push(format!(
                "Facade module gap: `{facade_lib_rel}` must declare `pub mod {required};`"
            ));
        }
    }
    for required in REQUIRED_ROOT_EXPORTS {
        if !root_exports.contains(*required) {
            violations.push(format!(
                "Facade re-export gap: `{facade_lib_rel}` must publicly re-export `{required}`"
            ));
        }
    }
    if ctx.has_manifest {
        let pub_use_crates = collect_facade_pub_use_crates(workspace_root, &ctx.facade_dir, cache);
        for foundation_pkg in &ctx.foundation_pkgs {
            if !root_exports.contains(foundation_pkg) || !pub_use_crates.contains(foundation_pkg) {
                violations.push(format!(
                    "Facade re-export gap: `{facade_lib_rel}` must publicly re-export foundation crate `{foundation_pkg}` via `pub use`"
                ));
            }
        }
        for engine_pkg in &ctx.engine_pkgs {
            if !root_exports.contains(engine_pkg) || !pub_use_crates.contains(engine_pkg) {
                violations.push(format!(
                    "Facade re-export gap: `{facade_lib_rel}` must publicly re-export engine crate `{engine_pkg}` via `pub use`"
                ));
            }
        }
        for (domain_pkg, mod_name) in &ctx.domain_facade_mods {
            if !root_exports.contains(mod_name) || !pub_use_crates.contains(domain_pkg) {
                violations.push(format!(
                    "Facade re-export gap: `{facade_lib_rel}` must expose domain crate `{domain_pkg}` (`{mod_name}`) via `pub use`"
                ));
            }
        }
    }
}

fn collect_exported_type_names(
    ctx: &FacadeContext,
    apis: &BTreeMap<String, Vec<ApiItem>>,
    parsed_sigs: &ParsedSignatureMap<'_>,
) -> BTreeSet<String> {
    let mut exported: BTreeSet<String> = STD_AND_REEXPORTED_TYPES
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    for (path, items) in apis {
        if !is_facade_reachable_file(ctx, path) {
            continue;
        }
        for api in items {
            if api.signature.starts_with("pub mod __doctest_facade") {
                continue;
            }
            if let Some(Some(file)) = parsed_sigs.get(api.signature.as_str()) {
                record_defined_or_reexported_ident(file, &mut exported);
            }
        }
    }
    exported
}

fn record_defined_or_reexported_ident(file: &syn::File, exported: &mut BTreeSet<String>) {
    for item in &file.items {
        match item {
            syn::Item::Struct(s) => {
                exported.insert(s.ident.to_string());
            }
            syn::Item::Enum(e) => {
                exported.insert(e.ident.to_string());
            }
            syn::Item::Union(u) => {
                exported.insert(u.ident.to_string());
            }
            syn::Item::Trait(t) => {
                exported.insert(t.ident.to_string());
            }
            syn::Item::Type(ty) => {
                exported.insert(ty.ident.to_string());
            }
            syn::Item::Use(u) => {
                for leaf in flatten_use_tree(&u.tree) {
                    match leaf.target {
                        UseTarget::Name(n) => {
                            exported.insert(n);
                        }
                        UseTarget::Rename { ident, alias } => {
                            exported.insert(ident);
                            exported.insert(alias);
                        }
                        UseTarget::Glob => {}
                    }
                }
            }
            _ => {}
        }
    }
}

#[derive(Default)]
struct SignatureTypeCollector {
    generics: BTreeSet<String>,
    referenced: BTreeSet<String>,
}

impl SignatureTypeCollector {
    fn add_generics(&mut self, generics: &syn::Generics) {
        for param in &generics.params {
            match param {
                syn::GenericParam::Type(tp) => {
                    self.generics.insert(tp.ident.to_string());
                }
                syn::GenericParam::Const(cp) => {
                    self.generics.insert(cp.ident.to_string());
                }
                syn::GenericParam::Lifetime(_) => {}
            }
        }
    }

    fn record_path(&mut self, path: &syn::Path) {
        if path.segments.len() >= 2
            && let Some(first) = path.segments.first()
            && (first.ident == "Self"
                || first.ident == "private"
                || first.ident == "sealed"
                || self.generics.contains(&first.ident.to_string()))
        {
            for seg in &path.segments {
                self.visit_path_arguments(&seg.arguments);
            }
            return;
        }
        if let Some(last) = path.segments.last() {
            let name = last.ident.to_string();
            if name.chars().next().is_some_and(char::is_uppercase)
                && !name
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
                && !self.generics.contains(&name)
            {
                self.referenced.insert(name);
            }
        }
        for seg in &path.segments {
            self.visit_path_arguments(&seg.arguments);
        }
    }
}

impl<'ast> Visit<'ast> for SignatureTypeCollector {
    fn visit_item_struct(&mut self, i: &'ast syn::ItemStruct) {
        self.add_generics(&i.generics);
        syn::visit::visit_item_struct(self, i);
    }

    fn visit_item_enum(&mut self, i: &'ast syn::ItemEnum) {
        self.add_generics(&i.generics);
        syn::visit::visit_item_enum(self, i);
    }

    fn visit_item_union(&mut self, i: &'ast syn::ItemUnion) {
        self.add_generics(&i.generics);
        syn::visit::visit_item_union(self, i);
    }

    fn visit_item_fn(&mut self, i: &'ast syn::ItemFn) {
        self.add_generics(&i.sig.generics);
        syn::visit::visit_signature(self, &i.sig);
    }

    fn visit_item_impl(&mut self, i: &'ast syn::ItemImpl) {
        self.add_generics(&i.generics);
        for item in &i.items {
            if let syn::ImplItem::Fn(m) = item {
                self.add_generics(&m.sig.generics);
            } else if let syn::ImplItem::Type(t) = item {
                self.add_generics(&t.generics);
            }
        }
        syn::visit::visit_item_impl(self, i);
    }

    fn visit_item_trait(&mut self, i: &'ast syn::ItemTrait) {
        self.add_generics(&i.generics);
        for item in &i.items {
            if let syn::TraitItem::Fn(m) = item {
                self.add_generics(&m.sig.generics);
            } else if let syn::TraitItem::Type(t) = item {
                self.add_generics(&t.generics);
            }
        }
        syn::visit::visit_item_trait(self, i);
    }

    fn visit_item_type(&mut self, i: &'ast syn::ItemType) {
        self.add_generics(&i.generics);
        syn::visit::visit_item_type(self, i);
    }

    fn visit_type_path(&mut self, i: &'ast syn::TypePath) {
        if i.qself.is_some() {
            syn::visit::visit_type_path(self, i);
            return;
        }
        self.record_path(&i.path);
    }

    fn visit_trait_bound(&mut self, i: &'ast syn::TraitBound) {
        self.record_path(&i.path);
    }
}

fn collect_unexported_signature_types(
    file: &syn::File,
    exported: &BTreeSet<String>,
) -> Vec<String> {
    if file.items.iter().any(|it| matches!(it, syn::Item::Use(_))) {
        return Vec::new();
    }
    let mut collector = SignatureTypeCollector::default();
    collector.visit_file(file);
    collector
        .referenced
        .into_iter()
        .filter(|name| !exported.contains(name))
        .collect()
}

#[cfg(test)]
pub(crate) fn check_facade_completeness_in_dir(
    workspace_root: &Path,
    apis: &BTreeMap<String, Vec<ApiItem>>,
) -> Vec<String> {
    let mut cache = AstCache::new();
    check_facade_completeness_in_dir_with_cache(workspace_root, apis, &mut cache)
}

pub(crate) fn check_facade_completeness_in_dir_with_cache(
    workspace_root: &Path,
    apis: &BTreeMap<String, Vec<ApiItem>>,
    cache: &mut AstCache,
) -> Vec<String> {
    let Some(ctx) = FacadeContext::from_workspace(workspace_root) else {
        return Vec::new();
    };

    let (parsed_sigs, _) = build_parsed_signatures_counted(&ctx, apis);
    let mut violations = Vec::new();
    check_root_facade_modules(&ctx, workspace_root, cache, &mut violations);
    check_crate_error_reexports(
        &ctx,
        workspace_root,
        apis,
        &parsed_sigs,
        cache,
        &mut violations,
    );

    let exported = collect_exported_type_names(&ctx, apis, &parsed_sigs);
    for (path, items) in apis {
        if !is_facade_reachable_file(&ctx, path) {
            continue;
        }
        for item in items {
            if item.signature.starts_with("pub mod __doctest_facade") {
                continue;
            }
            let Some(Some(file)) = parsed_sigs.get(item.signature.as_str()) else {
                continue;
            };
            for missing in collect_unexported_signature_types(file, &exported) {
                violations.push(format!(
                    "Un-reexported public signature type `{missing}` in `{path}`: `{}`",
                    item.signature
                ));
            }
        }
    }
    violations.sort();
    violations.dedup();
    violations
}

#[cfg(test)]
#[path = "facade_tests.rs"]
mod tests;
