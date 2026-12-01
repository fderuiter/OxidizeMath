//! Zero-allocation `#![no_std]` root-preserving diagnostic visitor and stack summary.

use crate::{Diagnostic, DiagnosticVisitor};
use core::fmt::{self, Write};

/// Maximum number of causal `"code"` layers retained on the stack by [`StackDiagnosticSummary`].
pub const MAX_DIAGNOSTIC_CHAIN_DEPTH: usize = 8;

/// Maximum inline UTF-8 byte capacity per diagnostic code or type identifier on the stack.
const INLINE_STR_CAP: usize = 64;

#[derive(Copy, Clone, PartialEq, Eq)]
struct InlineStr {
    bytes: [u8; INLINE_STR_CAP],
    len: u8,
}

impl InlineStr {
    #[inline]
    const fn empty() -> Self {
        Self {
            bytes: [0_u8; INLINE_STR_CAP],
            len: 0,
        }
    }

    #[inline]
    fn from_str_lossy_boundary(value: &str) -> Self {
        let mut cap = value.len().min(INLINE_STR_CAP);
        while cap > 0 && !value.is_char_boundary(cap) {
            cap -= 1;
        }
        let mut bytes = [0_u8; INLINE_STR_CAP];
        bytes[..cap].copy_from_slice(&value.as_bytes()[..cap]);
        Self {
            bytes,
            len: cap as u8,
        }
    }

    #[inline]
    fn as_str(&self) -> Option<&str> {
        if self.len == 0 {
            None
        } else {
            core::str::from_utf8(&self.bytes[..usize::from(self.len)]).ok()
        }
    }
}

impl fmt::Debug for InlineStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.as_str(), f)
    }
}

struct InlineFmtBuf {
    bytes: [u8; INLINE_STR_CAP],
    len: usize,
}

impl InlineFmtBuf {
    #[inline]
    const fn new() -> Self {
        Self {
            bytes: [0_u8; INLINE_STR_CAP],
            len: 0,
        }
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

impl Write for InlineFmtBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let rem = INLINE_STR_CAP.saturating_sub(self.len);
        if rem == 0 {
            return Ok(());
        }
        let mut take = s.len().min(rem);
        while take > 0 && !s.is_char_boundary(take) {
            take -= 1;
        }
        self.bytes[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

/// Fixed-size `Copy` `#![no_std]` summary of root, intermediate, and outer diagnostic metadata.
///
/// Mirrors the root-preservation semantics of `Diagnostic::metadata()` without requiring `std`
/// or `alloc`:
/// - [`Self::code`] returns the innermost root `"code"` (`chain_code(0)`).
/// - [`Self::wrapper_code`] returns the outermost wrapper `"code"` when at least two codes were emitted.
/// - [`Self::chain_code`] indexes ordered causal codes from root (`0`) through middle (`1..len-1`) to outer (`len-1`).
/// - [`Self::error_type`] returns the outermost `"error_type"`, while [`Self::root_error_type`] retains the innermost type when wrapped.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StackDiagnosticSummary {
    chain_codes: [InlineStr; MAX_DIAGNOSTIC_CHAIN_DEPTH],
    chain_len: u8,
    overflow_wrapper_code: InlineStr,
    error_type: InlineStr,
    root_error_type: InlineStr,
    umbrella_type: InlineStr,
    field_count: usize,
}

impl Default for StackDiagnosticSummary {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl StackDiagnosticSummary {
    /// Creates an empty stack diagnostic summary.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            chain_codes: [InlineStr::empty(); MAX_DIAGNOSTIC_CHAIN_DEPTH],
            chain_len: 0,
            overflow_wrapper_code: InlineStr::empty(),
            error_type: InlineStr::empty(),
            root_error_type: InlineStr::empty(),
            umbrella_type: InlineStr::empty(),
            field_count: 0,
        }
    }

    /// Returns the innermost root diagnostic `"code"`, if any `"code"` field was visited.
    #[inline]
    #[must_use]
    pub fn code(&self) -> Option<&str> {
        if self.chain_len == 0 {
            None
        } else {
            self.chain_codes[0].as_str()
        }
    }

    /// Returns the outermost wrapper `"code"` when two or more causal `"code"` layers were visited.
    #[inline]
    #[must_use]
    pub fn wrapper_code(&self) -> Option<&str> {
        let len = usize::from(self.chain_len);
        if len < 2 {
            None
        } else if self.overflow_wrapper_code.len > 0 {
            self.overflow_wrapper_code.as_str()
        } else {
            self.chain_codes[len - 1].as_str()
        }
    }

    /// Returns the number of retained causal `"code"` entries (`0..=MAX_DIAGNOSTIC_CHAIN_DEPTH`).
    #[inline]
    #[must_use]
    pub const fn chain_len(&self) -> usize {
        self.chain_len as usize
    }

    /// Returns the causal `"code"` at `index` (`0` = root, `chain_len() - 1` = outermost retained).
    #[inline]
    #[must_use]
    pub fn chain_code(&self, index: usize) -> Option<&str> {
        if index < usize::from(self.chain_len) {
            self.chain_codes[index].as_str()
        } else {
            None
        }
    }

    /// Returns the outermost `"error_type"` recorded during traversal.
    #[inline]
    #[must_use]
    pub fn error_type(&self) -> Option<&str> {
        self.error_type.as_str()
    }

    /// Returns the innermost `"error_type"` when wrapped by one or more outer error layers.
    #[inline]
    #[must_use]
    pub fn root_error_type(&self) -> Option<&str> {
        self.root_error_type.as_str()
    }

    /// Returns the outermost `"umbrella_type"` recorded by crate/facade umbrella enums, if any.
    #[inline]
    #[must_use]
    pub fn umbrella_type(&self) -> Option<&str> {
        self.umbrella_type.as_str()
    }

    /// Returns the total number of structured fields visited across all causal layers.
    #[inline]
    #[must_use]
    pub const fn field_count(&self) -> usize {
        self.field_count
    }

    fn record_kv(&mut self, key: &str, value: &str) {
        self.field_count += 1;
        if value.is_empty() {
            return;
        }
        match key {
            "code" => {
                let encoded = InlineStr::from_str_lossy_boundary(value);
                let idx = usize::from(self.chain_len);
                if idx < MAX_DIAGNOSTIC_CHAIN_DEPTH {
                    self.chain_codes[idx] = encoded;
                    self.chain_len += 1;
                } else {
                    self.overflow_wrapper_code = encoded;
                }
            }
            "error_type" => {
                let encoded = InlineStr::from_str_lossy_boundary(value);
                if self.error_type.len > 0 && self.root_error_type.len == 0 {
                    self.root_error_type = self.error_type;
                }
                self.error_type = encoded;
            }
            "umbrella_type" => {
                self.umbrella_type = InlineStr::from_str_lossy_boundary(value);
            }
            _ => {}
        }
    }
}

/// Zero-allocation `#![no_std]` [`DiagnosticVisitor`] preserving root, middle, and outer codes.
///
/// # Example
/// ```rust
/// use math_diagnostics::{Diagnostic, DiagnosticVisitor, RootPreservingVisitor};
///
/// #[derive(Debug)]
/// struct WrappedError;
/// impl core::fmt::Display for WrappedError {
///     fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
///         f.write_str("wrapped")
///     }
/// }
/// impl core::error::Error for WrappedError {}
/// impl Diagnostic for WrappedError {
///     fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
///         visitor.record_str("error_type", "LinalgError");
///         visitor.record_str("code", "LINALG-004");
///         visitor.record_str("error_type", "FitError");
///         visitor.record_str("code", "MATH-FIT-006");
///     }
/// }
///
/// let mut visitor = RootPreservingVisitor::new();
/// WrappedError.visit_fields(&mut visitor);
/// let summary = visitor.summary();
/// assert_eq!(summary.code(), Some("LINALG-004"));
/// assert_eq!(summary.wrapper_code(), Some("MATH-FIT-006"));
/// assert_eq!(summary.root_error_type(), Some("LinalgError"));
/// assert_eq!(summary.error_type(), Some("FitError"));
/// ```
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RootPreservingVisitor {
    summary: StackDiagnosticSummary,
}

impl RootPreservingVisitor {
    /// Creates an empty zero-allocation root-preserving visitor.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            summary: StackDiagnosticSummary::new(),
        }
    }

    /// Returns a `Copy` snapshot of the accumulated [`StackDiagnosticSummary`].
    #[inline]
    #[must_use]
    pub const fn summary(&self) -> StackDiagnosticSummary {
        self.summary
    }

    /// Consumes the visitor and returns the accumulated [`StackDiagnosticSummary`].
    #[inline]
    #[must_use]
    pub const fn into_summary(self) -> StackDiagnosticSummary {
        self.summary
    }

    /// Returns the innermost root diagnostic `"code"`, if present.
    #[inline]
    #[must_use]
    pub fn code(&self) -> Option<&str> {
        self.summary.code()
    }

    /// Returns the outermost wrapper `"code"` when at least two `"code"` layers were visited.
    #[inline]
    #[must_use]
    pub fn wrapper_code(&self) -> Option<&str> {
        self.summary.wrapper_code()
    }

    /// Returns the number of retained causal `"code"` layers.
    #[inline]
    #[must_use]
    pub const fn chain_len(&self) -> usize {
        self.summary.chain_len()
    }

    /// Returns the causal `"code"` at `index` (`0` = root).
    #[inline]
    #[must_use]
    pub fn chain_code(&self, index: usize) -> Option<&str> {
        self.summary.chain_code(index)
    }

    /// Returns the outermost `"error_type"` recorded during traversal.
    #[inline]
    #[must_use]
    pub fn error_type(&self) -> Option<&str> {
        self.summary.error_type()
    }

    /// Returns the innermost `"error_type"` when wrapped by one or more outer error layers.
    #[inline]
    #[must_use]
    pub fn root_error_type(&self) -> Option<&str> {
        self.summary.root_error_type()
    }

    /// Returns the outermost `"umbrella_type"` recorded during traversal, if any.
    #[inline]
    #[must_use]
    pub fn umbrella_type(&self) -> Option<&str> {
        self.summary.umbrella_type()
    }

    /// Returns the total number of structured fields visited.
    #[inline]
    #[must_use]
    pub const fn field_count(&self) -> usize {
        self.summary.field_count()
    }
}

impl DiagnosticVisitor for RootPreservingVisitor {
    #[inline]
    fn record_str(&mut self, key: &str, value: &str) {
        self.summary.record_kv(key, value);
    }

    fn record_display(&mut self, key: &str, value: &dyn fmt::Display) {
        if matches!(key, "code" | "error_type" | "umbrella_type") {
            let mut buf = InlineFmtBuf::new();
            let _ = write!(&mut buf, "{value}");
            self.summary.record_kv(key, buf.as_str());
        } else {
            self.summary.field_count += 1;
        }
    }
}

/// Collects a zero-allocation [`StackDiagnosticSummary`] from `diagnostic` on the stack.
#[inline]
#[must_use]
pub fn summarize_diagnostic<D: Diagnostic + ?Sized>(diagnostic: &D) -> StackDiagnosticSummary {
    let mut visitor = RootPreservingVisitor::new();
    diagnostic.visit_fields(&mut visitor);
    visitor.into_summary()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct ThreeLayerDiagnostic;

    impl fmt::Display for ThreeLayerDiagnostic {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("outer layer failure")
        }
    }

    impl core::error::Error for ThreeLayerDiagnostic {}

    impl Diagnostic for ThreeLayerDiagnostic {
        fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
            visitor.record_str("error_type", "ArenaError");
            visitor.record_str("code", "MEM-003");
            visitor.record_str("description", "insufficient arena capacity");
            visitor.record_str("error_type", "LinalgError");
            visitor.record_str("code", "LINALG-007");
            visitor.record_str("description", "linalg arena failure");
            visitor.record_str("error_type", "FitError");
            visitor.record_str("code", "MATH-FIT-006");
            visitor.record_display("description", self);
            visitor.record_str("umbrella_type", "Error");
        }
    }

    #[test]
    fn stack_summary_is_copy_and_retains_three_layer_chain() {
        let summary = summarize_diagnostic(&ThreeLayerDiagnostic);
        let copied = summary;
        assert_eq!(summary, copied);
        assert_eq!(copied.code(), Some("MEM-003"));
        assert_eq!(copied.wrapper_code(), Some("MATH-FIT-006"));
        assert_eq!(copied.chain_len(), 3);
        assert_eq!(copied.chain_code(0), Some("MEM-003"));
        assert_eq!(copied.chain_code(1), Some("LINALG-007"));
        assert_eq!(copied.chain_code(2), Some("MATH-FIT-006"));
        assert_eq!(copied.chain_code(3), None);
        assert_eq!(copied.root_error_type(), Some("ArenaError"));
        assert_eq!(copied.error_type(), Some("FitError"));
        assert_eq!(copied.umbrella_type(), Some("Error"));
        assert_eq!(copied.field_count(), 10);
    }

    #[cfg(feature = "std")]
    #[test]
    fn root_preserving_visitor_allocates_zero_bytes_and_matches_std_metadata() {
        let (summary, _metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
            let mut visitor = RootPreservingVisitor::new();
            ThreeLayerDiagnostic.visit_fields(&mut visitor);
            visitor.summary()
        });
        let meta = ThreeLayerDiagnostic.metadata();
        assert_eq!(summary.code(), meta.get("code").map(String::as_str));
        assert_eq!(
            summary.wrapper_code(),
            meta.get("wrapper_code").map(String::as_str)
        );
        assert_eq!(
            summary.chain_code(0),
            meta.get("chain_code_0").map(String::as_str)
        );
        assert_eq!(
            summary.chain_code(1),
            meta.get("chain_code_1").map(String::as_str)
        );
        assert_eq!(
            summary.chain_code(2),
            meta.get("chain_code_2").map(String::as_str)
        );
        assert_eq!(
            summary.root_error_type(),
            meta.get("root_error_type").map(String::as_str)
        );
        assert_eq!(
            summary.error_type(),
            meta.get("error_type").map(String::as_str)
        );
    }
}
