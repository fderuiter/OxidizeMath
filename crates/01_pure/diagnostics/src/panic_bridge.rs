use crate::{DiagnosticEvent, Severity, current_thread_label, global_bus};
use std::collections::HashMap;
use std::panic::PanicHookInfo;
use std::sync::{Arc, Mutex, Once, OnceLock};

/// Structured fatal panic payload and source location captured by [`init_panic_hook`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PanicReport {
    /// Human-readable panic payload message.
    pub message: String,
    /// Source `file:line` location when available, or empty string.
    pub location: String,
    /// Optional name or identifier of the panicking thread.
    pub thread_name: Option<String>,
}

impl PanicReport {
    /// Extracts a [`PanicReport`] from a standard library [`PanicHookInfo`].
    #[must_use]
    pub(crate) fn from_panic_info(
        panic_info: &PanicHookInfo<'_>,
        thread_name: Option<String>,
    ) -> Self {
        let message = if let Some(s) = panic_info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = panic_info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "Unknown panic".to_string()
        };

        let location = panic_info
            .location()
            .map(|l| format!("{}:{}", l.file(), l.line()))
            .unwrap_or_default();

        Self {
            message,
            location,
            thread_name,
        }
    }

    /// Formats a concise human-readable panic summary including source `file:line` when available.
    #[must_use]
    pub fn summary(&self) -> String {
        if self.location.is_empty() {
            format!("Thread panicked: {}", self.message)
        } else {
            format!("Thread panicked at {}: {}", self.location, self.message)
        }
    }
}

/// Thread-safe synchronous callback invoked before a fatal panic aborts or unwinds.
pub type PanicBridgeFn = Arc<dyn Fn(&PanicReport) + Send + Sync + 'static>;

fn panic_bridges() -> &'static Mutex<Vec<PanicBridgeFn>> {
    static BRIDGES: OnceLock<Mutex<Vec<PanicBridgeFn>>> = OnceLock::new();
    BRIDGES.get_or_init(|| Mutex::new(Vec::new()))
}

/// Registers a synchronous panic bridge callback invoked before [`init_panic_hook`] delegates
/// to the default panic handler (and before WebAssembly `panic = "abort"` halts execution).
pub fn register_panic_bridge<F>(bridge: F)
where
    F: Fn(&PanicReport) + Send + Sync + 'static,
{
    let mut guard = match panic_bridges().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.push(Arc::new(bridge));
}

#[cfg(target_arch = "wasm32")]
fn forward_panic_to_browser_shell(report: &PanicReport) {
    use wasm_bindgen::{JsCast, JsValue};

    let global = js_sys::global();
    let Ok(boot) = js_sys::Reflect::get(&global, &JsValue::from_str("__mathExplorerBoot")) else {
        return;
    };
    if boot.is_null() || boot.is_undefined() {
        return;
    }
    let Ok(func_val) = js_sys::Reflect::get(&boot, &JsValue::from_str("recordFatalPanic")) else {
        return;
    };
    let Some(func) = func_val.dyn_ref::<js_sys::Function>() else {
        return;
    };
    let _ = func.call3(
        &boot,
        &JsValue::from_str(&report.message),
        &JsValue::from_str(&report.location),
        &JsValue::from_str(&report.summary()),
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn forward_panic_to_browser_shell(_report: &PanicReport) {}

/// Synchronously forwards `report` to the browser shell boundary (on `wasm32`), all registered
/// [`register_panic_bridge`] callbacks, and [`global_bus`] as a [`Severity::Fatal`] event.
pub fn dispatch_panic_report(report: &PanicReport) {
    forward_panic_to_browser_shell(report);

    let bridges: Vec<PanicBridgeFn> = match panic_bridges().lock() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    for bridge in &bridges {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            bridge(report);
        }));
    }

    let mut metadata = HashMap::new();
    metadata.insert("location".to_string(), report.location.clone());
    global_bus().emit(DiagnosticEvent {
        severity: Severity::Fatal,
        message: format!("Thread panicked: {}", report.message),
        metadata,
        thread_name: report.thread_name.clone(),
    });
}

/// Installs an idempotent process-wide panic hook that synchronously forwards [`PanicReport`]
/// diagnostics to the browser shell boundary, registered panic bridges, and [`global_bus`]
/// before delegating to the prior panic hook.
pub fn init_panic_hook() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic_info| {
            let report = PanicReport::from_panic_info(panic_info, current_thread_label());
            dispatch_panic_report(&report);
            default_hook(panic_info);
        }));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_panic_report_summary_and_bridge_dispatch() {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = Arc::clone(&captured);
        register_panic_bridge(move |report| {
            if report.message.contains("bridge_unit_marker") {
                captured_clone.lock().unwrap().push(report.clone());
            }
        });

        let bus_captured = Arc::new(Mutex::new(Vec::new()));
        let bus_clone = Arc::clone(&bus_captured);
        global_bus().register_listener(move |event| {
            if event.message.contains("bridge_unit_marker") {
                bus_clone.lock().unwrap().push(event.clone());
            }
        });

        let report = PanicReport {
            message: "bridge_unit_marker: singular jacobian".to_string(),
            location: "src/solver.rs:42".to_string(),
            thread_name: Some("sim-worker".to_string()),
        };
        assert_eq!(
            report.summary(),
            "Thread panicked at src/solver.rs:42: bridge_unit_marker: singular jacobian"
        );
        dispatch_panic_report(&report);

        let bridged = captured.lock().unwrap();
        assert_eq!(bridged.len(), 1);
        assert_eq!(bridged[0], report);

        let events = bus_captured.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].severity, Severity::Fatal);
        assert_eq!(
            events[0].metadata.get("location").map(String::as_str),
            Some("src/solver.rs:42")
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_init_panic_hook_captures_real_thread_panic_idempotently() {
        init_panic_hook();
        init_panic_hook();

        let observed = Arc::new(Mutex::new(Vec::new()));
        let observed_clone = Arc::clone(&observed);
        register_panic_bridge(move |report| {
            if report.message.contains("hook_thread_marker") {
                observed_clone.lock().unwrap().push(report.clone());
            }
        });

        let join = std::thread::Builder::new()
            .name("panic-test-thread".to_string())
            .spawn(|| {
                panic!("hook_thread_marker: step overflow");
            })
            .unwrap()
            .join();
        assert!(join.is_err());

        let reports = observed.lock().unwrap();
        assert_eq!(reports.len(), 1);
        assert!(reports[0].location.contains("panic_bridge.rs:"));
        assert_eq!(reports[0].thread_name.as_deref(), Some("panic-test-thread"));
    }

    #[cfg(target_arch = "wasm32")]
    mod wasm_tests {
        use super::*;
        use wasm_bindgen::JsValue;
        use wasm_bindgen::closure::Closure;
        use wasm_bindgen_test::wasm_bindgen_test;

        #[wasm_bindgen_test]
        fn test_wasm_panic_report_forwards_synchronously_to_boot_global() {
            let global = js_sys::global();
            let recorded = Arc::new(Mutex::new(Vec::<(String, String, String)>::new()));
            let recorded_clone = Arc::clone(&recorded);

            let cb = Closure::<dyn FnMut(String, String, String)>::new(
                move |msg: String, loc: String, summary: String| {
                    recorded_clone.lock().unwrap().push((msg, loc, summary));
                },
            );
            let boot = js_sys::Object::new();
            js_sys::Reflect::set(&boot, &JsValue::from_str("recordFatalPanic"), cb.as_ref())
                .unwrap();
            js_sys::Reflect::set(&global, &JsValue::from_str("__mathExplorerBoot"), &boot).unwrap();

            let report = PanicReport {
                message: "wasm trap test".to_string(),
                location: "apps/math_explorer_gui/src/main.rs:88".to_string(),
                thread_name: Some("main".to_string()),
            };
            dispatch_panic_report(&report);

            let _ =
                js_sys::Reflect::delete_property(&global, &JsValue::from_str("__mathExplorerBoot"));

            let items = recorded.lock().unwrap();
            assert_eq!(items.len(), 1);
            assert_eq!(items[0].0, "wasm trap test");
            assert_eq!(items[0].1, "apps/math_explorer_gui/src/main.rs:88");
            assert!(items[0].2.contains("wasm trap test"));
        }
    }
}
