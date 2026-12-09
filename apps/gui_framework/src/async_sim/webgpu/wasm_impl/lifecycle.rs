//! `device.lost` and `uncapturederror` listener registration and one-way session retirement
//! for [`super::WasmWebGpuDispatcher`].

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]
use super::{GpuDevice, SharedDispatcherSlot, WebGpuDispatcherState};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::{prelude::*, JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;

pub(super) fn extract_js_error_message(val: &JsValue, fallback: &str) -> String {
    if let Some(s) = val.as_string().filter(|s| !s.trim().is_empty()) {
        return s;
    }
    if val.is_object() {
        for key in ["message", "reason"] {
            if let Ok(prop) = js_sys::Reflect::get(val, &JsValue::from_str(key)) {
                if let Some(s) = prop.as_string().filter(|s| !s.trim().is_empty()) {
                    return s;
                }
            }
        }
        if let Ok(err_obj) = js_sys::Reflect::get(val, &JsValue::from_str("error")) {
            if err_obj.is_object() {
                if let Ok(msg) = js_sys::Reflect::get(&err_obj, &JsValue::from_str("message")) {
                    if let Some(s) = msg.as_string().filter(|s| !s.trim().is_empty()) {
                        return s;
                    }
                }
            }
        }
    }
    fallback.to_string()
}

pub(super) fn retire_shared(shared: &Rc<RefCell<SharedDispatcherSlot>>, reason: impl Into<String>) {
    let reason_str = reason.into();
    let emit_warning = {
        let mut guard = shared.borrow_mut();
        let was_ready = guard.state == WebGpuDispatcherState::Ready;
        if let Some(mut ctx) = guard.ctx.take() {
            if let Some(cb) = ctx.on_uncaptured_error.take() {
                let _ = ctx
                    .device
                    .remove_event_listener("uncapturederror", cb.as_ref().unchecked_ref());
            }
            ctx.workspace.destroy_all();
        }
        guard.staging_in_flight = [false, false];
        guard.has_completed = false;
        guard.completed_len = 0;
        guard.state = WebGpuDispatcherState::Unavailable;
        if guard.fault_reason.is_none() {
            guard.fault_reason = Some(reason_str.clone());
        }
        if was_ready {
            guard.retired_from_ready = true;
            guard.pending_retirement_announcement =
                Some(format!("{reason_str}. Clamped to 48 cubed CPU fallback."));
        }
        was_ready
    };
    if emit_warning {
        oxidizemath::diagnostics::global_bus().emit(oxidizemath::diagnostics::DiagnosticEvent {
            severity: oxidizemath::diagnostics::Severity::Warning,
            message: format!(
                "WebGPU compute session retired ({reason_str}); clamped to 48³ CPU fallback."
            ),
            metadata: std::collections::HashMap::from([(
                "source".to_string(),
                "WasmWebGpuDispatcher".to_string(),
            )]),
            thread_name: None,
        });
    }
}

pub(super) fn attach_device_fault_listeners(
    device: &GpuDevice,
    shared: &Rc<RefCell<SharedDispatcherSlot>>,
) -> Option<Closure<dyn FnMut(JsValue)>> {
    let lost_val = device.lost();
    if let Ok(lost_promise) = lost_val.dyn_into::<js_sys::Promise>() {
        let shared_lost = Rc::clone(shared);
        wasm_bindgen_futures::spawn_local(async move {
            let reason = match JsFuture::from(lost_promise).await {
                Ok(info) => extract_js_error_message(&info, "WebGPU device lost"),
                Err(err) => extract_js_error_message(&err, "WebGPU device lost"),
            };
            retire_shared(&shared_lost, reason);
        });
    }

    let shared_err = Rc::clone(shared);
    let on_err = Closure::wrap(Box::new(move |ev: JsValue| {
        let reason = extract_js_error_message(&ev, "WebGPU uncaptured error");
        retire_shared(&shared_err, reason);
    }) as Box<dyn FnMut(JsValue)>);
    if device
        .add_event_listener("uncapturederror", on_err.as_ref().unchecked_ref())
        .is_ok()
    {
        Some(on_err)
    } else {
        None
    }
}
