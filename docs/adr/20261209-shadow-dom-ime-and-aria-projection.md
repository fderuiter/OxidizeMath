# Shadow DOM IME Composition Routing and Complete ARIA Projection

## Status

Accepted

## Context

In the WebAssembly `math_explorer_gui` runner (`apps/math_explorer_gui/src/web_runner/`), `AccessKitTreeAdapter::map_role_to_dom` omitted mappings for `Role::SpinButton`, `Role::ListBox`, `Role::ListBoxOption`, `Role::ScrollBar`, and `Role::TabPanel` and flattened `Role::ColumnHeader` and `Role::RowHeader` into `role="cell"`. Meanwhile, `ShadowDomA11yAdapter` in `a11y_dom.rs` omitted native HTML `disabled` synchronization and `tabindex` removal on disabled controls, left `role="alert"` and `role="status"` live regions with empty `textContent`, omitted `step="any"` on `<input type="range">` controls without an explicit step (causing fractional values to snap to integers), and left stale numeric attributes behind when unset. Finally, because `ShadowDomA11yAdapter::apply_update` keeps DOM focus on projected Shadow DOM text controls, `TextAgent::update_ime` returns early and no IME composition listeners ran for focused Shadow DOM `<input>` or `<textarea>` controls.

## Decision

1. **Complete WAI-ARIA role projection in `tree_adapter.rs`**:
   - Mapped `Role::SpinButton` (`role="spinbutton"`), `Role::ListBox` (`role="listbox"`), `Role::ListBoxOption` (`role="option"`), `Role::ScrollBar` (`role="scrollbar"`), `Role::Application` (`role="application"`), `Role::TabPanel` (`role="tabpanel"`), `Role::ColumnHeader` (`role="columnheader"`), and `Role::RowHeader` (`role="rowheader"`), preserving `ProjectedNode::selected`.
2. **Extract attribute/value synchronization to `a11y_dom_attrs.rs`**:
   - Split attribute, live-region text, numeric range, and geometry synchronization out of `a11y_dom.rs` into `a11y_dom_attrs.rs` to stay well below the 500-line file ceiling.
   - Synced native HTML `disabled` alongside `aria-disabled` on `button`, `input`, and `textarea` elements and removed `tabindex` when disabled.
   - Populated `textContent` on leaf `role="alert"` and `role="status"` elements from `node.value` or `node.label`.
   - Synced `min`, `max`, and `step` (defaulting to `step="any"` on `<input type="range">` when `numeric_value_step` is `None`) before writing numeric `.value`, and removed stale `aria-valuenow`, `aria-valuemin`, `aria-valuemax`, `min`, `max`, and `step` attributes when `None`.
3. **Delegated Shadow DOM IME composition routing**:
   - Attached delegated `compositionstart`, `compositionupdate`, and `compositionend` listeners on `#a11y_tree_root` in `a11y_dom_events.rs` using typed `web_sys::CompositionEvent`, dispatching `egui::Event::Ime` (`Enabled`, `Preedit`, `Commit`) and maintaining a shared `is_composing: Rc<Cell<bool>>` flag.
   - Cast Shadow DOM `input` events via `dyn_ref::<web_sys::InputEvent>()` to suppress premature `SetTextValue` actions whenever `is_composing` or `ev.is_composing()` is true.
   - Skipped `input.set_value` and `textarea.set_value` in `sync_text_control_value` while `is_composing` is true on the active Shadow DOM element, keeping `TextAgent::update_ime` intact as the canvas-only fallback.

## Consequences

- Screen readers receive accurate `listbox`/`option` selection, table header roles, spinbutton semantics, disabled state, and live `alert`/`status` announcements.
- Fractional sliders preserve precision with `step="any"` and spinbuttons respond to arrow/page keys with `Action::Increment` and `Action::Decrement`.
- International IME composition works seamlessly while DOM focus stays on projected Shadow DOM text controls without corrupting the composing buffer or regressing canvas-only `TextAgent` flows.
