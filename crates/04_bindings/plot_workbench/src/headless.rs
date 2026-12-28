//! Headless `egui` frame execution for offscreen probes, exporters, and tests.

/// Runs one `egui` pass without a painter and discards the resulting texture deltas.
///
/// `egui` asserts that every [`egui::TexturesDelta`] is applied before it is dropped. Callers that
/// only inspect shapes, accessibility output, or persisted state have no painter to apply them to,
/// so this helper clears them explicitly. Use [`egui::Context::run_pass`] when textures are needed.
///
/// # Example
///
/// ```rust
/// let ctx = egui::Context::default();
/// let output = plot_workbench::headless::run(&ctx, egui::RawInput::default(), |ctx| {
///     ctx.root_ui(|ui| ui.label("Offscreen"));
/// });
/// assert!(output.textures_delta.is_empty());
/// assert!(!output.shapes.is_empty());
/// ```
pub fn run(
    ctx: &egui::Context,
    input: egui::RawInput,
    run_pass: impl FnMut(&egui::Context),
) -> egui::FullOutput {
    let mut output = ctx.run_pass(input, run_pass);
    output.textures_delta.clear();
    debug_assert!(output.textures_delta.is_empty());
    output
}

/// Runs one headless pass with `add_contents` shown inside a default [`egui::CentralPanel`].
///
/// # Example
///
/// ```rust
/// let ctx = egui::Context::default();
/// let output =
///     plot_workbench::headless::run_central(&ctx, egui::RawInput::default(), |ui| ui.label("Offscreen"));
/// assert!(!output.shapes.is_empty());
/// ```
pub fn run_central<R>(
    ctx: &egui::Context,
    input: egui::RawInput,
    mut add_contents: impl FnMut(&mut egui::Ui) -> R,
) -> egui::FullOutput {
    run(ctx, input, |ctx| {
        ctx.root_ui(|root_ui| egui::CentralPanel::default().show(root_ui, |ui| add_contents(ui)));
    })
}
