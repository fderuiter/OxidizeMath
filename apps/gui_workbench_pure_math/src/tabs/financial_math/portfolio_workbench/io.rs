#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::PortfolioCopulaWorkbenchTool;
use crate::accessibility::{announce_live_assertive_status, announce_live_status};
use crate::web_io::{spawn_open_file_dialog, OpenDialogConfig};
use eframe::egui;
pub use oxidizemath::finance::portfolio_io::CalibratedReturnsData;
#[cfg(test)]
pub use oxidizemath::finance::portfolio_io::{MAX_IMPORT_BYTES, MAX_IMPORT_ROWS};

const OPEN_RETURNS_CONFIG: OpenDialogConfig = OpenDialogConfig {
    filter_name: "Return Series (*.csv, *.json)",
    extensions: &["csv", "json"],
    accept: ".csv,.json,text/csv,application/json",
    read_error_prefix: "Failed to read return series file",
};

/// Parses a CSV or JSON return-series payload via `oxidizemath::finance::portfolio_io`.
pub fn parse_return_series_payload(
    filename: &str,
    raw: &str,
    dt: f64,
) -> Result<CalibratedReturnsData, String> {
    oxidizemath::finance::portfolio_io::parse_return_series_payload(filename, raw, dt)
        .map_err(|e| e.to_string())
}

impl PortfolioCopulaWorkbenchTool {
    /// `import_return_series_str` (a method).
    pub fn import_return_series_str(&mut self, filename: &str, raw: &str) -> Result<(), String> {
        let cal = parse_return_series_payload(filename, raw, self.state.ou_dt)?;
        self.state.assets = cal.assets;
        self.state.corr_upper = cal.corr_upper;
        self.state.rho = cal.mean_rho.clamp(
            super::state::PortfolioWorkbenchState::min_equicorrelation_for(
                self.state.assets.len().max(self.state.copula_legs),
            ),
            0.95,
        );
        if self.state.assets.len() >= 2 {
            self.state.copula_legs = self.state.assets.len();
        }
        if let Some((mu, theta, sigma)) = cal.summary.ou_calibrated {
            self.state.ou_mu = mu.clamp(-5.0, 5.0);
            self.state.ou_theta = theta.clamp(0.05, 20.0);
            self.state.ou_sigma = sigma.clamp(0.01, 5.0);
        }
        self.imported = Some(cal.summary);
        self.recalculate_all();
        Ok(())
    }

    pub(super) fn trigger_open_returns_dialog(&mut self) {
        spawn_open_file_dialog(self.open_rx.start(), OPEN_RETURNS_CONFIG, |path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("returns.csv")
                .to_string()
        });
    }

    pub(super) fn poll_io_channels(&mut self, ctx: &egui::Context) {
        if let Some(res) = self.open_rx.poll_with_repaint(ctx) {
            self.handle_open_result(ctx, res);
        }
        if let Some(res) = self.save_rx.poll_with_repaint(ctx) {
            match res {
                Ok(msg) => {
                    announce_live_status(ctx, &msg);
                    self.io_status = Some((msg, false));
                }
                Err(err) => {
                    announce_live_assertive_status(ctx, &err);
                    self.io_status = Some((err, true));
                }
            }
        }
    }

    fn handle_open_result(&mut self, ctx: &egui::Context, res: Result<(String, String), String>) {
        match res {
            Ok((name, content)) => match self.import_return_series_str(&name, &content) {
                Ok(()) => {
                    let rows = self.imported.as_ref().map_or(0, |s| s.row_count);
                    let msg = format!(
                        "Imported {rows} rows ({} assets) from {name}",
                        self.state.assets.len()
                    );
                    announce_live_status(ctx, &msg);
                    self.io_status = Some((msg, false));
                }
                Err(err) => {
                    announce_live_assertive_status(ctx, &err);
                    self.io_status = Some((err, true));
                }
            },
            Err(err) => {
                announce_live_assertive_status(ctx, &err);
                self.io_status = Some((err, true));
            }
        }
    }
}

// [cite:quantitative_finance]
