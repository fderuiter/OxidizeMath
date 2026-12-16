use super::*;

impl SpikeAnalysisTool {
    fn run_transport(&mut self, ui: &mut egui::Ui, render: bool) {
        let transport = PlaybackTransport::in_thread(
            "spike_analysis_transport",
            "Spike Train Analysis",
            self.is_running,
        );
        let action = if render {
            transport.show(ui)
        } else {
            transport.poll_headless(ui)
        };
        if let Some(action) = action {
            match action {
                PlaybackAction::Play => self.is_running = true,
                PlaybackAction::Pause => self.is_running = false,
                PlaybackAction::Step => self.step_once(),
                PlaybackAction::StepBack | PlaybackAction::ScrubTo(_) => {}
                PlaybackAction::Reset => self.reset(),
            }
        }
    }

    pub(super) fn draw_controls(&mut self, parent_ui: &mut egui::Ui) {
        let panel_id = crate::framework::scoped_panel_id(parent_ui, "spike_analysis_controls");
        crate::framework::PaneSidePanel::left(panel_id).show_inside_with_collapsed(
            parent_ui,
            self,
            |this, ui| {
                ui.heading("Configuration");
                ui.separator();

                ui.add(
                    egui::Slider::new(&mut this.input_current, 0.0..=50.0)
                        .text("Input Current (µA/cm²) - I_ext"),
                );

                if ui
                    .add(
                        egui::Slider::new(&mut this.spike_threshold, -50.0..=20.0)
                            .text("Spike Threshold (mV) - Threshold"),
                    )
                    .changed()
                {
                    for pt in &mut this.spike_plot_points {
                        pt.y = this.spike_threshold;
                    }
                }

                ui.separator();
                ui.add(
                    egui::Slider::new(&mut this.simulation_speed, 1..=100)
                        .text("Simulation Speed (steps/frame)"),
                );

                ui.separator();
                this.run_transport(ui, true);

                ui.separator();
                crate::audio::render_sonification_panel(
                    ui,
                    "spike_analysis",
                    &this.sonification,
                    !this.is_running && this.time <= 0.0,
                );
                ui.separator();
                this.draw_telemetry_labels(ui);
            },
            |this, ui| this.run_transport(ui, false),
        );
    }

    fn draw_telemetry_labels(&self, ui: &mut egui::Ui) {
        ui.label(format!("Time: {:.2} ms", self.time));
        ui.label(format!("Spikes Detected: {}", self.spike_times.len()));
        if let Some(last_isi) = self.isis.back() {
            ui.label(format!("Last ISI: {last_isi:.2} ms"));
        }
        let rate_hz = self.mean_firing_rate_hz();
        if rate_hz > 0.0 {
            let mean_isi = 1000.0 / rate_hz;
            ui.label(format!("Mean ISI: {mean_isi:.2} ms"));
            ui.label(format!("Firing Rate: {rate_hz:.2} Hz"));
        }
    }

    pub(super) fn mean_firing_rate_hz(&self) -> f64 {
        if self.isis.is_empty() {
            return 0.0;
        }
        let mean_isi = self.isis.iter().sum::<f64>() / (self.isis.len() as f64);
        if mean_isi > 1e-6 {
            1000.0 / mean_isi
        } else {
            0.0
        }
    }

    pub(super) fn draw_plots(&mut self, parent_ui: &mut egui::Ui) {
        let ctx = parent_ui.ctx().clone();
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            if self.is_running {
                self.step_simulation();
                ctx.request_repaint();
            }

            let height = ui.available_height() / 2.0;
            ui.push_id("voltage_trace", |ui| {
                Plot::new("voltage_plot")
                    .height(height)
                    .x_axis_label("Time (ms)")
                    .y_axis_label("Membrane Potential (mV)")
                    .show(ui, |plot_ui| {
                        let palette = crate::app::SemanticPalette::from_visuals(
                            &plot_ui.ctx().style().visuals,
                        );
                        if self.history_points.is_empty() {
                            plot_ui.line(
                                Line::new("Voltage", vec![[self.time, self.neuron.v()]])
                                    .color(palette.series_color(0)),
                            );
                        } else {
                            plot_ui.line(
                                Line::new("Voltage", &self.history_points[..])
                                    .color(palette.series_color(0)),
                            );
                        }
                        plot_ui.hline(
                            egui_plot::HLine::new("Threshold", self.spike_threshold)
                                .color(palette.error),
                        );
                        plot_ui.points(
                            Points::new("Spikes", &self.spike_plot_points[..])
                                .radius(3.0_f32)
                                .color(palette.success),
                        );
                    });
            });

            ui.separator();

            ui.push_id("isi_histogram", |ui| {
                let bar_color =
                    crate::app::SemanticPalette::from_visuals(ui.visuals()).series_color(5);
                Plot::new("isi_plot")
                    .x_axis_label("Inter-Spike Interval (ms)")
                    .y_axis_label("Count")
                    .show(ui, |plot_ui| {
                        if !self.isis.is_empty() {
                            let bars = self.compute_histogram(20);
                            plot_ui.bar_chart(
                                BarChart::new("ISI Distribution", bars).color(bar_color),
                            );
                        }
                    });
            });
        });
    }

    fn advance_dt_tick(&mut self) {
        let dt = 0.01;
        self.neuron.update(dt, self.input_current);
        let v = self.neuron.v();
        self.time += dt;

        if v >= self.spike_threshold && self.last_voltage < self.spike_threshold {
            self.spiked_in_frame = true;
            self.record_spike(self.time);
        }

        if (self.time * 10.0).round() % 1.0 == 0.0 {
            self.history_points.push(PlotPoint::new(self.time, v));
        }

        self.last_voltage = v;
        if self.history_points.len() > 20_000 {
            let excess = self.history_points.len() - 20_000;
            self.history_points.drain(0..excess);
        }
    }

    pub(crate) fn step_once(&mut self) {
        self.is_running = false;
        self.spiked_in_frame = false;
        let prev_v = self.last_voltage;
        self.advance_dt_tick();
        self.refresh_sonification(prev_v);
    }

    pub(super) fn step_simulation(&mut self) {
        self.spiked_in_frame = false;
        let prev_v = self.last_voltage;
        for _ in 0..self.simulation_speed {
            self.advance_dt_tick();
        }
        self.refresh_sonification(prev_v);
    }

    fn refresh_sonification(&mut self, frame_start_v: f64) {
        let cur_v = self.neuron.v();
        let ref_prev = if self.spiked_in_frame {
            self.spike_threshold - 5.0
        } else {
            frame_start_v
        };
        let ref_cur = if self.spiked_in_frame {
            cur_v.max(self.spike_threshold + 5.0)
        } else {
            cur_v
        };
        self.sonification = crate::audio::mappings::spike_analysis_frame(
            ref_cur,
            ref_prev,
            self.spike_threshold,
            self.mean_firing_rate_hz(),
        );
    }

    pub(super) fn record_spike(&mut self, time: f64) {
        if let Some(&last_spike_time) = self.spike_times.last() {
            let isi = time - last_spike_time;
            self.isis.push_back(isi);
        }
        self.spike_times.push(time);
        self.spike_plot_points
            .push(PlotPoint::new(time, self.spike_threshold));

        if self.isis.len() > 1000 {
            self.isis.pop_front();
        }
    }

    pub(super) fn reset(&mut self) {
        self.neuron = HodgkinHuxleyNeuron::new(-65.0);
        self.time = 0.0;
        self.history_points.clear();
        self.spike_times.clear();
        self.spike_plot_points.clear();
        self.isis.clear();
        self.last_voltage = -65.0;
        self.is_running = false;
        self.spiked_in_frame = false;
        self.sonification = crate::audio::SonificationFrame::silent();
    }

    fn compute_histogram(&self, num_bins: usize) -> Vec<Bar> {
        if self.isis.is_empty() {
            return Vec::new();
        }

        let (min_isi, max_isi) = self
            .isis
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &val| {
                (min.min(val), max.max(val))
            });

        if (max_isi - min_isi).abs() < 1e-6 {
            return vec![Bar::new(min_isi, self.isis.len() as f64).width(0.5)];
        }

        let bin_width = (max_isi - min_isi) / num_bins as f64;
        let mut counts = vec![0; num_bins];

        for &isi in &self.isis {
            let mut bin_idx = ((isi - min_isi) / bin_width).floor() as usize;
            if bin_idx >= num_bins {
                bin_idx = num_bins - 1;
            }
            counts[bin_idx] += 1;
        }

        counts
            .into_iter()
            .enumerate()
            .map(|(i, count)| {
                let center = min_isi + (i as f64 + 0.5) * bin_width;
                Bar::new(center, f64::from(count)).width(bin_width * 0.9)
            })
            .collect()
    }
}
