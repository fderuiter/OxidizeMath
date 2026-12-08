use crate::framework::BrushStroke;
use std::sync::Arc;

/// Persisted spatial sculpt payload synchronized between `UnifiedSimTool` and worker models.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SculptStatePayload {
    /// RLE `[value, run_len]` pairs for 2D raster obstacle/cell masks.
    pub rle_mask: Vec<[u32; 2]>,
    /// Sparse `(index, value)` deltas for 1D potentials.
    pub sparse_potential: Vec<(u16, f64)>,
}

/// Enumeration of `SimCommand` variants.
pub enum SimCommand {
    /// `Start` variant.
    Start,
    /// `Pause` variant.
    Pause,
    /// `Step` variant.
    Step(usize),
    /// Rewinds the simulation by the requested step count via bounded checkpoint replay.
    StepBack(usize),
    /// Seeks deterministically to an exact step index within the retained checkpoint window.
    SeekStep(usize),
    /// `Reset` variant.
    Reset,
    /// `SetSpeed` variant.
    SetSpeed(usize),
    /// `TrainEpisodes` variant.
    TrainEpisodes(usize),
    /// `ApplyBrush` variant.
    ApplyBrush {
        /// `cx` field.
        cx: i32,
        /// `cy` field.
        cy: i32,
        /// `r` field.
        r: i32,
        /// `is_obstacle` field.
        is_obstacle: bool,
    },
    /// Applies a batch of raster brush cell coordinates with a tool-specific brush mode.
    ApplyBrushCells {
        /// Deduplicated `(x, y)` grid coordinates stamped by the brush stroke.
        cells: Vec<(usize, usize)>,
        /// Tool-specific brush mode index.
        mode: u8,
    },
    /// Applies an interpolated plot-space [`BrushStroke`] to the simulation field or obstacle mask.
    ApplyBrushStroke(BrushStroke),
    /// Synchronizes persisted [`SculptStatePayload`] state with the simulation worker model.
    SyncSculptState(SculptStatePayload),
    /// `ClearObstacles` variant.
    ClearObstacles,
    /// `Custom` variant.
    Custom(String),
}

impl SimCommand {
    /// Handles `name` (name).
    pub fn name(&self) -> &'static str {
        match self {
            Self::Start => "Start",
            Self::Pause => "Pause",
            Self::Step(_) => "Step",
            Self::StepBack(_) => "StepBack",
            Self::SeekStep(_) => "SeekStep",
            Self::Reset => "Reset",
            Self::SetSpeed(_) => "SetSpeed",
            Self::TrainEpisodes(_) => "TrainEpisodes",
            Self::ApplyBrush { .. } => "ApplyBrush",
            Self::ApplyBrushCells { .. } => "ApplyBrushCells",
            Self::ApplyBrushStroke(_) => "ApplyBrushStroke",
            Self::SyncSculptState(_) => "SyncSculptState",
            Self::ClearObstacles => "ClearObstacles",
            Self::Custom(_) => "Custom",
        }
    }
}

/// Struct representing `StateSnapshot`.
pub struct StateSnapshot {
    /// `width` field.
    pub width: usize,
    /// `height` field.
    pub height: usize,
    /// `pixels` field.
    pub pixels: Arc<std::sync::RwLock<Vec<eframe::egui::Color32>>>,
    /// `custom_data` field.
    pub custom_data: Vec<f64>,
    /// `structured_data` field.
    pub structured_data: Option<Box<dyn std::any::Any + Send>>,
    /// Acoustic synthesis parameters sampled at the current simulation step.
    pub sonification: crate::audio::SonificationFrame,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
/// Enumeration of `SimWorkerState` variants.
pub enum SimWorkerState {
    /// `Uninitialized` variant.
    #[default]
    Uninitialized,
    /// `Ready` variant.
    Ready,
    /// `Running` variant.
    Running,
    /// `Stepping` variant.
    Stepping,
    /// `Faulted` variant.
    Faulted,
    /// `Terminated` variant.
    Terminated,
}

impl SimWorkerState {
    /// Handles `is_running` (is running).
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running)
    }

    /// Handles `is_ready` (is ready).
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }

    /// Handles `is_stepping` (is stepping).
    pub fn is_stepping(&self) -> bool {
        matches!(self, Self::Stepping)
    }

    /// Handles `is_faulted` (is faulted).
    pub fn is_faulted(&self) -> bool {
        matches!(self, Self::Faulted)
    }

    /// Handles `is_terminated` (is terminated).
    pub fn is_terminated(&self) -> bool {
        matches!(self, Self::Terminated)
    }

    /// Handles `is_command_valid` (is command valid).
    pub fn is_command_valid(&self, cmd: &SimCommand) -> bool {
        match self {
            Self::Ready => !matches!(cmd, SimCommand::Pause),
            Self::Running => !matches!(
                cmd,
                SimCommand::Start
                    | SimCommand::Step(_)
                    | SimCommand::StepBack(_)
                    | SimCommand::TrainEpisodes(_)
            ),
            Self::Stepping => !matches!(
                cmd,
                SimCommand::Start
                    | SimCommand::Pause
                    | SimCommand::Step(_)
                    | SimCommand::StepBack(_)
                    | SimCommand::TrainEpisodes(_)
            ),
            Self::Faulted => matches!(cmd, SimCommand::Reset),
            Self::Uninitialized | Self::Terminated => false,
        }
    }
}

impl std::fmt::Display for SimWorkerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Uninitialized => write!(f, "Uninitialized"),
            Self::Ready => write!(f, "Ready"),
            Self::Running => write!(f, "Running"),
            Self::Stepping => write!(f, "Stepping"),
            Self::Faulted => write!(f, "Faulted"),
            Self::Terminated => write!(f, "Terminated"),
        }
    }
}

/// Lifecycle status event emitted by a background simulation worker thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerStatusEvent {
    /// Worker initialized and awaiting commands.
    Ready,
    /// Worker actively advancing simulation frames.
    Running,
    /// Worker executing a single requested step.
    Stepping,
    /// Worker paused while retaining current simulation state.
    Paused,
    /// Worker encountered an unrecoverable error message.
    Faulted(String),
    /// Worker loop exited cleanly.
    Terminated,
}

impl WorkerStatusEvent {
    /// Projects this worker event onto the corresponding [`SimWorkerState`].
    pub fn to_state(&self) -> SimWorkerState {
        match self {
            Self::Ready | Self::Paused => SimWorkerState::Ready,
            Self::Running => SimWorkerState::Running,
            Self::Stepping => SimWorkerState::Stepping,
            Self::Faulted(_) => SimWorkerState::Faulted,
            Self::Terminated => SimWorkerState::Terminated,
        }
    }
}

impl From<&WorkerStatusEvent> for SimWorkerState {
    fn from(event: &WorkerStatusEvent) -> Self {
        event.to_state()
    }
}

impl From<WorkerStatusEvent> for SimWorkerState {
    fn from(event: WorkerStatusEvent) -> Self {
        event.to_state()
    }
}

/// Enumeration of `SimCommandError` variants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimCommandError {
    /// `InvalidTransition` variant.
    InvalidTransition {
        /// `current_state` field.
        current_state: SimWorkerState,
        /// Struct representing `str`.
        command: &'static str,
    },
    /// `ChannelDisconnected` variant.
    ChannelDisconnected,
}

impl std::fmt::Display for SimCommandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTransition {
                current_state,
                command,
            } => {
                write!(
                    f,
                    "Invalid simulation command '{command}' in state {current_state}"
                )
            }
            Self::ChannelDisconnected => {
                write!(f, "Simulation worker channel disconnected")
            }
        }
    }
}

impl std::error::Error for SimCommandError {}
