// [cite:cs]
//! Distributed systems and queueing network models: open/closed Jackson networks,
//! bounded vector clocks, quorum systems, and Tier-1 queueing re-exports.

/// Open and closed Jackson queueing network solvers (traffic equations and MVA).
pub mod jackson;
/// Quorum systems: majority, grid, intersection/minimality checks, and availability.
pub mod quorum;
/// Bounded-size Lamport/Fidge-Mattern vector clocks for causal partial ordering.
pub mod vector_clock;

pub use jackson::{
    ClosedJacksonNetwork, ClosedJacksonSolution, OpenJacksonNetwork, OpenJacksonSolution,
};
pub use pure_math::pure_math::statistics::queueing::{
    ErlangBTrunk, Mg1Queue, MmcQueue, QueueingError,
};
pub use quorum::QuorumSystem;
pub use vector_clock::{CausalOrder, VectorClock};
