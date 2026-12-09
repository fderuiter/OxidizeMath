//! General-purpose instrumented algorithms for Computer Science (`sorting`).
//!
//! # Example
//!
//! ```rust
//! # use domain_cs::__doctest_facade as oxidizemath;
//! use oxidizemath::cs::algorithms::sorting::{information_theoretic_bound, radix_sort};
//!
//! let sorted = radix_sort(&[42_u64, 7, 19, 3]);
//! assert_eq!(sorted.sorted_data, vec![3, 7, 19, 42]);
//! assert!(information_theoretic_bound(4) >= 0.0);
//! ```

/// Instrumented sorting algorithms and information-theoretic lower bounds.
pub mod sorting;

// [cite:algorithms]
