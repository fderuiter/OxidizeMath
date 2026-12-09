//! # Sorting Algorithms
//!
//! A collection of classic and specialized sorting algorithms, instrumented to provide
//! operational statistics (comparisons, swaps, assignments).
//!
//! This module is designed not just to sort data, but to *teach* and *analyze* sorting behavior.
//! All algorithms return a [`SortingResult`](crate::cs::algorithms::sorting::SortingResult)
//! containing the sorted data and a [`SortingStats`](crate::cs::algorithms::sorting::SortingStats)
//! struct detailing performance metrics.
//!
//! ## Algorithm Comparison
//!
//! | Algorithm | Best Time | Avg Time | Worst Time | Space | Stable? | Constraints |
//! |-----------|-----------|----------|------------|-------|---------|-------------|
//! | [`bubble_sort`](crate::cs::algorithms::sorting::bubble_sort) | O(n) | O(n^2) | O(n^2) | O(1) | Yes | None |
//! | [`insertion_sort`](crate::cs::algorithms::sorting::insertion_sort) | O(n) | O(n^2) | O(n^2) | O(1) | Yes | None |
//! | [`heap_sort`](crate::cs::algorithms::sorting::heap_sort) | O(n log n) | O(n log n) | O(n log n) | O(1) | No | None |
//! | [`merge_sort`](crate::cs::algorithms::sorting::merge_sort) | O(n log n) | O(n log n) | O(n log n) | O(n) | Yes | None |
//! | [`quick_sort`](crate::cs::algorithms::sorting::quick_sort) | O(n log n) | O(n log n) | O(n^2) | O(log n) | No | None |
//! | [`radix_sort`](crate::cs::algorithms::sorting::radix_sort) | O(nk) | O(nk) | O(nk) | O(n+k) | Yes | `u64` only |
//!
//! *Note: k is the number of digits/bits.*
//!
//! ## Example
//!
//! ```rust
//! # use domain_cs::__doctest_facade as oxidizemath;
//! use oxidizemath::cs::algorithms::sorting::{merge_sort, SortingResult};
//!
//! let data = vec![5, 2, 9, 1, 5, 6];
//!
//! // Perform the sort
//! let result: SortingResult<i32> = merge_sort(&data);
//!
//! assert_eq!(result.sorted_data, vec![1, 2, 5, 5, 6, 9]);
//!
//! // Inspect the cost
//! println!("Comparisons: {}", result.stats.comparisons);
//! println!("Assignments: {}", result.stats.assignments);
//! ```

/// Divide-and-conquer sorting algorithms (`merge_sort`, `quick_sort`).
pub mod divide_conquer;
/// Quadratic comparison-based sorting algorithms (`bubble_sort`, `insertion_sort`).
pub mod elementary;
/// In-place binary-heap `heap_sort` implementation.
pub mod heap;
/// Non-comparative linear-time `radix_sort` over unsigned integers.
pub mod linear;
/// Operational comparison, swap, and assignment counters (`SortingStats`, `SortingResult`).
pub mod stats;
/// Generic `Sorter` strategy trait.
pub mod strategy;
/// Information-theoretic $\log_2(n!)$ lower bounds and Stirling approximations.
pub mod theory;

pub use divide_conquer::{MergeSorter, QuickSorter, merge_sort, quick_sort};
pub use elementary::{BubbleSorter, InsertionSorter, bubble_sort, insertion_sort};
pub use heap::{HeapSorter, heap_sort};
pub use linear::{RadixSorter, radix_sort};
pub use stats::{SortingResult, SortingStats};
pub use strategy::Sorter;
pub use theory::{information_theoretic_bound, stirling_approximation_ln_factorial};

// [cite:algorithmic_information_rust]
