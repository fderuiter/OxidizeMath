//! Integration tests for checked `BoxSet::try_new`.

use domain_economics::economics::game_theory::equilibrium::{BoxSet, ConvexSet};
use domain_economics::error::GameTheoryError;
use engine_linalg::DenseVector as DVector;

#[test]
fn box_set_try_new_validates_bound_lengths_and_ordering() {
    assert_eq!(
        BoxSet::try_new(vec![0.0, 1.0], vec![1.0]),
        Err(GameTheoryError::BoundsDimensionMismatch {
            min_len: 2,
            max_len: 1,
        })
    );
    assert_eq!(
        BoxSet::try_new(vec![0.0, 2.0], vec![1.0, 1.0]),
        Err(GameTheoryError::InvalidBoxBounds {
            dimension: 1,
            min: 2.0,
            max: 1.0,
        })
    );

    let valid = BoxSet::try_new(vec![-1.0, 0.0], vec![1.0, 2.0]).expect("valid box");
    assert!(valid.contains(&DVector::from_vec(vec![0.0, 1.0])));
}
