use crate::{
    CsrError, GridBoundary, ScalarWorkspace, StepSize, csr_count_undirected_edges,
    csr_mean_active_degree, csr_prefix_sum_and_cursors, symmetric_neumann_axis_neighbors,
    validate_csr_slices, validate_csr_structure, validate_grid_spacing_2d,
};

#[test]
fn test_grid_boundary_1d_2d_3d_sampling_and_resolution() {
    let u1d = [10.0_f64, 20.0, 30.0];
    assert_eq!(
        GridBoundary::Periodic.sample_1d(&u1d, 3, 0),
        (30.0, 10.0, 20.0)
    );
    assert_eq!(
        GridBoundary::Neumann.sample_1d(&u1d, 3, 0),
        (10.0, 10.0, 20.0)
    );
    assert_eq!(
        GridBoundary::SymmetricNeumann.sample_1d(&u1d, 3, 0),
        (20.0, 10.0, 20.0)
    );
    assert_eq!(
        GridBoundary::Dirichlet(99.0).sample_1d(&u1d, 3, 0),
        (99.0, 99.0, 20.0)
    );

    assert_eq!(symmetric_neumann_axis_neighbors(0, 4), (1, 1));
    assert_eq!(symmetric_neumann_axis_neighbors(3, 4), (2, 2));
    assert_eq!(symmetric_neumann_axis_neighbors(0, 1), (0, 0));

    assert_eq!(
        GridBoundary::<f64>::Neumann.resolve_2d_index(-1, 0, 3, 3),
        Some(0)
    );
    assert_eq!(
        GridBoundary::<f64>::Periodic.resolve_2d_index(-1, 0, 3, 3),
        Some(2)
    );

    let u2d = [1.0_f64, 2.0, 3.0, 4.0];
    let (c, l, r, u, d) = GridBoundary::Periodic.sample_2d(&u2d, 2, 2, 0, 0);
    assert_eq!((c, l, r, u, d), (1.0, 2.0, 2.0, 3.0, 3.0));

    let u3d = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let (c3, nb) = GridBoundary::Neumann.sample_3d(&u3d, 2, 2, 2, 0, 0, 0);
    assert_eq!(c3, 1.0);
    assert_eq!(nb, [1.0, 2.0, 1.0, 3.0, 1.0, 5.0]);

    let ok_dx = StepSize::try_new(0.1_f64).expect("valid dx");
    let ok_dy = StepSize::try_new(0.2_f64).expect("valid dy");
    assert!(validate_grid_spacing_2d(ok_dx, ok_dy).is_ok());
    assert!(validate_grid_spacing_2d(StepSize(0.0_f64), ok_dy).is_err());
    assert!(validate_grid_spacing_2d(StepSize(f64::NAN), ok_dy).is_err());
}

#[test]
fn test_csr_validation_degree_and_prefix_sum() {
    let row_ptr = [0, 2, 3, 4];
    let col_idx = [1, 2, 0, 0];
    let values = [1.0_f64, 2.0, 1.0, 2.0];
    assert!(validate_csr_structure(3, 3, &row_ptr, &col_idx).is_ok());
    assert!(validate_csr_slices(3, 3, &row_ptr, &col_idx, &values).is_ok());
    assert_eq!(csr_count_undirected_edges(3, &row_ptr, &col_idx), 2);
    assert!((csr_mean_active_degree(3, &row_ptr) - (4.0 / 3.0)).abs() < 1e-12);

    assert_eq!(
        validate_csr_structure(3, 3, &[0, 2, 1, 4], &col_idx),
        Err(CsrError::InvalidRowPtr)
    );
    assert_eq!(
        validate_csr_slices(3, 3, &row_ptr, &col_idx, &[1.0]),
        Err(CsrError::DimensionMismatch)
    );

    let mut offsets = [0, 2, 1, 3];
    let mut cursors = [0; 3];
    csr_prefix_sum_and_cursors(&mut offsets, &mut cursors);
    assert_eq!(offsets, [0, 2, 3, 6]);
    assert_eq!(cursors, [0, 2, 3]);
}

#[cfg(feature = "alloc")]
#[test]
fn test_csr_builders_undirected_last_wins_and_directed_sum() {
    let g = crate::build_undirected_csr_last_wins(
        3,
        &[(0, 1, 1.0_f64), (1, 0, 5.0), (1, 2, 2.0), (2, 2, 9.0)],
    );
    assert_eq!(g.row_ptr, [0, 1, 3, 4]);
    assert_eq!(g.col_ind, [1, 0, 2, 1]);
    assert_eq!(g.values, [5.0, 5.0, 2.0, 2.0]);

    let d = crate::coalesce_directed_csr_sum(
        3,
        3,
        alloc::vec![(0, 2, 1.5_f64), (0, 1, 2.0), (0, 2, 0.5)],
        false,
    );
    assert_eq!(d.row_ptr, [0, 2, 2, 2]);
    assert_eq!(d.col_ind, [1, 2]);
    assert_eq!(d.values, [2.0, 2.0]);
}

#[test]
fn test_scalar_workspace_into_mut_slice() {
    let mut buf = [1.0_f64, 2.0, 3.0];
    let ws = ScalarWorkspace::new(&mut buf);
    let slice = ws.into_mut_slice();
    slice[1] = 42.0;
    assert_eq!(buf, [1.0, 42.0, 3.0]);
}
