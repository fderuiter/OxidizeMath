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

#[test]
fn test_csr_usize_max_nrows_does_not_overflow() {
    assert_eq!(
        validate_csr_structure(usize::MAX, 0, &[], &[]),
        Err(CsrError::DimensionMismatch)
    );
    assert_eq!(
        validate_csr_slices::<f64>(usize::MAX, 0, &[], &[], &[]),
        Err(CsrError::DimensionMismatch)
    );
    assert_eq!(csr_mean_active_degree(usize::MAX, &[]), 0.0);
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

#[test]
fn test_typed_2d_coords_and_views() {
    use crate::{
        Grid2DView, Grid2DViewMut, GridXY, LinalgError, MatrixView, MatrixViewMut, RowCol,
    };

    let rc = RowCol::new(1, 2);
    assert_eq!(rc.transpose(), RowCol::new(2, 1));
    assert_eq!(rc.flat_index(3), 5);

    let xy = GridXY::new(2, 1);
    assert_eq!(xy.transpose(), GridXY::new(1, 2));
    assert_eq!(xy.flat_index(3), 5);

    let data = [10, 20, 30, 40, 50, 60];
    let mat = MatrixView::try_new(&data, 2, 3).expect("2x3 matrix");
    assert_eq!(mat.nrows(), 2);
    assert_eq!(mat.ncols(), 3);
    assert_eq!(mat[RowCol::new(1, 2)], 60);
    assert_eq!(mat.get(RowCol::new(0, 3)), None);
    assert_eq!(mat.row(1), Some(&[40, 50, 60][..]));
    assert_eq!(
        MatrixView::try_new(&data, 2, 4),
        Err(LinalgError::DimensionMismatch)
    );

    let grid = Grid2DView::try_new(&data, 3, 2).expect("3x2 grid");
    assert_eq!(grid.width(), 3);
    assert_eq!(grid.height(), 2);
    assert_eq!(grid[GridXY::new(2, 1)], 60);
    assert_eq!(grid.get(GridXY::new(3, 0)), None);
    assert_eq!(grid.row(0), Some(&[10, 20, 30][..]));

    let mut mdata = [1, 2, 3, 4];
    let mut mv = MatrixViewMut::new(&mut mdata, 2, 2);
    mv.swap(RowCol::new(0, 1), RowCol::new(1, 0));
    mv[RowCol::new(1, 1)] = 9;
    assert_eq!(mv.as_view()[RowCol::new(0, 1)], 3);
    assert_eq!(mdata, [1, 3, 2, 9]);

    let mut gdata = [1, 2, 3, 4];
    let mut gv = Grid2DViewMut::new(&mut gdata, 2, 2);
    gv.swap(GridXY::new(1, 0), GridXY::new(0, 1));
    gv[GridXY::new(0, 0)] = 7;
    assert_eq!(gv.as_view()[GridXY::new(1, 0)], 3);
    assert_eq!(gdata, [7, 3, 2, 4]);
}

#[test]
fn test_csr_structure_view_and_weighted_view() {
    use crate::{CsrStructureView, CsrView};

    let row_ptr = [0, 2, 3, 4];
    let col_ind = [1, 2, 0, 0];
    let values = [1.5_f64, 2.5, 1.5, 2.5];

    let sview = CsrStructureView::try_new(3, 3, &row_ptr, &col_ind).expect("valid structure");
    assert_eq!(sview.nrows(), 3);
    assert_eq!(sview.ncols(), 3);
    assert_eq!(sview.nnz(), 4);
    assert_eq!(sview.row_cols(0), &[1, 2]);
    assert_eq!(sview.row_cols(2), &[0]);

    let view = CsrView::try_new(3, 3, &row_ptr, &col_ind, &values).expect("valid weighted view");
    assert_eq!(view.row_entries(0), (&[1, 2][..], &[1.5, 2.5][..]));
    assert_eq!(view.row_values(1), &[1.5]);
    assert_eq!(
        CsrView::try_new(3, 3, &row_ptr, &col_ind, &[1.0, f64::NAN, 1.0, 1.0]),
        Err(CsrError::NonFiniteValue)
    );
}

#[cfg(feature = "alloc")]
#[test]
fn test_csr_graph_as_view_zero_copy() {
    let g = crate::build_undirected_csr_last_wins(3, &[(0, 1, 2.0_f64), (1, 2, 3.0)]);
    let v = g.as_view();
    assert_eq!(v.nrows(), 3);
    assert_eq!(v.ncols(), 3);
    assert_eq!(v.nnz(), g.nnz());
    assert_eq!(v.row_entries(1), g.row_entries(1));
    assert_eq!(v.structure(), g.as_structure_view());
}
