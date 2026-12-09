//! Security and numerical boundary tests for `domain_cs` sorting and information-theoretic bounds.
use domain_cs::cs::algorithms::sorting::{
    BubbleSorter, MergeSorter, QuickSorter, Sorter, bubble_sort, information_theoretic_bound,
    insertion_sort, merge_sort, quick_sort,
};

#[test]
#[verified_engine::verified]
fn test_security_empty_and_singleton_slices_do_not_panic() {
    let empty: [i32; 0] = [];
    assert!(bubble_sort(&empty).sorted_data.is_empty());
    assert!(insertion_sort(&empty).sorted_data.is_empty());
    assert!(merge_sort(&empty).sorted_data.is_empty());
    assert!(quick_sort(&empty).sorted_data.is_empty());

    let single = [42];
    assert_eq!(BubbleSorter.sort(&single).sorted_data, vec![42]);
    assert_eq!(MergeSorter.sort(&single).sorted_data, vec![42]);
    assert_eq!(QuickSorter.sort(&single).sorted_data, vec![42]);
}

#[test]
#[verified_engine::verified]
fn test_security_all_equal_and_extreme_values_stay_bounded() {
    let all_equal = [i32::MAX; 16];
    let res = quick_sort(&all_equal);
    assert_eq!(res.sorted_data, all_equal);

    let extremes = [i32::MAX, i32::MIN, 0, i32::MIN, i32::MAX];
    let merged = merge_sort(&extremes);
    assert_eq!(
        merged.sorted_data,
        vec![i32::MIN, i32::MIN, 0, i32::MAX, i32::MAX]
    );
}

#[test]
#[verified_engine::verified]
fn test_security_information_theoretic_bound_small_n_is_finite() {
    assert_eq!(information_theoretic_bound(0), 0.0);
    assert_eq!(information_theoretic_bound(1), 0.0);
    assert_eq!(information_theoretic_bound(2), 1.0);
    for n in 0..=16 {
        let bound = information_theoretic_bound(n);
        assert!(
            bound.is_finite() && bound >= 0.0,
            "information_theoretic_bound({n}) must be finite and non-negative, got {bound}"
        );
    }
}
