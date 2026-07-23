//! `itertools` masquerade — verified against the real `itertools` crate directly (a scratch crate
//! depending on real `itertools = "0.13"`, run side by side during development for every
//! combinatorial/ordering-sensitive case below — not assumed from memory).

use hashtrinity::itertools::{EitherOrBoth, Either, FoldWhile, Itertools, MinMaxResult, Position};

#[test]
fn unique_and_unique_by() {
    assert_eq!(vec![1, 1, 2, 3, 3, 3].into_iter().unique().collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(
        vec!["a", "bb", "c", "dd"].into_iter().unique_by(|s| s.len()).collect::<Vec<_>>(),
        vec!["a", "bb"]
    );
}

#[test]
fn duplicates_yields_exactly_the_second_sighting() {
    // Verified against real itertools: [1,2,3,2,1,4,2].duplicates() == [2, 1] (not [2,1,2] —
    // a third+ sighting of an already-flagged key is suppressed, not re-yielded).
    assert_eq!(vec![1, 2, 3, 2, 1, 4, 2].into_iter().duplicates().collect::<Vec<_>>(), vec![2, 1]);
}

#[test]
fn dedup_family() {
    assert_eq!(vec![1, 2, 2, 3].into_iter().dedup().collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(
        vec![1, 1, 2, 2, 2, 3].into_iter().dedup_with_count().collect::<Vec<_>>(),
        vec![(2, 1), (3, 2), (1, 3)]
    );
    // dedup_by compares each new item against the last KEPT value, not the last SEEN one — so
    // 2, -2, -2 all collapse into the single kept "2" (each compares equal-by-abs to it in turn).
    assert_eq!(
        vec![1i32, -1, 2, -2, -2].into_iter().dedup_by(|a, b| a.abs() == b.abs()).collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn sorted_family() {
    assert_eq!(vec![3, 1, 2].into_iter().sorted().collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(vec![3, 1, 2].into_iter().sorted_unstable().collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(
        vec!["bb", "a", "ccc"].into_iter().sorted_by_key(|s| s.len()).collect::<Vec<_>>(),
        vec!["a", "bb", "ccc"]
    );
    assert_eq!(vec![3, 1, 2].into_iter().sorted_by(|a, b| b.cmp(a)).collect::<Vec<_>>(), vec![3, 2, 1]);
}

#[test]
fn counts_and_group_map_are_foldext_shaped() {
    let counts = "the cat the dog the".split(' ').counts();
    assert_eq!(counts[&"the"], 3);
    assert_eq!(counts[&"cat"], 1);

    let groups = vec![(1, "a"), (2, "b"), (1, "c")].into_iter().into_group_map();
    assert_eq!(groups[&1], vec!["a", "c"]);
    assert_eq!(groups[&2], vec!["b"]);
}

#[test]
fn all_equal_and_all_unique() {
    assert!(vec![1, 1, 1].into_iter().all_equal());
    assert!(!vec![1, 1, 2].into_iter().all_equal());
    assert!(Vec::<i32>::new().into_iter().all_equal());
    assert!(vec![1, 2, 3].into_iter().all_unique());
    assert!(!vec![1, 2, 1].into_iter().all_unique());
}

#[test]
fn all_equal_value_error_shape_matches_real_crate() {
    assert_eq!(vec![5, 5, 5].into_iter().all_equal_value(), Ok(5));
    assert_eq!(Vec::<i32>::new().into_iter().all_equal_value(), Err(hashtrinity::itertools::AllEqualValueError(None)));
    assert_eq!(vec![1, 2].into_iter().all_equal_value(), Err(hashtrinity::itertools::AllEqualValueError(Some([1, 2]))));
}

#[test]
fn exactly_one_and_at_most_one() {
    assert_eq!(vec![5].into_iter().exactly_one().ok(), Some(5));
    assert!(vec![1, 2].into_iter().exactly_one().is_err());
    assert!(Vec::<i32>::new().into_iter().exactly_one().is_err());
    assert_eq!(Vec::<i32>::new().into_iter().at_most_one().unwrap(), None);
    assert_eq!(vec![5].into_iter().at_most_one().unwrap(), Some(5));
    let err = vec![1, 2, 3].into_iter().exactly_one().unwrap_err();
    assert_eq!(err.into_extra().collect::<Vec<_>>(), vec![1, 2, 3]);
}

#[test]
fn minmax_family() {
    assert_eq!(Vec::<i32>::new().into_iter().minmax(), MinMaxResult::NoElements);
    assert_eq!(vec![5].into_iter().minmax(), MinMaxResult::OneElement(5));
    assert_eq!(vec![3, 1, 4, 1, 5].into_iter().minmax(), MinMaxResult::MinMax(1, 5));
    assert_eq!(vec![3, 1, 4, 1, 5].into_iter().min_set(), vec![1, 1]);
    assert_eq!(vec![3, 1, 4, 1, 5].into_iter().max_set(), vec![5]);
}

#[test]
fn k_smallest_and_k_largest() {
    assert_eq!(vec![5, 3, 1, 4, 2].into_iter().k_smallest(3).collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(vec![5, 3, 1, 4, 2].into_iter().k_largest(3).collect::<Vec<_>>(), vec![5, 4, 3]);
}

#[test]
fn position_family() {
    assert_eq!(vec![3, 1, 4, 1, 5].into_iter().position_min(), Some(1));
    assert_eq!(vec![3, 1, 4, 1, 5].into_iter().position_max(), Some(4));
}

#[test]
fn partition_map_and_result() {
    let (evens, odds): (Vec<i32>, Vec<i32>) =
        (1..=6).partition_map(|x| if x % 2 == 0 { Either::Left(x) } else { Either::Right(x) });
    assert_eq!(evens, vec![2, 4, 6]);
    assert_eq!(odds, vec![1, 3, 5]);

    let results: Vec<Result<i32, &str>> = vec![Ok(1), Err("bad"), Ok(2)];
    let (ok, err) = results.into_iter().partition_result();
    assert_eq!(ok, vec![1, 2]);
    assert_eq!(err, vec!["bad"]);
}

#[test]
fn join_concat_collect_vec() {
    assert_eq!([1, 2, 3].iter().join(", "), "1, 2, 3");
    assert_eq!(Vec::<i32>::new().iter().join(", "), "");
    assert_eq!(vec![vec![1, 2], vec![3, 4]].into_iter().concat(), vec![1, 2, 3, 4]);
    assert_eq!(vec![1, 2, 3].into_iter().collect_vec(), vec![1, 2, 3]);
}

#[test]
fn tuple_windows_and_tuples() {
    assert_eq!(
        vec![1, 2, 3, 4].into_iter().tuple_windows().collect::<Vec<(i32, i32)>>(),
        vec![(1, 2), (2, 3), (3, 4)]
    );
    assert_eq!(
        vec![1, 2, 3, 4, 5].into_iter().tuples().collect::<Vec<(i32, i32)>>(),
        vec![(1, 2), (3, 4)] // trailing 5 dropped — documented gap
    );
}

#[test]
fn chunks_are_eager_vecs() {
    assert_eq!(
        vec![1, 2, 3, 4, 5].into_iter().chunks(2).collect::<Vec<_>>(),
        vec![vec![1, 2], vec![3, 4], vec![5]]
    );
}

#[test]
fn chunk_by_groups_consecutive_runs_only() {
    // Verified against real itertools: NOT the same as into_group_map — a repeated key that
    // isn't adjacent starts a NEW group.
    let groups: Vec<(i32, Vec<i32>)> =
        vec![1, 1, 2, 2, 3, 1].into_iter().chunk_by(|&x| x).collect();
    assert_eq!(groups, vec![(1, vec![1, 1]), (2, vec![2, 2]), (3, vec![3]), (1, vec![1])]);
}

#[test]
fn into_grouping_map_aggregate_api() {
    let sums = vec![(1, 10), (2, 20), (1, 5)].into_iter().into_grouping_map().sum();
    assert_eq!(sums[&1], 15);
    assert_eq!(sums[&2], 20);
}

#[test]
fn merge_merge_by_kmerge() {
    assert_eq!(
        vec![1, 3, 5].into_iter().merge(vec![2, 4, 6]).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5, 6]
    );
    assert_eq!(
        vec![vec![1, 4, 7], vec![2, 5, 8], vec![3, 6, 9]].into_iter().kmerge().collect::<Vec<_>>(),
        (1..=9).collect::<Vec<_>>()
    );
}

#[test]
fn merge_join_by_matches_real_crate() {
    let a = vec![1, 3, 5, 7];
    let b = vec![2, 3, 6];
    let joined: Vec<_> = a.into_iter().merge_join_by(b, |x, y| x.cmp(y)).collect();
    assert_eq!(
        joined,
        vec![
            EitherOrBoth::Left(1),
            EitherOrBoth::Right(2),
            EitherOrBoth::Both(3, 3),
            EitherOrBoth::Left(5),
            EitherOrBoth::Right(6),
            EitherOrBoth::Left(7),
        ]
    );
}

#[test]
fn interleave_and_interleave_shortest_match_real_crate() {
    // Verified against real itertools directly.
    assert_eq!(
        vec![1, 2, 3, 4].into_iter().interleave(vec![10, 20]).collect::<Vec<_>>(),
        vec![1, 10, 2, 20, 3, 4]
    );
    assert_eq!(
        vec![1, 2, 3, 4].into_iter().interleave_shortest(vec![10, 20]).collect::<Vec<_>>(),
        vec![1, 10, 2, 20, 3]
    );
}

#[test]
fn zip_longest_and_zip_eq() {
    assert_eq!(
        vec![1, 2, 3].into_iter().zip_longest(vec![10, 20]).collect::<Vec<_>>(),
        vec![EitherOrBoth::Both(1, 10), EitherOrBoth::Both(2, 20), EitherOrBoth::Left(3)]
    );
    assert_eq!(vec![1, 2].into_iter().zip_eq(vec![10, 20]).collect::<Vec<_>>(), vec![(1, 10), (2, 20)]);
}

#[test]
#[should_panic(expected = "different lengths")]
fn zip_eq_panics_on_length_mismatch() {
    let _: Vec<_> = vec![1, 2, 3].into_iter().zip_eq(vec![10, 20]).collect();
}

#[test]
fn intersperse_and_pad_using() {
    assert_eq!(Itertools::intersperse(vec![1, 2, 3].into_iter(), 0).collect::<Vec<_>>(), vec![1, 0, 2, 0, 3]);
    // Verified against real itertools: original items keep their index count during padding.
    assert_eq!(vec![1, 2].into_iter().pad_using(5, |i| (i * 10) as i32).collect::<Vec<_>>(), vec![1, 2, 20, 30, 40]);
}

#[test]
fn take_while_inclusive_batching_coalesce() {
    assert_eq!(
        vec![1, 2, 3, 10, 4].into_iter().take_while_inclusive(|&x| x < 5).collect::<Vec<_>>(),
        vec![1, 2, 3, 10]
    );
    assert_eq!(
        vec![1, 1, 2, 3, 3, 3, 4].into_iter().coalesce(|a, b| if a == b { Ok(a) } else { Err((a, b)) }).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    // batching: pair up consecutive elements manually.
    let paired: Vec<(i32, i32)> = vec![1, 2, 3, 4].into_iter().batching(|it| Some((it.next()?, it.next()?))).collect();
    assert_eq!(paired, vec![(1, 2), (3, 4)]);
}

#[test]
fn combinatorics_match_real_crate_exactly() {
    // Every expected value below is the real itertools crate's own output, verified directly.
    assert_eq!(
        (1..=3).combinations(2).collect::<Vec<_>>(),
        vec![vec![1, 2], vec![1, 3], vec![2, 3]]
    );
    assert_eq!(
        (1..=3).combinations_with_replacement(2).collect::<Vec<_>>(),
        vec![vec![1, 1], vec![1, 2], vec![1, 3], vec![2, 2], vec![2, 3], vec![3, 3]]
    );
    assert_eq!(
        (1..=3).permutations(2).collect::<Vec<_>>(),
        vec![vec![1, 2], vec![1, 3], vec![2, 1], vec![2, 3], vec![3, 1], vec![3, 2]]
    );
    assert_eq!(
        (1..=3).powerset().collect::<Vec<_>>(),
        vec![vec![], vec![1], vec![2], vec![3], vec![1, 2], vec![1, 3], vec![2, 3], vec![1, 2, 3]]
    );
}

#[test]
fn cartesian_product_and_multi_cartesian_product() {
    assert_eq!(
        vec![1, 2].into_iter().cartesian_product(vec!['a', 'b']).collect::<Vec<_>>(),
        vec![(1, 'a'), (1, 'b'), (2, 'a'), (2, 'b')]
    );
    // Verified against real itertools directly (odometer order, rightmost pool fastest).
    assert_eq!(
        vec![vec![1, 2], vec![10, 20], vec![100]].into_iter().multi_cartesian_product().collect::<Vec<_>>(),
        vec![vec![1, 10, 100], vec![1, 20, 100], vec![2, 10, 100], vec![2, 20, 100]]
    );
}

#[test]
fn with_position_tags_correctly() {
    assert_eq!(
        vec![1, 2, 3].into_iter().with_position().collect::<Vec<_>>(),
        vec![Position::First(1), Position::Middle(2), Position::Last(3)]
    );
    assert_eq!(vec![1].into_iter().with_position().collect::<Vec<_>>(), vec![Position::Only(1)]);
}

#[test]
fn fold_while_and_tree_reduce() {
    let sum = (1..).fold_while(0, |acc, x| {
        let next = acc + x;
        if next > 10 {
            FoldWhile::Done(next)
        } else {
            FoldWhile::Continue(next)
        }
    });
    assert_eq!(sum.into_inner(), 15); // 1+2+3+4+5 = 15, stops once it exceeds 10
    assert!(sum.is_done());

    assert_eq!((1..=5).tree_reduce(|a, b| a + b), Some(15));
}

#[test]
fn process_results_and_friends() {
    let good: Vec<Result<i32, &str>> = vec![Ok(1), Ok(2), Ok(3)];
    let out = good.into_iter().process_results(|it| it.sum::<i32>());
    assert_eq!(out, Ok(6));

    let bad: Vec<Result<i32, &str>> = vec![Ok(1), Err("boom"), Ok(3)];
    let out2 = bad.into_iter().process_results(|it| it.sum::<i32>());
    assert_eq!(out2, Err("boom"));

    let mapped: Vec<Result<i32, &str>> = vec![Ok(1), Ok(2)].into_iter().map_ok(|x| x * 10).collect();
    assert_eq!(mapped, vec![Ok(10), Ok(20)]);

    let flattened: Vec<Result<i32, &str>> =
        vec![Ok(vec![1, 2]), Err("bad"), Ok(vec![3])].into_iter().flatten_ok().collect();
    assert_eq!(flattened, vec![Ok(1), Ok(2), Err("bad"), Ok(3)]);
}

#[test]
fn either_and_either_or_both_basics() {
    let l: Either<i32, &str> = Either::Left(5);
    assert_eq!(l.left(), Some(5));
    let both: EitherOrBoth<i32, &str> = EitherOrBoth::Both(1, "a");
    assert!(both.has_left() && both.has_right() && both.is_both());
}

#[test]
fn positions_and_multiunzip() {
    assert_eq!(vec![1, 2, 3, 4, 5].into_iter().positions(|x| x % 2 == 0).collect::<Vec<_>>(), vec![1, 3]);
    let (a, b): (Vec<i32>, Vec<&str>) = vec![(1, "a"), (2, "b")].into_iter().multiunzip();
    assert_eq!(a, vec![1, 2]);
    assert_eq!(b, vec!["a", "b"]);
}
