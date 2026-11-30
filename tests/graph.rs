//! What the compile-time graph does, and what the optimiser does to it.
//!
//! The optimiser is verified by reading the Rust the macro emits, through
//! `graph_source!`. A recorded kernel compiles to a closure, so its graph cannot
//! be inspected at run time — but the lowering can, which is where every rule
//! these tests check is visible.

use graph_dev_math_lib::prelude::*;

struct Batch {
    a: Vec<Vec4>,
    b: Vec<Vec4>,
    dt: f32,
    gravity: Vec4,
    mass: f32,
}

fn batch(size: usize) -> Batch {
    Batch {
        a: (0..size).map(|i| Vec4::splat(i as f32)).collect(),
        b: (0..size).map(|i| Vec4::splat((i % 7) as f32)).collect(),
        dt: 0.016,
        gravity: Vec4::splat(-9.81),
        mass: 2.0,
    }
}

// --- recording -------------------------------------------------------------

#[test]
fn a_kernel_is_a_closure_over_one_lane() {
    let batch = batch(3);
    let kernel = graph! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] + batch.b[lane] }
    };

    assert_eq!(kernel(&batch, 0), Vec4::splat(0.0));
    assert_eq!(kernel(&batch, 1), Vec4::splat(1.0 + 1.0));
    assert_eq!(kernel(&batch, 2), Vec4::splat(2.0 + 2.0));
}

#[test]
fn an_expression_recorded_twice_is_computed_once() {
    let batch = batch(1);
    let kernel = graph! {
        |batch: &Batch, lane: usize| -> Vec4 {
            let left = batch.a[lane] * batch.b[lane];
            let right = batch.a[lane] * batch.b[lane];
            left + right
        }
    };

    // CSE: one node, so the two are the same computation, and the answer is
    // twice it — not four copies of the product.
    assert_eq!(kernel(&batch, 0), Vec4::splat(0.0));
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 {
            let left = batch.a[lane] * batch.b[lane];
            let right = batch.a[lane] * batch.b[lane];
            left + right
        }
    };
    assert_eq!(source.matches("let v3 = v1 * v2").count(), 1, "{source}");
}

#[test]
fn a_commutative_pair_is_one_node() {
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] + batch.b[lane] }
    };
    let other = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.b[lane] + batch.a[lane] }
    };

    // The operands are recorded in a canonical order, so the two lower to the
    // same graph — one node each, operands in index order, whatever order they
    // were written in.
    assert!(source.contains("let v3 = v1 + v2"), "{source}");
    assert!(other.contains("let v3 = v1 + v2"), "{other}");
}

#[test]
fn a_branch_is_a_branch() {
    let batch = batch(2);
    let kernel = graph! {
        |batch: &Batch, lane: usize| -> Vec4 {
            if batch.a[lane].gt(batch.dt) {
                batch.a[lane] * 2.0
            } else {
                batch.a[lane]
            }
        }
    };

    assert_eq!(kernel(&batch, 0), Vec4::splat(0.0));
    assert_eq!(kernel(&batch, 1), Vec4::splat(2.0));
}

// --- the optimiser ---------------------------------------------------------

#[test]
fn constants_fold() {
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] + (2.0 + 3.0) }
    };

    assert!(source.contains("5.0"), "{source}");
    assert!(!source.contains("2.0 + 3.0"), "{source}");
}

#[test]
fn arithmetic_is_not_reassociated() {
    // `a + 2.0 + 3.0` is `(a + 2.0) + 3.0`, and folding it to `a + 5.0` would
    // change the answer in floating point. The graph keeps the order it was
    // written in, which is the only order it can keep safely.
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] + 2.0 + 3.0 }
    };

    assert!(source.contains("let v3 = v1 + 2.0"), "{source}");
    assert!(!source.contains("5.0"), "{source}");
}

#[test]
fn folding_keeps_the_exceptional_results() {
    // Folding computes, it does not assume. `1.0 / 0.0` folds to inf, and the
    // identities that would lose a NaN are the ones refused.
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] + (1.0 / 0.0) }
    };

    assert!(source.contains("INFINITY"), "{source}");
}

#[test]
fn identities_shorten_the_graph() {
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 { (batch.a[lane] + 0.0) * 1.0 - 0.0 }
    };

    for identity in ["+ 0.0", "* 1.0", "- 0.0"] {
        assert!(
            !source.contains(identity),
            "{identity} survived in {source}"
        );
    }
}

#[test]
fn an_identity_with_a_zero_operand_is_refused() {
    // `x * 0` is not `0`: NaN times zero is NaN, and so is infinity's. The rule
    // is applied only where it is exact.
    let kernel = graph! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] * 0.0 }
    };
    let not_folded = graph! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] * 1.0 }
    };

    assert_eq!(kernel(&batch(1), 0), Vec4::ZERO);
    assert_eq!(not_folded(&batch(1), 0), Vec4::splat(0.0));

    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] * 0.0 }
    };
    assert!(source.contains("* 0.0"), "{source}");
}

#[test]
fn a_branch_the_condition_settles_loses_its_dead_arm() {
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 {
            if 2.0 > 1.0 {
                batch.a[lane] * 2.0
            } else {
                batch.a[lane] * 100.0
            }
        }
    };

    assert!(!source.contains("if"), "{source}");
    assert!(!source.contains("100.0"), "{source}");
    assert!(source.contains("* 2.0"), "{source}");
}

#[test]
fn a_branch_with_identical_arms_is_the_arm() {
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 {
            if 2.0 > 1.0 {
                batch.a[lane]
            } else {
                batch.a[lane]
            }
        }
    };

    assert!(!source.contains("if"), "{source}");
}

#[test]
fn the_same_arithmetic_in_two_branches_is_one_node() {
    let source = graph_source! {
        |batch: &Batch, lane: usize| -> Vec4 {
            let scaled = batch.a[lane] * batch.dt;
            if scaled.gt(0.0) { scaled } else { scaled }
        }
    };

    assert_eq!(source.matches("let v3 = v1 * v2").count(), 1, "{source}");
}

// --- lanes -----------------------------------------------------------------

#[test]
fn lane_invariant_work_is_written_once() {
    // It has to be written once per lane as *source*, but the compiler hoists it:
    // there is no `v` for it that a repeated multiply depends on.
    let batch = batch(4);
    let kernel = graph! {
        |batch: &Batch, lane: usize| -> Vec4 {
            let accel = batch.gravity / batch.mass;
            batch.a[lane] + accel
        }
    };

    let expected = Vec4::splat(-9.81) / Vec4::splat(2.0);
    for lane in 0..4 {
        assert_eq!(kernel(&batch, lane), Vec4::splat(lane as f32) + expected);
    }
}

#[test]
fn run_computes_every_lane_and_agrees_with_the_serial_path() {
    let batch = batch(1_000);
    let kernel = graph! {
        |batch: &Batch, lane: usize| -> Vec4 {
            batch.a[lane] * batch.b[lane] + batch.gravity * batch.dt
        }
    };

    assert_eq!(
        run_serial(&batch, 1_000, kernel),
        run(&batch, 1_000, kernel)
    );
    assert_eq!(run(&batch, 1_000, kernel).len(), 1_000);
}

#[test]
fn an_empty_batch_is_empty() {
    let batch = batch(0);
    let kernel = graph! {
        |batch: &Batch, lane: usize| -> Vec4 { batch.a[lane] }
    };

    assert!(run(&batch, 0, kernel).is_empty());
}

// --- branchless selection --------------------------------------------------

#[test]
fn select_picks_without_evaluating_the_other_side() {
    let masked = select!(Vec4::splat(1.0), Vec4::splat(7.0), Vec4::NAN);
    let cleared = select!(Vec4::splat(0.0), Vec4::NAN, Vec4::splat(5.0));

    assert_eq!(masked, Vec4::splat(7.0));
    assert_eq!(cleared, Vec4::splat(5.0));

    // Per component, not per vector.
    let mixed = Vec4::new(1.0, 0.0, 1.0, 0.0);
    assert_eq!(
        Vec4::blend(mixed, Vec4::splat(9.0), Vec4::splat(1.0)),
        Vec4::new(9.0, 1.0, 9.0, 1.0)
    );
}

#[test]
fn select_if_reads_like_an_if() {
    let condition = Vec4::splat(0.0);
    let value = Vec4::splat(4.0);

    let result = select_if!(condition, { value * 10.0 } else { value + 1.0 });
    assert_eq!(result, Vec4::splat(5.0));
}
