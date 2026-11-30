//! Running a kernel over a batch.
//!
//! Three entry points, one shape: give it somewhere to write, something to read,
//! and a kernel that computes one lane. The kernel is a closure the compiler
//! inlines into the loop, so lane-invariant work inside it is hoisted and the
//! per-lane work is vectorised — the same code a hand-written loop would
//! produce, which is the reason the graph is lowered instead of interpreted.
//!
//! Lanes are split across rayon's pool because a lane is the natural unit of
//! independent work: one lane never reads another. Each task owns a contiguous
//! run of output values, so no two tasks write the same cache line.

use rayon::prelude::*;

use crate::math::vec::Vec4;

/// Computes every lane, in parallel, and returns the results.
pub fn run<B, F>(batch: &B, lanes: usize, kernel: F) -> Vec<Vec4>
where
    B: Sync,
    F: Fn(&B, usize) -> Vec4 + Sync,
{
    let mut out = vec![Vec4::ZERO; lanes];
    run_into(&mut out, batch, kernel);
    out
}

/// Computes every lane, in parallel, into `out`.
pub fn run_into<B, F>(out: &mut [Vec4], batch: &B, kernel: F)
where
    B: Sync,
    F: Fn(&B, usize) -> Vec4 + Sync,
{
    out.par_iter_mut()
        .enumerate()
        .for_each(|(lane, slot)| *slot = kernel(batch, lane));
}

/// Computes every lane, one at a time.
///
/// The serial path exists for small batches and for comparing against the
/// parallel one; it is the same loop without the pool.
pub fn run_serial<B, F>(batch: &B, lanes: usize, kernel: F) -> Vec<Vec4>
where
    F: Fn(&B, usize) -> Vec4,
{
    let mut out = vec![Vec4::ZERO; lanes];
    run_serial_into(&mut out, batch, kernel);
    out
}

/// Computes every lane, one at a time, into `out`.
pub fn run_serial_into<B, F>(out: &mut [Vec4], batch: &B, kernel: F)
where
    F: Fn(&B, usize) -> Vec4,
{
    for (lane, slot) in out.iter_mut().enumerate() {
        *slot = kernel(batch, lane);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Batch {
        values: Vec<f32>,
        scale: f32,
    }

    #[test]
    fn runs_every_lane() {
        let batch = Batch {
            values: vec![1.0, 2.0, 3.0],
            scale: 2.0,
        };

        let kernel = |batch: &Batch, lane: usize| Vec4::splat(batch.values[lane] * batch.scale);
        let expected = vec![Vec4::splat(2.0), Vec4::splat(4.0), Vec4::splat(6.0)];
        assert_eq!(run(&batch, 3, kernel), expected);
        assert_eq!(run_serial(&batch, 3, kernel), run(&batch, 3, kernel));
    }

    #[test]
    fn the_two_paths_agree_on_a_big_batch() {
        let values: Vec<f32> = (0..5_000).map(|i| i as f32).collect();
        let batch = Batch { values, scale: 1.5 };

        let kernel = |batch: &Batch, lane: usize| Vec4::splat(batch.values[lane] * batch.scale);
        assert_eq!(
            run_serial(&batch, 5_000, kernel),
            run(&batch, 5_000, kernel)
        );
    }

    #[test]
    fn an_empty_batch_is_empty() {
        let batch = Batch {
            values: Vec::new(),
            scale: 1.0,
        };
        let kernel = |batch: &Batch, lane: usize| Vec4::splat(batch.values[lane]);
        assert!(run(&batch, 0, kernel).is_empty());
    }
}
