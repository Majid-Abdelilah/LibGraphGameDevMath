//! A maths kernel library: the graph is built at compile time and lowered to
//! plain Rust.
//!
//! The shape is a *kernel* — a function over one lane of a batch — written with
//! ordinary operators and `if`, and recorded into a graph by the [`graph!`]
//! macro. The macro then runs the same optimizer a runtime graph would and emits
//! a flat sequence of `let`s, which the Rust compiler fuses, hoists and
//! vectorises.
//!
//! Lowering instead of interpreting is the whole point of this version: a
//! hand-written loop and a recorded kernel cost the same, because they compile to
//! the same thing. What you give up is inspecting or reordering the graph at
//! run time — a compile-time graph is fixed once compiled.
//!
//! ```
//! use graph_dev_math_lib::prelude::*;
//!
//! struct Batch {
//!     position: Vec<Vec4>,
//!     velocity: Vec<Vec4>,
//!     dt: f32,
//!     gravity: Vec4,
//!     mass: f32,
//! }
//!
//! let step = graph! {
//!     |batch: &Batch, lane: usize| -> Vec4 {
//!         // Lane-invariant: the compiler hoists this out of the lane loop.
//!         let accel = batch.gravity / batch.mass;
//!         // Per-lane.
//!         batch.position[lane] + batch.velocity[lane] * batch.dt + accel * batch.dt * batch.dt
//!     }
//! };
//!
//! let batch = Batch {
//!     position: vec![Vec4::ZERO; 4],
//!     velocity: vec![Vec4::ZERO; 4],
//!     dt: 0.016,
//!     gravity: Vec4::splat(-9.81),
//!     mass: 2.0,
//! };
//!
//! let out = run(&batch, 4, step);
//! // position and velocity are zero, so what is left is the acceleration term.
//! let expected = Vec4::splat(-9.81 / 2.0 * 0.016 * 0.016);
//! assert_eq!(out, vec![expected; 4]);
//! ```

pub mod macros;
pub mod math;
pub mod parallel;

pub use graph_dev_math_macros::{graph, graph_source};
pub use math::vec::Vec4;

/// Everything a caller needs.
pub mod prelude {
    pub use crate::math::vec::Vec4;
    pub use crate::parallel::{run, run_into, run_serial, run_serial_into};
    pub use crate::{select, select_if};

    pub use crate::{graph, graph_source};
}
