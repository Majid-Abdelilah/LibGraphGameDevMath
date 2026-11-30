//! The two runtime macros: branchless selection.
//!
//! Branches go through Rust's own `if`, which the compiler decides how to lower —
//! usually a conditional move, and a real branch when it can prove one side is
//! dead. These are for the other case: when you want *both* arms evaluated and
//! blended, because the compiler cannot know which one a lane will take.

/// Picks per component, per lane: `where cond { then } else { otherwise }`, with
/// both arms evaluated.
///
/// This is a pick, not `then * m + otherwise * (1 - m)`: a NaN in the untaken arm
/// must not reach the result, and a multiply would drag it in.
///
/// ```
/// use graph_dev_math_lib::prelude::*;
///
/// let set = Vec4::splat(1.0);
/// let clear = Vec4::splat(0.0);
///
/// let picked = select!(set, Vec4::splat(7.0), Vec4::splat(9.0));
/// assert_eq!(picked, Vec4::splat(7.0));
///
/// // NaN in the untaken arm stays out of the answer.
/// let poisoned = select!(clear, Vec4::NAN, Vec4::splat(5.0));
/// assert_eq!(poisoned, Vec4::splat(5.0));
/// ```
#[macro_export]
macro_rules! select {
    ($cond:expr, $then:expr, $otherwise:expr) => {
        $crate::Vec4::blend($cond, $then, $otherwise)
    };
}

/// `select!`, with the arms written as blocks.
///
/// ```
/// use graph_dev_math_lib::prelude::*;
///
/// let condition = Vec4::splat(0.0);
/// let value = Vec4::splat(4.0);
///
/// let result = select_if!(condition, { value * 10.0 } else { value + 1.0 });
/// assert_eq!(result, Vec4::splat(5.0));
/// ```
#[macro_export]
macro_rules! select_if {
    ($cond:expr, { $($then:tt)* } else { $($otherwise:tt)* }) => {
        $crate::Vec4::blend($cond, { $($then)* }, { $($otherwise)* })
    };
}
