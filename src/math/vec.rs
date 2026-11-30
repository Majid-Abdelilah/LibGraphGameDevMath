//! A 4-component float vector with component-wise and scalar arithmetic.

#[derive(Copy, Clone, Debug)]
pub struct Vec4 {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

impl Vec4 {
    /// Every component zero.
    pub const ZERO: Vec4 = Vec4 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 0.0,
    };

    /// Every component one — the multiplicative identity.
    pub const ONE: Vec4 = Vec4 {
        x: 1.0,
        y: 1.0,
        z: 1.0,
        w: 1.0,
    };

    /// Every component NaN.
    pub const NAN: Vec4 = Vec4 {
        x: f32::NAN,
        y: f32::NAN,
        z: f32::NAN,
        w: f32::NAN,
    };

    /// Every component infinite.
    pub const INFINITY: Vec4 = Vec4 {
        x: f32::INFINITY,
        y: f32::INFINITY,
        z: f32::INFINITY,
        w: f32::INFINITY,
    };

    /// Builds a vector from four components.
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Vec4 { x, y, z, w }
    }

    /// Builds a vector with every component set to `value`.
    pub const fn splat(value: f32) -> Self {
        Vec4 {
            x: value,
            y: value,
            z: value,
            w: value,
        }
    }

    pub const fn x(&self) -> f32 {
        self.x
    }

    pub const fn y(&self) -> f32 {
        self.y
    }

    pub const fn z(&self) -> f32 {
        self.z
    }

    pub const fn w(&self) -> f32 {
        self.w
    }

    /// Full precision dot product.
    pub fn dot(self, rhs: Vec4) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    /// True when any component is NaN.
    ///
    /// The optimizer needs this before folding `x * 0`, `x - x`, or `x / x`,
    /// because on those the obvious identity produces a NaN that the naive
    /// rewrite would lose.
    pub fn any_nan(self) -> bool {
        self.x.is_nan() || self.y.is_nan() || self.z.is_nan() || self.w.is_nan()
    }

    /// Every component greater than `other`.
    ///
    /// A comparison as a kernel needs it: `if velocity.gt(dt)` has to be a
    /// `bool`, and a `Vec4` compared component-wise does not have a total order.
    fn every<O: Into<Vec4>>(self, other: O, holds: impl Fn(f32, f32) -> bool) -> bool {
        let other = other.into();
        holds(self.x, other.x)
            && holds(self.y, other.y)
            && holds(self.z, other.z)
            && holds(self.w, other.w)
    }

    /// Every component greater than `other`.
    pub fn gt<O: Into<Vec4>>(self, other: O) -> bool {
        self.every(other, |a, b| a > b)
    }

    /// Every component greater than or equal to `other`.
    pub fn ge<O: Into<Vec4>>(self, other: O) -> bool {
        self.every(other, |a, b| a >= b)
    }

    /// Every component less than `other`.
    pub fn lt<O: Into<Vec4>>(self, other: O) -> bool {
        self.every(other, |a, b| a < b)
    }

    /// Every component less than or equal to `other`.
    pub fn le<O: Into<Vec4>>(self, other: O) -> bool {
        self.every(other, |a, b| a <= b)
    }

    /// Every component equal to `other`.
    pub fn all_eq<O: Into<Vec4>>(self, other: O) -> bool {
        self.every(other, |a, b| a == b)
    }

    /// Any component equal to `other`.
    pub fn any_eq<O: Into<Vec4>>(self, other: O) -> bool {
        let other = other.into();
        !self.every(other, |a, b| a != b)
    }

    /// True when any component is infinite.
    pub fn any_inf(self) -> bool {
        self.x.is_infinite() || self.y.is_infinite() || self.z.is_infinite() || self.w.is_infinite()
    }

    /// True when every component is non-zero — the all-set state of a mask.
    ///
    /// Masks are built by comparison: each component is exactly `0.0` or `1.0`.
    pub const fn all_nonzero(self) -> bool {
        self.x != 0.0 && self.y != 0.0 && self.z != 0.0 && self.w != 0.0
    }

    /// True when every component is zero — the all-clear state of a mask.
    pub const fn all_zero(self) -> bool {
        self.x == 0.0 && self.y == 0.0 && self.z == 0.0 && self.w == 0.0
    }

    /// Picks each component from `if_true` where `mask` is set, else `if_false`.
    ///
    /// This is a pick, not `if_true * mask + if_false * (1 - mask)`: a NaN in
    /// the untaken side must not reach the result, and a multiply would drag it
    /// in. Branchless selection has to *select*.
    pub fn blend(mask: Vec4, if_true: Vec4, if_false: Vec4) -> Vec4 {
        Vec4 {
            x: if mask.x != 0.0 { if_true.x } else { if_false.x },
            y: if mask.y != 0.0 { if_true.y } else { if_false.y },
            z: if mask.z != 0.0 { if_true.z } else { if_false.z },
            w: if mask.w != 0.0 { if_true.w } else { if_false.w },
        }
    }

    /// Builds a mask from a comparison result, as `0.0` / `1.0` per component.
    pub const fn mask(set: bool) -> Vec4 {
        if set { Vec4::ONE } else { Vec4::ZERO }
    }
}

/// Every component the same value.
impl From<f32> for Vec4 {
    fn from(value: f32) -> Self {
        Vec4::splat(value)
    }
}

/// Equality by value, as `==` on `f32` is: two `NaN`s are never equal.
impl PartialEq for Vec4 {
    fn eq(&self, rhs: &Vec4) -> bool {
        self.x == rhs.x && self.y == rhs.y && self.z == rhs.z && self.w == rhs.w
    }
}

/// `Vec4` cannot derive `Eq`: `f32` is not `Eq`, because `NaN != NaN`.
///
/// The graph interning keys `Input` in a hash map, which needs `Eq + Hash`, so
/// both are implemented by bit pattern instead. That keeps the contract intact
/// (equal keys hash equally) and makes constants interchangeable by payload
/// rather than by `==`, where two distinct `NaN`s staying distinct nodes is the
/// harmless reading.
impl Eq for Vec4 {}

impl std::hash::Hash for Vec4 {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.x.to_bits().hash(state);
        self.y.to_bits().hash(state);
        self.z.to_bits().hash(state);
        self.w.to_bits().hash(state);
    }
}

macro_rules! component_wise_op {
    ($trait:ident, $method:ident, $op:tt) => {
        impl std::ops::$trait for Vec4 {
            type Output = Vec4;

            fn $method(self, rhs: Vec4) -> Vec4 {
                Vec4 {
                    x: self.x $op rhs.x,
                    y: self.y $op rhs.y,
                    z: self.z $op rhs.z,
                    w: self.w $op rhs.w,
                }
            }
        }
    };
}

component_wise_op!(Add, add, +);
component_wise_op!(Sub, sub, -);
component_wise_op!(Mul, mul, *);
component_wise_op!(Div, div, /);

macro_rules! component_wise_assign_op {
    ($trait:ident, $method:ident, $op:tt) => {
        impl std::ops::$trait for Vec4 {
            fn $method(&mut self, rhs: Vec4) {
                self.x $op rhs.x;
                self.y $op rhs.y;
                self.z $op rhs.z;
                self.w $op rhs.w;
            }
        }
    };
}

component_wise_assign_op!(AddAssign, add_assign, +=);
component_wise_assign_op!(SubAssign, sub_assign, -=);
component_wise_assign_op!(MulAssign, mul_assign, *=);
component_wise_assign_op!(DivAssign, div_assign, /=);

macro_rules! scalar_op {
    ($trait:ident, $method:ident, $op:tt, $rhs:ty) => {
        impl std::ops::$trait<$rhs> for Vec4 {
            type Output = Vec4;

            fn $method(self, rhs: $rhs) -> Vec4 {
                Vec4 {
                    x: self.x $op rhs,
                    y: self.y $op rhs,
                    z: self.z $op rhs,
                    w: self.w $op rhs,
                }
            }
        }
    };
}

scalar_op!(Add, add, +, f32);
scalar_op!(Sub, sub, -, f32);
scalar_op!(Mul, mul, *, f32);
scalar_op!(Div, div, /, f32);

/// The reverse of each scalar operation, so `0.5 * v` and `v * 0.5` are the
/// same thing.
impl std::ops::Mul<Vec4> for f32 {
    type Output = Vec4;
    fn mul(self, rhs: Vec4) -> Vec4 {
        rhs * self
    }
}

impl std::ops::Div<Vec4> for f32 {
    type Output = Vec4;
    fn div(self, rhs: Vec4) -> Vec4 {
        Vec4::splat(self) / rhs
    }
}

impl std::ops::Add<Vec4> for f32 {
    type Output = Vec4;
    fn add(self, rhs: Vec4) -> Vec4 {
        rhs + Vec4::splat(self)
    }
}

impl std::ops::Sub<Vec4> for f32 {
    type Output = Vec4;
    fn sub(self, rhs: Vec4) -> Vec4 {
        Vec4::splat(self) - rhs
    }
}

macro_rules! scalar_assign_op {
    ($trait:ident, $method:ident, $op:tt, $rhs:ty) => {
        impl std::ops::$trait<$rhs> for Vec4 {
            fn $method(&mut self, rhs: $rhs) {
                self.x $op rhs;
                self.y $op rhs;
                self.z $op rhs;
                self.w $op rhs;
            }
        }
    };
}

scalar_assign_op!(MulAssign, mul_assign, *=, f32);
scalar_assign_op!(DivAssign, div_assign, /=, f32);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_wise_arithmetic() {
        let a = Vec4::new(1.0, 2.0, 3.0, 4.0);
        let b = Vec4::new(4.0, 3.0, 2.0, 1.0);

        assert_eq!(a + b, Vec4::new(5.0, 5.0, 5.0, 5.0));
        assert_eq!(a - b, Vec4::new(-3.0, -1.0, 1.0, 3.0));
        assert_eq!(a * b, Vec4::new(4.0, 6.0, 6.0, 4.0));
        assert_eq!(a / b, Vec4::new(0.25, 2.0 / 3.0, 1.5, 4.0));
    }

    #[test]
    fn assign_operators() {
        let mut a = Vec4::splat(2.0);
        a += Vec4::splat(1.0);
        a -= Vec4::splat(1.0);
        a *= Vec4::splat(3.0);
        a /= Vec4::splat(2.0);
        assert_eq!(a, Vec4::new(3.0, 3.0, 3.0, 3.0));
    }

    #[test]
    fn scalar_arithmetic() {
        let a = Vec4::new(1.0, -2.0, 3.0, -4.0);

        assert_eq!(a * 2.0, Vec4::new(2.0, -4.0, 6.0, -8.0));
        assert_eq!(a / 2.0, Vec4::new(0.5, -1.0, 1.5, -2.0));

        let mut b = Vec4::splat(1.0);
        b *= 4.0;
        b /= 2.0;
        assert_eq!(b, Vec4::splat(2.0));
    }

    #[test]
    fn dot_and_accessors() {
        let a = Vec4::new(1.0, 2.0, 3.0, 4.0);

        assert_eq!(a.x(), 1.0);
        assert_eq!(a.y(), 2.0);
        assert_eq!(a.z(), 3.0);
        assert_eq!(a.w(), 4.0);
        assert_eq!(a.dot(a), 30.0);
    }
}
