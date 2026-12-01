use std::{arch::asm, primitive};

use approx::{AbsDiffEq, RelativeEq, relative_ne};
use num_traits::{AsPrimitive, Float};

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Vec3<T> {
    x: T,
    y: T,
    z: T,
}

impl<
    T: Copy
        + std::ops::Mul<Output = T>
        + std::ops::Div<Output = T>
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + num_traits::AsPrimitive<f32>
        + num_traits::AsPrimitive<f64>,
> Vec3<T>
{
    pub fn new(x: T, y: T, z: T) -> Vec3<T> {
        Vec3 { x, y, z }
    }

    pub fn as_vec3_f32(&self) -> Vec3<f32> {
        Vec3::new(self.x.as_(), self.y.as_(), self.z.as_())
    }
    pub fn as_vec3_f64(&self) -> Vec3<f64> {
        Vec3::new(self.x.as_(), self.y.as_(), self.z.as_())
    }

    pub fn length_f32(&self) -> f32 {
        <T as AsPrimitive<f32>>::as_(self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    pub fn length_f64(&self) -> f64 {
        <T as AsPrimitive<f64>>::as_(self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    pub fn length_sqrt(&self) -> T {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    pub fn normalize_f32(&self) -> Vec3<f32> {
        let len = self.length_f32();
        self.as_vec3_f32() / len
    }
    pub fn normalize_f64(&self) -> Vec3<f64> {
        let len = self.length_f64();
        self.as_vec3_f64() / len
    }
}

// 1. RelativeEq requires AbsDiffEq as a supertrait
impl<T: AbsDiffEq> AbsDiffEq for Vec3<T>
where
    T::Epsilon: Clone,
{
    type Epsilon = T::Epsilon;

    fn default_epsilon() -> Self::Epsilon {
        T::default_epsilon()
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        T::abs_diff_eq(&self.x, &other.x, epsilon.clone())
            && T::abs_diff_eq(&self.y, &other.y, epsilon.clone())
            && T::abs_diff_eq(&self.z, &other.z, epsilon)
    }
}

// 2. Implement RelativeEq by delegating to T
impl<T: RelativeEq> RelativeEq for Vec3<T>
where
    T::Epsilon: Clone,
{
    fn default_max_relative() -> Self::Epsilon {
        T::default_max_relative()
    }

    fn relative_eq(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        T::relative_eq(&self.x, &other.x, epsilon.clone(), max_relative.clone())
            && T::relative_eq(&self.y, &other.y, epsilon.clone(), max_relative.clone())
            && T::relative_eq(&self.z, &other.z, epsilon, max_relative)
    }
}

impl<T: std::ops::Add<T2, Output = T3>, T2: std::ops::Div<Output = T3> + Copy, T3: Copy>
    std::ops::Add<Vec3<T2>> for Vec3<T>
{
    type Output = Vec3<T3>;
    fn add(self, rhs: Vec3<T2>) -> Self::Output {
        Vec3 {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}
impl<T: std::ops::Sub<T2, Output = T3>, T2: std::ops::Div<Output = T3> + Copy, T3: Copy>
    std::ops::Sub<Vec3<T2>> for Vec3<T>
{
    type Output = Vec3<T3>;
    fn sub(self, rhs: Vec3<T2>) -> Self::Output {
        Vec3 {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}
impl<T: std::ops::Mul<T2, Output = T3> + Copy, T2: std::ops::Div<Output = T3> + Copy, T3: Copy>
    std::ops::Mul<T2> for Vec3<T>
{
    type Output = Vec3<T3>;

    fn mul(self, rhs: T2) -> Self::Output {
        Vec3 {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

impl<T: std::ops::Div<T2, Output = T3> + Copy, T2: std::ops::Div<Output = T3> + Copy, T3: Copy>
    std::ops::Div<T2> for Vec3<T>
{
    type Output = Vec3<T3>;

    fn div(self, rhs: T2) -> Self::Output {
        Vec3 {
            x: self.x / rhs,
            y: self.y / rhs,
            z: self.z / rhs,
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn add_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        let vec2 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(vec1 + vec2, Vec3::new(2.0, 4.0, 6.0));
    }
    #[test]
    fn sub_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        let vec2 = Vec3::new(2.0, 6.0, 5.0);
        assert_relative_eq!(vec1 - vec2, Vec3::new(-1.0, -4.0, -2.0));
    }
    #[test]
    fn mul_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(vec1 * 2.0, Vec3::new(2.0, 4.0, 6.0));
    }
    #[test]
    fn div_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(vec1 / 2.0, Vec3::new(0.5, 1.0, 1.5));
    }
    #[test]
    fn length_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(vec1.length_f32(), 3.7416575);
    }
    #[test]
    fn length_f64_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(vec1.length_f64(), 3.7416573867739413);
    }
    #[test]
    fn length_sqrt_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(vec1.length_sqrt(), 14.0);
    }
    #[test]
    fn normalize_f32_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(
            vec1.normalize_f32(),
            Vec3::new(0.26726124, 0.5345225, 0.8017837)
        );
        assert_relative_eq!(vec1.normalize_f32().length_f32(), 1.0);
    }
    #[test]
    fn normalize_f64_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(
            vec1.normalize_f64(),
            Vec3::new(0.2672612419124244, 0.5345224838248488, 0.8017837257372732)
        );
        assert_relative_eq!(vec1.normalize_f64().length_f64(), 1.0);
    }
}
