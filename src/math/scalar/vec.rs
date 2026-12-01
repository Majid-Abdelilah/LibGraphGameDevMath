use std::primitive;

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
        + num_traits::AsPrimitive<f32>,
> Vec3<T>
{
    pub fn new(x: T, y: T, z: T) -> Vec3<T> {
        Vec3 { x, y, z }
    }

    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z)
            .as_()
            .sqrt()
    }
}

impl<T: std::ops::Add<Output = T>> std::ops::Add for Vec3<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Vec3 {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}
impl<T: std::ops::Sub<Output = T>> std::ops::Sub for Vec3<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Vec3 {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}
impl<T: std::ops::Mul<Output = T> + Copy> std::ops::Mul<T> for Vec3<T> {
    type Output = Self;

    fn mul(self, rhs: T) -> Self::Output {
        Vec3 {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

impl<T: std::ops::Div<Output = T> + Copy> std::ops::Div<T> for Vec3<T> {
    type Output = Self;

    fn div(self, rhs: T) -> Self::Output {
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
        assert_eq!(vec1 + vec2, Vec3::new(2.0, 4.0, 6.0));
    }
    #[test]
    fn sub_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        let vec2 = Vec3::new(2.0, 6.0, 5.0);
        assert_eq!(vec1 - vec2, Vec3::new(-1.0, -4.0, -2.0));
    }
    #[test]
    fn mul_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_eq!(vec1 * 2.0, Vec3::new(2.0, 4.0, 6.0));
    }
    #[test]
    fn div_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_eq!(vec1 / 2.0, Vec3::new(0.5, 1.0, 1.5));
    }
    #[test]
    fn length_vec3() {
        let vec1 = Vec3::new(1.0, 2.0, 3.0);
        assert_relative_eq!(vec1.length(), 3.7416575);
    }
}
