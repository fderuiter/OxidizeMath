// [cite:engine_pde]
use crate::error::PdeError;
use math_scalars::{RealField, flatten_2d_index, flatten_3d_index};

#[inline]
pub(super) fn check_1d<T>(u: &[T], n: usize, x: usize) -> Result<(), PdeError> {
    if x >= n {
        return Err(PdeError::IndexOutOfBounds {
            axis: "x",
            index: x,
            len: n,
        });
    }
    if u.len() < n {
        return Err(PdeError::BufferTooSmall {
            buffer: "u",
            required: n,
            actual: u.len(),
        });
    }
    Ok(())
}

#[inline]
pub(super) fn check_2d<T>(
    u: &[T],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
) -> Result<(), PdeError> {
    if x >= width {
        return Err(PdeError::IndexOutOfBounds {
            axis: "x",
            index: x,
            len: width,
        });
    }
    if y >= height {
        return Err(PdeError::IndexOutOfBounds {
            axis: "y",
            index: y,
            len: height,
        });
    }
    let total = width * height;
    if u.len() < total {
        return Err(PdeError::BufferTooSmall {
            buffer: "u",
            required: total,
            actual: u.len(),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn check_3d<T>(
    u: &[T],
    width: usize,
    height: usize,
    depth: usize,
    x: usize,
    y: usize,
    z: usize,
) -> Result<(), PdeError> {
    if x >= width {
        return Err(PdeError::IndexOutOfBounds {
            axis: "x",
            index: x,
            len: width,
        });
    }
    if y >= height {
        return Err(PdeError::IndexOutOfBounds {
            axis: "y",
            index: y,
            len: height,
        });
    }
    if z >= depth {
        return Err(PdeError::IndexOutOfBounds {
            axis: "z",
            index: z,
            len: depth,
        });
    }
    let total = width * height * depth;
    if u.len() < total {
        return Err(PdeError::BufferTooSmall {
            buffer: "u",
            required: total,
            actual: u.len(),
        });
    }
    Ok(())
}

#[inline]
pub(super) fn dirichlet_axis_grad<T: RealField>(
    i: usize,
    len: usize,
    inv_h: T,
    inv_two_h: T,
    sample: impl Fn(usize) -> T,
) -> T {
    if len <= 1 {
        return T::ZERO;
    }
    if len == 2 {
        return (sample(1) - sample(0)) * inv_h;
    }
    let three = T::from_f64(3.0);
    let four = T::from_f64(4.0);
    if i == 0 {
        (-three * sample(0) + four * sample(1) - sample(2)) * inv_two_h
    } else if i + 1 == len {
        (three * sample(len - 1) - four * sample(len - 2) + sample(len - 3)) * inv_two_h
    } else {
        (sample(i + 1) - sample(i - 1)) * inv_two_h
    }
}

#[inline]
pub(super) fn dirichlet_val_1d<T: Copy>(u: &[T], n: usize, x: usize, val: T) -> T {
    if x == 0 || x + 1 == n { val } else { u[x] }
}

#[inline]
pub(super) fn dirichlet_val_2d<T: Copy>(
    u: &[T],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    val: T,
) -> T {
    if x == 0 || x + 1 == width || y == 0 || y + 1 == height {
        val
    } else {
        u[flatten_2d_index(x, y, width)]
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn dirichlet_val_3d<T: Copy>(
    u: &[T],
    width: usize,
    height: usize,
    depth: usize,
    x: usize,
    y: usize,
    z: usize,
    val: T,
) -> T {
    if x == 0 || x + 1 == width || y == 0 || y + 1 == height || z == 0 || z + 1 == depth {
        val
    } else {
        u[flatten_3d_index(x, y, z, width, height)]
    }
}

#[inline]
pub(super) fn dirichlet_ghost_1d<T: Copy>(u: &[T], n: usize, x: usize, val: T) -> (T, T, T) {
    let prev = if x > 0 { u[x - 1] } else { val };
    let next = if x + 1 < n { u[x + 1] } else { val };
    (prev, u[x], next)
}

#[inline]
pub(super) fn dirichlet_ghost_2d<T: Copy>(
    u: &[T],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    val: T,
) -> (T, T, T, T, T) {
    let curr = u[flatten_2d_index(x, y, width)];
    let left = if x > 0 {
        u[flatten_2d_index(x - 1, y, width)]
    } else {
        val
    };
    let right = if x + 1 < width {
        u[flatten_2d_index(x + 1, y, width)]
    } else {
        val
    };
    let up = if y > 0 {
        u[flatten_2d_index(x, y - 1, width)]
    } else {
        val
    };
    let down = if y + 1 < height {
        u[flatten_2d_index(x, y + 1, width)]
    } else {
        val
    };
    (curr, left, right, up, down)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn dirichlet_ghost_3d<T: Copy>(
    u: &[T],
    width: usize,
    height: usize,
    depth: usize,
    x: usize,
    y: usize,
    z: usize,
    val: T,
) -> (T, [T; 6]) {
    let curr = u[flatten_3d_index(x, y, z, width, height)];
    let xm = if x > 0 {
        u[flatten_3d_index(x - 1, y, z, width, height)]
    } else {
        val
    };
    let xp = if x + 1 < width {
        u[flatten_3d_index(x + 1, y, z, width, height)]
    } else {
        val
    };
    let ym = if y > 0 {
        u[flatten_3d_index(x, y - 1, z, width, height)]
    } else {
        val
    };
    let yp = if y + 1 < height {
        u[flatten_3d_index(x, y + 1, z, width, height)]
    } else {
        val
    };
    let zm = if z > 0 {
        u[flatten_3d_index(x, y, z - 1, width, height)]
    } else {
        val
    };
    let zp = if z + 1 < depth {
        u[flatten_3d_index(x, y, z + 1, width, height)]
    } else {
        val
    };
    (curr, [xm, xp, ym, yp, zm, zp])
}
