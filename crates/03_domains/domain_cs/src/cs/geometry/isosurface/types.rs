pub use oxidize_core::mesh::{Mesh, Point3D};

/// A 3D grid of scalar values, used as input for isosurface extraction.
///
/// The grid data is stored in a flat vector, indexed by `z * width * height + y * width + x`.
#[derive(Debug, Clone)]
pub struct VoxelGrid {
    /// Number of voxels along the X axis.
    width: usize,
    /// Number of voxels along the Y axis.
    height: usize,
    /// Number of voxels along the Z axis.
    depth: usize,
    /// Flat vector of scalar values (e.g., signed distance or density).
    /// Indexing is `z` (slowest) -> `y` -> `x` (fastest).
    data: Vec<f32>,
    /// The physical size of each voxel (dx, dy, dz).
    voxel_size: Point3D,
    /// The physical coordinate of the grid's origin (0,0,0 index).
    origin: Point3D,
}

/// Validation errors returned when constructing or reconfiguring a [`VoxelGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, math_diagnostics::Diagnostic)]
pub enum VoxelGridError {
    /// Grid width, height, or depth was zero or overflowed `usize`.
    InvalidDimensions,
    /// Scalar buffer length did not equal `width * height * depth`.
    DataSizeMismatch,
    /// One or more voxel spacing components were non-positive.
    InvalidVoxelSize,
}

impl std::fmt::Display for VoxelGridError {
    #[verified_engine::verified]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "Grid dimensions must be greater than zero"),
            Self::DataSizeMismatch => {
                write!(f, "Data vector size does not match width * height * depth")
            }
            Self::InvalidVoxelSize => write!(f, "Voxel size components must be strictly positive"),
        }
    }
}

impl std::error::Error for VoxelGridError {}

/// Builder for constructing a validated [`VoxelGrid`].
pub struct VoxelGridBuilder {
    width: Option<usize>,
    height: Option<usize>,
    depth: Option<usize>,
    data: Option<Vec<f32>>,
    voxel_size: Point3D,
    origin: Point3D,
}

impl Default for VoxelGridBuilder {
    #[verified_engine::verified]
    fn default() -> Self {
        Self::new()
    }
}

impl VoxelGridBuilder {
    /// Creates an uninitialized builder with unit voxel spacing and zero origin.
    #[verified_engine::verified]
    pub fn new() -> Self {
        Self {
            width: None,
            height: None,
            depth: None,
            data: None,
            voxel_size: Point3D::new(1.0, 1.0, 1.0),
            origin: Point3D::new(0.0, 0.0, 0.0),
        }
    }

    /// Sets the `(width, height, depth)` voxel counts along the X, Y, and Z axes.
    #[verified_engine::verified]
    pub fn dimensions(mut self, width: usize, height: usize, depth: usize) -> Self {
        self.width = Some(width);
        self.height = Some(height);
        self.depth = Some(depth);
        self
    }

    /// Sets the flat scalar sample buffer ordered `z -> y -> x`.
    #[verified_engine::verified]
    pub fn data(mut self, data: Vec<f32>) -> Self {
        self.data = Some(data);
        self
    }

    /// Sets the physical spacing `(dx, dy, dz)` of each voxel.
    #[verified_engine::verified]
    pub fn voxel_size(mut self, size: Point3D) -> Self {
        self.voxel_size = size;
        self
    }

    /// Sets the world-space coordinate of grid index `(0, 0, 0)`.
    #[verified_engine::verified]
    pub fn origin(mut self, origin: Point3D) -> Self {
        self.origin = origin;
        self
    }

    /// Validates dimensions, buffer size, and spacing and returns a [`VoxelGrid`].
    #[verified_engine::verified]
    pub fn build(self) -> Result<VoxelGrid, VoxelGridError> {
        let width = self.width.ok_or(VoxelGridError::InvalidDimensions)?;
        let height = self.height.ok_or(VoxelGridError::InvalidDimensions)?;
        let depth = self.depth.ok_or(VoxelGridError::InvalidDimensions)?;
        let data = self.data.ok_or(VoxelGridError::DataSizeMismatch)?;

        if width == 0 || height == 0 || depth == 0 {
            return Err(VoxelGridError::InvalidDimensions);
        }

        let expected_len = width
            .checked_mul(height)
            .and_then(|wh| wh.checked_mul(depth))
            .ok_or(VoxelGridError::InvalidDimensions)?;
        if data.len() != expected_len {
            return Err(VoxelGridError::DataSizeMismatch);
        }

        if !self.voxel_size.is_finite()
            || !self.origin.is_finite()
            || self.voxel_size.x <= 0.0
            || self.voxel_size.y <= 0.0
            || self.voxel_size.z <= 0.0
        {
            return Err(VoxelGridError::InvalidVoxelSize);
        }

        Ok(VoxelGrid {
            width,
            height,
            depth,
            data,
            voxel_size: self.voxel_size,
            origin: self.origin,
        })
    }
}

impl VoxelGrid {
    /// Returns a new [`VoxelGridBuilder`] for constructing a [`VoxelGrid`].
    #[verified_engine::verified]
    pub fn builder() -> VoxelGridBuilder {
        VoxelGridBuilder::new()
    }

    /// Returns the number of voxels along the X axis.
    #[verified_engine::verified]
    pub fn width(&self) -> usize {
        self.width
    }
    /// Returns the number of voxels along the Y axis.
    #[verified_engine::verified]
    pub fn height(&self) -> usize {
        self.height
    }
    /// Returns the number of voxels along the Z axis.
    #[verified_engine::verified]
    pub fn depth(&self) -> usize {
        self.depth
    }
    /// Returns an immutable slice of the flat scalar sample buffer (`z -> y -> x` order).
    #[verified_engine::verified]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Mutable access to the underlying flat scalar buffer (`z -> y -> x` order) for zero-allocation updates.
    #[verified_engine::verified]
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Writes `value` at `(x, y, z)` if within grid bounds.
    #[inline]
    #[verified_engine::verified]
    pub fn set(&mut self, x: usize, y: usize, z: usize, value: f32) {
        if x < self.width && y < self.height && z < self.depth {
            let idx = (z * self.height + y) * self.width + x;
            if idx < self.data.len() {
                self.data[idx] = value;
            }
        }
    }

    /// Reconfigures dimensions, spacing, and origin in-place, reusing existing capacity when sufficient.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn reconfigure_in_place(
        &mut self,
        dims: (usize, usize, usize),
        voxel_size: Point3D,
        origin: Point3D,
    ) -> Result<(), VoxelGridError> {
        let (width, height, depth) = dims;
        if width == 0 || height == 0 || depth == 0 {
            return Err(VoxelGridError::InvalidDimensions);
        }
        if voxel_size.x <= 0.0 || voxel_size.y <= 0.0 || voxel_size.z <= 0.0 {
            return Err(VoxelGridError::InvalidVoxelSize);
        }
        let total = width
            .checked_mul(height)
            .and_then(|wh| wh.checked_mul(depth))
            .ok_or(VoxelGridError::InvalidDimensions)?;
        self.width = width;
        self.height = height;
        self.depth = depth;
        self.voxel_size = voxel_size;
        self.origin = origin;
        self.data.resize(total, 0.0);
        Ok(())
    }
    /// Returns the physical spacing `(dx, dy, dz)` of each voxel.
    #[verified_engine::verified]
    pub fn voxel_size(&self) -> &Point3D {
        &self.voxel_size
    }
    /// Returns the world-space coordinate of grid index `(0, 0, 0)`.
    #[verified_engine::verified]
    pub fn origin(&self) -> &Point3D {
        &self.origin
    }

    /// Updates the physical voxel spacing after verifying all components are strictly positive.
    #[verified_engine::verified]
    pub fn set_voxel_size(&mut self, size: Point3D) -> Result<(), VoxelGridError> {
        if size.x <= 0.0 || size.y <= 0.0 || size.z <= 0.0 {
            return Err(VoxelGridError::InvalidVoxelSize);
        }
        self.voxel_size = size;
        Ok(())
    }

    /// Updates the world-space origin coordinate of grid index `(0, 0, 0)`.
    #[verified_engine::verified]
    pub fn set_origin(&mut self, origin: Point3D) {
        self.origin = origin;
    }
    /// Retrieves the value at the given grid index (x, y, z).
    ///
    /// Returns `0.0` if the coordinates are out of bounds.
    #[inline]
    #[verified_engine::verified]
    pub fn get(&self, x: usize, y: usize, z: usize) -> f32 {
        if x >= self.width || y >= self.height || z >= self.depth {
            return 0.0; // Boundary condition
        }
        // Sentinel: Prevent panic if data buffer is malformed (smaller than dimensions imply)
        let idx = z
            .checked_mul(self.width)
            .and_then(|val| val.checked_mul(self.height))
            .and_then(|val| val.checked_add(y.checked_mul(self.width)?))
            .and_then(|val| val.checked_add(x));

        match idx {
            Some(i) => self.data.get(i).copied().unwrap_or(0.0),
            None => 0.0,
        }
    }
}
