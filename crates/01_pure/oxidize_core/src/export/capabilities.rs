//! Headless export capability declarations and shader export format/dialect descriptors.

/// Standalone GPU fragment shader source format exported by shader emitters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderExportFormat {
    /// WebGPU Shading Language (`.wgsl`) for WebGPU and Bevy pipelines.
    Wgsl,
    /// OpenGL ES 3.00 / Shadertoy fragment shader (`.glsl`).
    Glsl,
}

impl ShaderExportFormat {
    /// Short uppercase format label (`"WGSL"` or `"GLSL"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Wgsl => "WGSL",
            Self::Glsl => "GLSL",
        }
    }
}

/// Target GLSL fragment shader dialect for analytical `.frag` GPU exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderDialect {
    /// Standalone WebGL2 / OpenGL ES 3.00 fragment shader (`#version 300 es`).
    WebGl2Es300,
    /// Standalone Shadertoy fragment shader (`void mainImage(out vec4 fragColor, in vec2 fragCoord)`).
    Shadertoy,
}

impl ShaderDialect {
    /// Human-readable label for actions and status confirmations.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::WebGl2Es300 => "WebGL2 GLSL",
            Self::Shadertoy => "Shadertoy GLSL",
        }
    }
}

const DEFAULT_CODE_DISABLED_REASON: &str = "Code and LaTeX model export is unavailable: this tool does not expose a parameterized symbolic solver template.";

const DEFAULT_SHADER_DISABLED_REASON: &str = "WGSL and GLSL shader export is unavailable: this tool does not expose a closed-form analytical 2D fragment field.";

const DEFAULT_COMPUTE_SHADER_DISABLED_REASON: &str = "WebGPU compute WGSL export is unavailable: this tool does not expose a 3D volumetric or grid @compute kernel.";

/// Default explanation shown on non-sonified tools when `WAV` export is unavailable.
pub const DEFAULT_AUDIO_DISABLED_REASON: &str =
    "WAV audio export is unavailable: this tool does not emit sonification frames.";

const DEFAULT_STL_DISABLED: &str =
    "STL export is unavailable: this tool does not generate a 3D triangle mesh.";
const DEFAULT_PLY_DISABLED: &str =
    "PLY export is unavailable: this tool does not generate a 3D mesh or Gaussian splat scene.";
const DEFAULT_OBJ_DISABLED: &str =
    "OBJ export is unavailable: this tool does not generate a 3D triangle mesh.";

/// Declares dataset, figure, audio, code, 3D mesh/splat, and standalone GPU shader export capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportCapabilities {
    /// Whether tabular dataset exports (`CSV`, `JSON`) are supported.
    pub dataset: bool,
    /// Whether offscreen figure exports (`PNG`, `SVG`, `GIF`) are supported.
    pub figure: bool,
    /// Whether 16-bit PCM `.wav` sonification audio export is supported.
    pub audio: bool,
    /// Whether parameterized LaTeX, Rust, and Python code exports (`.tex`, `.rs`, `.py`) are supported.
    pub code: bool,
    /// Whether watertight binary `.stl` 3D solid mesh export is supported.
    pub stl: bool,
    /// Whether binary `.ply` 3D mesh or Gaussian splat export is supported.
    pub ply: bool,
    /// Whether Wavefront `.obj` 3D mesh export is supported.
    pub obj: bool,
    /// Whether standalone GPU fragment shader exports (`WGSL`, `GLSL`, `WebGL2`, `Shadertoy`) are supported.
    pub shader: bool,
    /// Whether standalone WebGPU `@compute` WGSL kernel exports are supported.
    pub compute_shader: bool,
    /// Explanatory text shown when `CSV` / `JSON` export is disabled.
    pub dataset_disabled_reason: &'static str,
    /// Explanatory text shown when `PNG` / `SVG` / `GIF` export is disabled.
    pub figure_disabled_reason: &'static str,
    /// Explanatory text shown when `WAV` audio export is disabled.
    pub audio_disabled_reason: &'static str,
    /// Explanatory text shown when `Code & LaTeX` export is disabled.
    pub code_disabled_reason: &'static str,
    /// Explanatory text shown when `Export STL` is disabled.
    pub stl_disabled_reason: &'static str,
    /// Explanatory text shown when `Export PLY` is disabled.
    pub ply_disabled_reason: &'static str,
    /// Explanatory text shown when `Export OBJ` is disabled.
    pub obj_disabled_reason: &'static str,
    /// Explanatory reason surfaced when WGSL / GLSL shader export is unavailable.
    pub shader_disabled_reason: &'static str,
    /// Explanatory reason surfaced when WebGPU `@compute` WGSL export is unavailable.
    pub compute_shader_disabled_reason: &'static str,
}

impl Default for ExportCapabilities {
    fn default() -> Self {
        Self::plot()
    }
}

impl ExportCapabilities {
    /// Standard capability profile for tools backed by tabular plot series.
    #[must_use]
    pub const fn plot() -> Self {
        Self {
            dataset: true,
            figure: true,
            audio: false,
            code: false,
            stl: false,
            ply: false,
            obj: false,
            shader: false,
            compute_shader: false,
            dataset_disabled_reason: "",
            figure_disabled_reason: "",
            audio_disabled_reason: DEFAULT_AUDIO_DISABLED_REASON,
            code_disabled_reason: DEFAULT_CODE_DISABLED_REASON,
            stl_disabled_reason: DEFAULT_STL_DISABLED,
            ply_disabled_reason: DEFAULT_PLY_DISABLED,
            obj_disabled_reason: DEFAULT_OBJ_DISABLED,
            shader_disabled_reason: DEFAULT_SHADER_DISABLED_REASON,
            compute_shader_disabled_reason: DEFAULT_COMPUTE_SHADER_DISABLED_REASON,
        }
    }

    /// Capability profile for plot tools that also compile standalone `.wgsl`, `.glsl`, and `.frag` shaders.
    #[must_use]
    pub const fn plot_with_shader() -> Self {
        Self::plot().with_shader()
    }

    /// Standard capability profile for plot-backed tools that also expose a [`super::CodeArtifact`].
    #[must_use]
    pub const fn plot_with_code() -> Self {
        Self::plot().with_code()
    }

    /// Enables `Code & LaTeX` export (`Tex`, `Rust`, `Python`) on an existing capability profile.
    #[must_use]
    pub const fn with_code(mut self) -> Self {
        self.code = true;
        self.code_disabled_reason = "";
        self
    }

    /// Capability profile for 2D raster/texture tools without tabular `(X, Y)` datasets.
    #[must_use]
    pub const fn raster_only() -> Self {
        Self {
            dataset: false,
            figure: true,
            audio: false,
            code: false,
            stl: false,
            ply: false,
            obj: false,
            shader: false,
            compute_shader: false,
            dataset_disabled_reason: "CSV and JSON exports are unavailable: this tool renders a 2D raster field rather than tabular (X, Y) series.",
            figure_disabled_reason: "",
            audio_disabled_reason: DEFAULT_AUDIO_DISABLED_REASON,
            code_disabled_reason: DEFAULT_CODE_DISABLED_REASON,
            stl_disabled_reason: DEFAULT_STL_DISABLED,
            ply_disabled_reason: DEFAULT_PLY_DISABLED,
            obj_disabled_reason: DEFAULT_OBJ_DISABLED,
            shader_disabled_reason: DEFAULT_SHADER_DISABLED_REASON,
            compute_shader_disabled_reason: DEFAULT_COMPUTE_SHADER_DISABLED_REASON,
        }
    }

    /// Capability profile for 2D raster/texture tools that also compile standalone `.wgsl`, `.glsl`, and `.frag` shaders.
    #[must_use]
    pub const fn raster_with_shader() -> Self {
        Self::raster_only().with_shader()
    }

    /// Capability profile for analytical calculators that export tabular `CSV` and `JSON` datasets without offscreen figures.
    #[must_use]
    pub const fn dataset_only() -> Self {
        Self {
            dataset: true,
            figure: false,
            audio: false,
            code: false,
            stl: false,
            ply: false,
            obj: false,
            shader: false,
            compute_shader: false,
            dataset_disabled_reason: "",
            figure_disabled_reason: "Figure export is unavailable: this tool computes analytical tables rather than an offscreen plot or raster field.",
            audio_disabled_reason: DEFAULT_AUDIO_DISABLED_REASON,
            code_disabled_reason: DEFAULT_CODE_DISABLED_REASON,
            stl_disabled_reason: DEFAULT_STL_DISABLED,
            ply_disabled_reason: DEFAULT_PLY_DISABLED,
            obj_disabled_reason: DEFAULT_OBJ_DISABLED,
            shader_disabled_reason: DEFAULT_SHADER_DISABLED_REASON,
            compute_shader_disabled_reason: DEFAULT_COMPUTE_SHADER_DISABLED_REASON,
        }
    }

    /// Capability profile for calculators or inspectors without exportable series or figures.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            dataset: false,
            figure: false,
            audio: false,
            code: false,
            stl: false,
            ply: false,
            obj: false,
            shader: false,
            compute_shader: false,
            dataset_disabled_reason: "CSV and JSON exports are unavailable: this tool does not produce tabular plot series.",
            figure_disabled_reason: "Figure export is unavailable: this tool does not render an offscreen plot or raster field.",
            audio_disabled_reason: DEFAULT_AUDIO_DISABLED_REASON,
            code_disabled_reason: DEFAULT_CODE_DISABLED_REASON,
            stl_disabled_reason: DEFAULT_STL_DISABLED,
            ply_disabled_reason: DEFAULT_PLY_DISABLED,
            obj_disabled_reason: DEFAULT_OBJ_DISABLED,
            shader_disabled_reason: DEFAULT_SHADER_DISABLED_REASON,
            compute_shader_disabled_reason: DEFAULT_COMPUTE_SHADER_DISABLED_REASON,
        }
    }

    /// Enables 16-bit PCM `.wav` audio export on an existing capability profile.
    #[must_use]
    pub const fn with_audio(mut self) -> Self {
        self.audio = true;
        self.audio_disabled_reason = "";
        self
    }

    /// Enables watertight `.stl`, `.ply`, and `.obj` 3D solid mesh exports alongside existing capabilities.
    #[must_use]
    pub const fn with_3d_solid(mut self) -> Self {
        self.stl = true;
        self.ply = true;
        self.obj = true;
        self.stl_disabled_reason = "";
        self.ply_disabled_reason = "";
        self.obj_disabled_reason = "";
        self
    }

    /// Enables INRIA-standard `.ply` 3D Gaussian Splatting export while disabling `.stl` and `.obj`.
    #[must_use]
    pub const fn with_3d_splat_ply(mut self) -> Self {
        self.stl = false;
        self.ply = true;
        self.obj = false;
        self.ply_disabled_reason = "";
        self.stl_disabled_reason = "STL export is unavailable: Gaussian Splatting scenes represent volumetric splats rather than triangle meshes; use Export PLY.";
        self.obj_disabled_reason = "OBJ export is unavailable: Gaussian Splatting scenes represent volumetric splats rather than triangle meshes; use Export PLY.";
        self
    }

    /// Capability profile for 3D Gaussian Splatting scenes supporting INRIA-standard `.ply` splat export.
    #[must_use]
    pub const fn splat_ply_only() -> Self {
        let mut caps = Self::none();
        caps.ply = true;
        caps.ply_disabled_reason = "";
        caps.stl_disabled_reason = "STL export is unavailable: Gaussian Splatting scenes represent volumetric splats rather than triangle meshes; use Export PLY.";
        caps.obj_disabled_reason = "OBJ export is unavailable: Gaussian Splatting scenes represent volumetric splats rather than triangle meshes; use Export PLY.";
        caps
    }

    /// Returns `true` when at least one 3D export format (`STL`, `PLY`, or `OBJ`) is supported.
    #[must_use]
    pub const fn has_3d_export(&self) -> bool {
        self.stl || self.ply || self.obj
    }

    /// Enables standalone WebGL2 and Shadertoy `.frag` shader exports on this capability profile.
    #[must_use]
    pub const fn with_shader(mut self) -> Self {
        self.shader = true;
        self.shader_disabled_reason = "";
        self
    }

    /// Enables standalone WebGPU `@compute` `.wgsl` kernel export on this capability profile.
    #[must_use]
    pub const fn with_compute_shader(mut self) -> Self {
        self.compute_shader = true;
        self.compute_shader_disabled_reason = "";
        self
    }
}
