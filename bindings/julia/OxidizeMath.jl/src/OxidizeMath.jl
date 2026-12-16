module OxidizeMath

using Libdl

include("abi_generated.jl")

export OxidizeMathError,
       lu_solve,
       lu_solve_f32,
       cholesky_solve,
       qr_least_squares,
       fit_curve,
       rk4_linear!,
       crank_nicolson_1d!,
       fft_1d_inplace!,
       ffi_version

function empty_diag()
    OxidizeDiagnosticBuffer(
        Int32(0),
        Int32(0),
        Csize_t(0),
        ntuple(_ -> UInt8(0), 64),
        ntuple(_ -> UInt8(0), 32),
        ntuple(_ -> UInt8(0), 256),
        ntuple(_ -> UInt8(0), 256),
    )
end

function cbuf_to_string(buf::NTuple{N,UInt8}) where {N}
    bytes = collect(buf)
    idx = findfirst(==(UInt8(0)), bytes)
    len = idx === nothing ? N : idx - 1
    return String(bytes[1:len])
end

struct OxidizeMathError <: Exception
    status::Int32
    error_type::String
    code::String
    message::String
    fields::String
end

function Base.showerror(io::IO, e::OxidizeMathError)
    print(io, "OxidizeMathError(status=", e.status, ", code=", e.code, "): ", e.message)
end

function lib_path()
    if haskey(ENV, "OXIDIZE_FFI_LIB") && !isempty(ENV["OXIDIZE_FFI_LIB"])
        return ENV["OXIDIZE_FFI_LIB"]
    end
    ext = Sys.isapple() ? "dylib" : (Sys.iswindows() ? "dll" : "so")
    prefix = Sys.iswindows() ? "" : "lib"
    libname = "$(prefix)oxidize_ffi.$(ext)"
    candidates = [
        normpath(joinpath(@__DIR__, "..", "..", "..", "..", "lib", libname)),
        normpath(joinpath(@__DIR__, "..", "..", "..", "lib", libname)),
        normpath(joinpath(@__DIR__, "..", "..", "..", "..", "target", "release", libname)),
    ]
    for candidate in candidates
        if isfile(candidate)
            return candidate
        end
    end
    error(
        "Could not locate $(libname). Set ENV[\"OXIDIZE_FFI_LIB\"] or build `oxidize_ffi`. " *
        "Checked locations: " * join(candidates, ", ")
    )
end

const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

function _sym(name::Symbol)
    if _LIB_HANDLE[] == C_NULL
        _LIB_HANDLE[] = Libdl.dlopen(lib_path())
    end
    return Libdl.dlsym(_LIB_HANDLE[], name)
end

function _check_status(status::Int32, diag::Ref{OxidizeDiagnosticBuffer})
    if status != OXIDIZE_STATUS_OK
        d = diag[]
        throw(OxidizeMathError(
            status,
            cbuf_to_string(d.error_type),
            cbuf_to_string(d.code),
            cbuf_to_string(d.message),
            cbuf_to_string(d.fields),
        ))
    end
    return nothing
end

function ffi_version()::String
    ptr = ccall(_sym(:oxidize_ffi_version), Cstring, ())
    return unsafe_string(ptr)
end

function _to_row_major(A::AbstractMatrix{T})::Vector{T} where {T<:AbstractFloat}
    m, n = size(A)
    out = Vector{T}(undef, m * n)
    idx = 1
    @inbounds for i in 1:m, j in 1:n
        out[idx] = A[i, j]
        idx += 1
    end
    return out
end

function lu_solve(A::AbstractMatrix{Float64}, b::AbstractVector{Float64})::Vector{Float64}
    n = size(A, 1)
    a_flat = _to_row_major(A)
    b_vec = collect(Float64, b)
    x = zeros(Float64, n)
    diag = Ref(empty_diag())
    GC.@preserve a_flat b_vec x diag begin
        st = ccall(
            _sym(:oxidize_linalg_lu_solve_f64),
            Int32,
            (OxidizeSliceF64, OxidizeSliceF64, OxidizeMutSliceF64, Csize_t, Ptr{OxidizeDiagnosticBuffer}),
            OxidizeSliceF64(pointer(a_flat), length(a_flat)),
            OxidizeSliceF64(pointer(b_vec), length(b_vec)),
            OxidizeMutSliceF64(pointer(x), length(x)),
            Csize_t(n),
            Base.unsafe_convert(Ptr{OxidizeDiagnosticBuffer}, diag),
        )
        _check_status(st, diag)
    end
    return x
end

function lu_solve_f32(A::AbstractMatrix{Float32}, b::AbstractVector{Float32})::Vector{Float32}
    n = size(A, 1)
    a_flat = _to_row_major(A)
    b_vec = collect(Float32, b)
    x = zeros(Float32, n)
    diag = Ref(empty_diag())
    GC.@preserve a_flat b_vec x diag begin
        st = ccall(
            _sym(:oxidize_linalg_lu_solve_f32),
            Int32,
            (OxidizeSliceF32, OxidizeSliceF32, OxidizeMutSliceF32, Csize_t, Ptr{OxidizeDiagnosticBuffer}),
            OxidizeSliceF32(pointer(a_flat), length(a_flat)),
            OxidizeSliceF32(pointer(b_vec), length(b_vec)),
            OxidizeMutSliceF32(pointer(x), length(x)),
            Csize_t(n),
            Base.unsafe_convert(Ptr{OxidizeDiagnosticBuffer}, diag),
        )
        _check_status(st, diag)
    end
    return x
end

function cholesky_solve(A::AbstractMatrix{Float64}, b::AbstractVector{Float64})::Vector{Float64}
    n = size(A, 1)
    a_flat = _to_row_major(A)
    b_vec = collect(Float64, b)
    x = zeros(Float64, n)
    diag = Ref(empty_diag())
    GC.@preserve a_flat b_vec x diag begin
        st = ccall(
            _sym(:oxidize_linalg_cholesky_solve_f64),
            Int32,
            (OxidizeSliceF64, OxidizeSliceF64, OxidizeMutSliceF64, Csize_t, Ptr{OxidizeDiagnosticBuffer}),
            OxidizeSliceF64(pointer(a_flat), length(a_flat)),
            OxidizeSliceF64(pointer(b_vec), length(b_vec)),
            OxidizeMutSliceF64(pointer(x), length(x)),
            Csize_t(n),
            Base.unsafe_convert(Ptr{OxidizeDiagnosticBuffer}, diag),
        )
        _check_status(st, diag)
    end
    return x
end

function qr_least_squares(A::AbstractMatrix{Float64}, b::AbstractVector{Float64})
    m, n = size(A)
    a_flat = _to_row_major(A)
    b_vec = collect(Float64, b)
    x = zeros(Float64, n)
    rank_ref = Ref{Csize_t}(0)
    diag = Ref(empty_diag())
    GC.@preserve a_flat b_vec x rank_ref diag begin
        st = ccall(
            _sym(:oxidize_linalg_qr_least_squares_f64),
            Int32,
            (OxidizeSliceF64, Csize_t, Csize_t, OxidizeSliceF64, OxidizeMutSliceF64, Ptr{Csize_t}, Ptr{OxidizeDiagnosticBuffer}),
            OxidizeSliceF64(pointer(a_flat), length(a_flat)),
            Csize_t(m),
            Csize_t(n),
            OxidizeSliceF64(pointer(b_vec), length(b_vec)),
            OxidizeMutSliceF64(pointer(x), length(x)),
            Base.unsafe_convert(Ptr{Csize_t}, rank_ref),
            Base.unsafe_convert(Ptr{OxidizeDiagnosticBuffer}, diag),
        )
        _check_status(st, diag)
    end
    return (x, Int(rank_ref[]))
end

function fit_curve(
    xs::Vector{Float64},
    ys::Vector{Float64};
    model::Int32=OXIDIZE_FIT_MODEL_LINEAR,
    log_mode::Bool=false,
)
    res = Ref(OxidizeFitResult(ntuple(_ -> 0.0, 5), Csize_t(0), 0.0, 0.0, Csize_t(0), Csize_t(0)))
    diag = Ref(empty_diag())
    GC.@preserve xs ys res diag begin
        st = ccall(
            _sym(:oxidize_opt_fit_model_f64),
            Int32,
            (OxidizeSliceF64, OxidizeSliceF64, Int32, Bool, Ptr{OxidizeFitResult}, Ptr{OxidizeDiagnosticBuffer}),
            OxidizeSliceF64(pointer(xs), length(xs)),
            OxidizeSliceF64(pointer(ys), length(ys)),
            model,
            log_mode,
            Base.unsafe_convert(Ptr{OxidizeFitResult}, res),
            Base.unsafe_convert(Ptr{OxidizeDiagnosticBuffer}, diag),
        )
        _check_status(st, diag)
    end
    r = res[]
    return (
        coeffs=collect(r.coeffs[1:Int(r.coeff_len)]),
        r_squared=r.r_squared,
        rmse=r.rmse,
        degree=Int(r.degree),
        valid_points=Int(r.valid_points),
    )
end

function rk4_linear!(A::AbstractMatrix{Float64}, b::Vector{Float64}, y::Vector{Float64}, dt::Float64, steps::Int)
    dim = length(y)
    a_flat = _to_row_major(A)
    diag = Ref(empty_diag())
    GC.@preserve a_flat b y diag begin
        st = ccall(
            _sym(:oxidize_diffeq_rk4_linear_f64),
            Int32,
            (OxidizeSliceF64, OxidizeSliceF64, OxidizeMutSliceF64, Csize_t, Float64, Csize_t, Ptr{OxidizeDiagnosticBuffer}),
            OxidizeSliceF64(pointer(a_flat), length(a_flat)),
            OxidizeSliceF64(pointer(b), length(b)),
            OxidizeMutSliceF64(pointer(y), length(y)),
            Csize_t(dim),
            dt,
            Csize_t(steps),
            Base.unsafe_convert(Ptr{OxidizeDiagnosticBuffer}, diag),
        )
        _check_status(st, diag)
    end
    return y
end

function crank_nicolson_1d!(
    u::Vector{Float64},
    dx::Float64,
    diffusivity::Float64,
    dt::Float64;
    steps::Int=1,
    bc::Int32=OXIDIZE_BOUNDARY_CONDITION_PERIODIC,
    dirichlet_value::Float64=0.0,
)
    diag = Ref(empty_diag())
    GC.@preserve u diag begin
        st = ccall(
            _sym(:oxidize_pde_crank_nicolson_1d_f64),
            Int32,
            (OxidizeMutSliceF64, Float64, Float64, Float64, Csize_t, Int32, Float64, Ptr{OxidizeDiagnosticBuffer}),
            OxidizeMutSliceF64(pointer(u), length(u)),
            dx,
            diffusivity,
            dt,
            Csize_t(steps),
            bc,
            dirichlet_value,
            Base.unsafe_convert(Ptr{OxidizeDiagnosticBuffer}, diag),
        )
        _check_status(st, diag)
    end
    return u
end

function fft_1d_inplace!(interleaved::Vector{Float64}; inverse::Bool=false)::Vector{Float64}
    diag = Ref(empty_diag())
    GC.@preserve interleaved diag begin
        st = ccall(
            _sym(:oxidize_pde_fft_1d_inplace_f64),
            Int32,
            (OxidizeMutSliceF64, Bool, Ptr{OxidizeDiagnosticBuffer}),
            OxidizeMutSliceF64(pointer(interleaved), length(interleaved)),
            inverse,
            Base.unsafe_convert(Ptr{OxidizeDiagnosticBuffer}, diag),
        )
        _check_status(st, diag)
    end
    return interleaved
end

end
