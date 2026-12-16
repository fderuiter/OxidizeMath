using Test
using OxidizeMath

@testset "OxidizeMath.jl C ABI Parity and Diagnostics" begin
    @test !isempty(ffi_version())

    @test OXIDIZE_STATUS_OK == Int32(0)
    @test OXIDIZE_STATUS_INTERNAL_ERROR == Int32(99)
    @test OXIDIZE_FIT_MODEL_LINEAR == Int32(0)
    @test OXIDIZE_FIT_MODEL_SINUSOIDAL == Int32(8)
    @test OXIDIZE_BOUNDARY_CONDITION_PERIODIC == Int32(0)
    @test OXIDIZE_BOUNDARY_CONDITION_DIRICHLET == Int32(2)

    A = [2.0 1.0; 5.0 3.0]
    b = [3.0, 8.0]
    x = lu_solve(A, b)
    @test isapprox(x, [1.0, 1.0]; atol=1e-12)

    A32 = Float32[2.0 1.0; 5.0 3.0]
    b32 = Float32[3.0, 8.0]
    x32 = lu_solve_f32(A32, b32)
    @test isapprox(x32, Float32[1.0, 1.0]; atol=1e-5)

    spd = [4.0 1.0; 1.0 3.0]
    b_spd = [1.0, 2.0]
    x_chol = cholesky_solve(spd, b_spd)
    @test isapprox(spd * x_chol, b_spd; atol=1e-12)

    A_tall = [1.0 0.0; 1.0 1.0; 1.0 2.0]
    b_tall = [1.0, 3.0, 5.0]
    x_qr, rank = qr_least_squares(A_tall, b_tall)
    @test rank == 2
    @test isapprox(x_qr, [1.0, 2.0]; atol=1e-12)

    fit = fit_curve([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0]; model=OXIDIZE_FIT_MODEL_LINEAR)
    @test fit.r_squared > 0.999999
    @test fit.degree == 1
    @test fit.valid_points == 4
    @test isapprox(fit.coeffs, [1.0, 2.0]; atol=1e-12)

    y = [1.0]
    rk4_linear!(reshape([-1.0], 1, 1), [0.0], y, 0.01, 100)
    @test abs(y[1] - exp(-1.0)) < 1e-8

    n = 16
    dx = 2.0 * pi / n
    u = [sin((i - 1) * dx) for i in 1:n]
    crank_nicolson_1d!(u, dx, 0.1, 0.05; bc=OXIDIZE_BOUNDARY_CONDITION_PERIODIC)
    @test abs(u[5] - exp(-0.005)) < 2e-2

    fft_buf = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0]
    fft_1d_inplace!(fft_buf; inverse=false)
    fft_1d_inplace!(fft_buf; inverse=true)
    @test isapprox(fft_buf, [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0]; atol=1e-12)

    singular = [1.0 2.0; 2.0 4.0]
    err_sing = try
        lu_solve(singular, b)
        nothing
    catch e
        e
    end
    @test err_sing isa OxidizeMathError
    @test err_sing.status == OXIDIZE_STATUS_SINGULAR_MATRIX

    @test_throws OxidizeMathError lu_solve(A, [1.0])
    @test_throws OxidizeMathError fft_1d_inplace!([1.0, 0.0, 2.0, 0.0, 3.0, 0.0])

    u_dir = zeros(Float64, 11)
    crank_nicolson_1d!(
        u_dir,
        0.1,
        0.5,
        0.1;
        steps=200,
        bc=OXIDIZE_BOUNDARY_CONDITION_DIRICHLET,
        dirichlet_value=25.0,
    )
    @test abs(u_dir[6] - 25.0) < 1e-3

    err_nan = try
        crank_nicolson_1d!(
            zeros(Float64, 11),
            0.1,
            0.5,
            0.05;
            steps=1,
            bc=OXIDIZE_BOUNDARY_CONDITION_DIRICHLET,
            dirichlet_value=NaN,
        )
        nothing
    catch e
        e
    end
    @test err_nan isa OxidizeMathError
    @test err_nan.status == OXIDIZE_STATUS_INVALID_PARAMETER

    err_bad_model = try
        fit_curve([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0]; model=Int32(99))
        nothing
    catch e
        e
    end
    @test err_bad_model isa OxidizeMathError
    @test err_bad_model.status == OXIDIZE_STATUS_INVALID_PARAMETER

    err_bad_bc = try
        crank_nicolson_1d!(zeros(Float64, 11), 0.1, 0.5, 0.05; steps=1, bc=Int32(-1))
        nothing
    catch e
        e
    end
    @test err_bad_bc isa OxidizeMathError
    @test err_bad_bc.status == OXIDIZE_STATUS_INVALID_PARAMETER
end
