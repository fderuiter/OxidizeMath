using Test
using OxidizeMath

@testset "OxidizeMath.jl C ABI Parity and Diagnostics" begin
    @test !isempty(OxidizeMath.ffi_version())

    A = [2.0 1.0; 5.0 3.0]
    b = [3.0, 8.0]
    x = OxidizeMath.lu_solve(A, b)
    @test isapprox(x, [1.0, 1.0]; atol=1e-12)

    spd = [4.0 1.0; 1.0 3.0]
    b_spd = [1.0, 2.0]
    x_chol = OxidizeMath.cholesky_solve(spd, b_spd)
    @test isapprox(spd * x_chol, b_spd; atol=1e-12)

    A_tall = [1.0 0.0; 1.0 1.0; 1.0 2.0]
    b_tall = [1.0, 3.0, 5.0]
    x_qr, rank = OxidizeMath.qr_least_squares(A_tall, b_tall)
    @test rank == 2
    @test isapprox(x_qr, [1.0, 2.0]; atol=1e-12)

    fit = OxidizeMath.fit_curve([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0])
    @test fit.r_squared > 0.999999

    y = [1.0]
    OxidizeMath.rk4_linear!(reshape([-1.0], 1, 1), [0.0], y, 0.01, 100)
    @test abs(y[1] - exp(-1.0)) < 1e-8

    n = 16
    dx = 2.0 * pi / n
    u = [sin((i - 1) * dx) for i in 1:n]
    OxidizeMath.crank_nicolson_1d!(u, dx, 0.1, 0.05)
    @test abs(u[5] - exp(-0.005)) < 2e-2

    singular = [1.0 2.0; 2.0 4.0]
    @test_throws OxidizeMathError OxidizeMath.lu_solve(singular, b)
    @test_throws OxidizeMathError OxidizeMath.lu_solve(A, [1.0])
end
