//! Core foundation and Tier 2 engine variants for [`crate::error::Error`].

macro_rules! facade_error_shard_core {
    (
        @chain [ $($rest:ident),* ]
        io: { $($io:tt)* },
        acc: { $($acc:tt)* }
    ) => {
        define_sharded_facade_error! {
            @chain [ $($rest),* ]
            io: { $($io)* },
            acc: {
                $($acc)*
                /// Foundational `#![no_std]` byte-arena error.
                Arena(ArenaError),
                /// Diagnostic bus emission error.
                Diagnostic(DiagnosticError),
                /// Differential-equation and stochastic integrator engine error.
                Diffeq(DiffeqError),
                /// Kalman filter tracking error.
                Kalman(KalmanError),
                /// Partial differential equation and SPDE engine error.
                Pde(PdeError),
                /// Foundational `#![no_std]` spectral and wavelet transform engine error.
                Spectral(SpectralError),
                /// AST evaluation error.
                Eval(EvalError),
                /// Zero-allocation curve-fitting solver error.
                Fit(FitError),
                /// Zero-allocation optimal-control, DP, MFG, and Nash solver error.
                Opt(OptError),
                /// AST-to-GLSL transpilation error.
                Glsl(GlslError),
                /// Exact integer Bareiss determinant error.
                IntBareiss(IntBareissError),
                /// AST lexer error.
                Lex(LexError),
                /// Foundational `#![no_std]` linear algebra engine error.
                Linalg(LinalgError),
                /// Foundational mathematical kernel error.
                Math(MathError),
                /// Foundational `math_commons` umbrella error.
                MathCommons(MathCommonsError),
                /// Foundational `math_scalars` CSR validation error.
                Csr(CsrError),
                /// Foundational `math_scalars` error.
                Scalar(ScalarError),
                /// AST parser error.
                Parse(ParseError),
                /// Quasi-Monte Carlo sequence configuration or slice length error.
                Qmc(QmcError),
                /// Bounded or scalar PRNG sampling error.
                Rng(RngError),
                /// AST-to-WGSL/GLSL shader emission error.
                ShaderEmit(ShaderEmitError),
                /// Foundational `#![no_std]` symbolic DAG, polynomial, and reverse-AD engine error.
                Symbolic(SymbolicError),
            }
        }
    };
}
