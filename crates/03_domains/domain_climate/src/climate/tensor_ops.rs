//! This module provides helper functions for tensor operations required by the CERA framework.
//! A 1D convolution with kernel size 1 is equivalent to a linear transformation (dense layer)
//! applied at each position.

use crate::error::ClimateError;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Zero-allocation 1D convolution (`output = input * kernel^T + bias`) into pre-allocated `output`.
#[verified_engine::verified]
pub fn try_conv1d_into(
    input: &DMatrix<f32>,
    kernel: &DMatrix<f32>,
    bias: &DVector<f32>,
    output: &mut DMatrix<f32>,
) -> Result<(), ClimateError> {
    if input.ncols() != kernel.ncols() {
        return Err(ClimateError::ChannelMismatch {
            context: "Input channels must match kernel input channels.",
            expected: kernel.ncols(),
            actual: input.ncols(),
        });
    }
    if kernel.nrows() != bias.len() {
        return Err(ClimateError::ChannelMismatch {
            context: "Kernel output channels must match bias length.",
            expected: kernel.nrows(),
            actual: bias.len(),
        });
    }
    let expected_shape = (input.nrows(), kernel.nrows());
    if output.shape() != expected_shape {
        return Err(ClimateError::ShapeMismatch {
            context: "Output matrix shape mismatch in try_conv1d_into.",
            expected: expected_shape,
            actual: output.shape(),
        });
    }
    let n_rows = input.nrows();
    let in_ch = kernel.ncols();
    for out_ch in 0..kernel.nrows() {
        let b = bias[out_ch];
        for r in 0..n_rows {
            output[(r, out_ch)] = b;
        }
        for k in 0..in_ch {
            let w = kernel[(out_ch, k)];
            for r in 0..n_rows {
                output[(r, out_ch)] += input[(r, k)] * w;
            }
        }
    }
    Ok(())
}

/// Fallible 1D convolution with kernel size 1 (`output = input * kernel^T + bias`).
///
/// Returns [`ClimateError::ChannelMismatch`] if input channels or bias length do not match `kernel`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn try_conv1d(
    input: &DMatrix<f32>,
    kernel: &DMatrix<f32>,
    bias: &DVector<f32>,
) -> Result<DMatrix<f32>, ClimateError> {
    let mut output = DMatrix::zeros(input.nrows(), kernel.nrows());
    try_conv1d_into(input, kernel, bias, &mut output)?;
    Ok(output)
}

/// Performs a 1D convolution with kernel size 1.
/// This is equivalent to a matrix multiplication.
///
/// # Arguments
///
/// * `input` - The input tensor, with shape (N, in_channels), where N is batch_size * num_levels.
/// * `kernel` - The convolutional kernel (weights), with shape (out_channels, in_channels).
/// * `bias` - The bias term, with shape (out_channels).
///
/// # Returns
///
/// * The output tensor, with shape (N, out_channels).
#[verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn conv1d(input: &DMatrix<f32>, kernel: &DMatrix<f32>, bias: &DVector<f32>) -> DMatrix<f32> {
    try_conv1d(input, kernel, bias).unwrap_or_else(|e| panic!("{e}"))
}

/// Zero-allocation 1D transposed convolution (`output = input * kernel + bias`) into `output`.
#[verified_engine::verified]
pub fn try_conv_transpose1d_into(
    input: &DMatrix<f32>,
    kernel: &DMatrix<f32>,
    bias: &DVector<f32>,
    output: &mut DMatrix<f32>,
) -> Result<(), ClimateError> {
    if input.ncols() != kernel.nrows() {
        return Err(ClimateError::ChannelMismatch {
            context: "Input channels must match kernel output channels.",
            expected: kernel.nrows(),
            actual: input.ncols(),
        });
    }
    if kernel.ncols() != bias.len() {
        return Err(ClimateError::ChannelMismatch {
            context: "Kernel input channels must match bias length.",
            expected: kernel.ncols(),
            actual: bias.len(),
        });
    }
    let expected_shape = (input.nrows(), kernel.ncols());
    if output.shape() != expected_shape {
        return Err(ClimateError::ShapeMismatch {
            context: "Output matrix shape mismatch in try_conv_transpose1d_into.",
            expected: expected_shape,
            actual: output.shape(),
        });
    }
    let n_rows = input.nrows();
    let in_ch = kernel.nrows();
    for out_ch in 0..kernel.ncols() {
        let b = bias[out_ch];
        for r in 0..n_rows {
            output[(r, out_ch)] = b;
        }
        for k in 0..in_ch {
            let w = kernel[(k, out_ch)];
            for r in 0..n_rows {
                output[(r, out_ch)] += input[(r, k)] * w;
            }
        }
    }
    Ok(())
}

/// Fallible 1D transposed convolution with kernel size 1 (`output = input * kernel + bias`).
///
/// Returns [`ClimateError::ChannelMismatch`] if input channels or bias length do not match `kernel`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn try_conv_transpose1d(
    input: &DMatrix<f32>,
    kernel: &DMatrix<f32>,
    bias: &DVector<f32>,
) -> Result<DMatrix<f32>, ClimateError> {
    let mut output = DMatrix::zeros(input.nrows(), kernel.ncols());
    try_conv_transpose1d_into(input, kernel, bias, &mut output)?;
    Ok(output)
}

/// Performs a 1D transposed convolution with kernel size 1.
/// This is equivalent to a matrix multiplication with the kernel's transpose.
///
/// # Arguments
///
/// * `input` - The input tensor, with shape (N, in_channels).
/// * `kernel` - The convolutional kernel (weights), with shape (in_channels, out_channels).
///   Note that this is the kernel of the corresponding non-transposed conv layer.
/// * `bias` - The bias term, with shape (out_channels).
///
/// # Returns
///
/// * The output tensor, with shape (N, out_channels).
#[verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn conv_transpose1d(
    input: &DMatrix<f32>,
    kernel: &DMatrix<f32>, // Shape (out_channels, in_channels) from the original conv
    bias: &DVector<f32>,
) -> DMatrix<f32> {
    try_conv_transpose1d(input, kernel, bias).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};

    #[test]
    #[verified_engine::verified]
    fn test_conv1d_basic() {
        // Input: 2 samples, 3 input channels
        let input = DMatrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // Kernel: 4 output channels, 3 input channels
        let kernel = DMatrix::from_row_slice(
            4,
            3,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        );
        // Bias: 4 output channels
        let bias = DVector::from_vec(vec![0.1, 0.2, 0.3, 0.4]);

        let output = conv1d(&input, &kernel, &bias);

        let expected_output =
            DMatrix::from_row_slice(2, 4, &[1.1, 2.2, 3.3, 6.4, 4.1, 5.2, 6.3, 15.4]);

        assert!(
            (output - expected_output)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max)
                < math_commons::registry::TOLERANCE_FAST_F32
        );
    }

    #[test]
    #[verified_engine::verified]
    fn test_conv_transpose1d_basic() {
        // Input: 2 samples, 4 input channels
        let input = DMatrix::from_row_slice(2, 4, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        // Kernel from original conv: 4 output channels, 3 input channels
        let kernel = DMatrix::from_row_slice(
            4,
            3,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        );
        // Bias: 3 output channels
        let bias = DVector::from_vec(vec![0.1, 0.2, 0.3]);

        let output = conv_transpose1d(&input, &kernel, &bias);

        // Corrected expected output based on my manual calculation in the previous turn.
        let expected_output = DMatrix::from_row_slice(2, 3, &[5.1, 6.2, 7.3, 13.1, 14.2, 15.3]);

        assert!(
            (output - expected_output)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max)
                < math_commons::registry::TOLERANCE_FAST_F32
        );
    }

    #[test]
    #[verified_engine::verified]
    fn test_conv1d_multi_row_batch() {
        let data: Vec<f32> = (0..18).map(|x| (x as f32) * 0.5).collect();
        let input = DMatrix::from_row_slice(6, 3, &data);
        let kernel = DMatrix::from_row_slice(
            4,
            3,
            &[
                0.5, -0.2, 0.1, 0.3, 0.8, -0.4, -0.1, 0.6, 0.9, 1.0, -0.5, 0.2,
            ],
        );
        let bias = DVector::from_vec(vec![0.25, -0.5, 1.2, -0.1]);

        let output = conv1d(&input, &kernel, &bias);
        assert_eq!(output.nrows(), 6);
        assert_eq!(output.ncols(), 4);

        for i in 0..6 {
            let expected_row = &kernel * &input.row_vec(i) + bias.clone();
            let actual_row = output.row(i);
            let max_diff = actual_row
                .iter()
                .zip(expected_row.as_slice().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < math_commons::registry::TOLERANCE_FAST_F32);
        }
    }

    #[test]
    #[verified_engine::verified]
    fn test_conv_transpose1d_multi_row_batch() {
        let data: Vec<f32> = (0..20).map(|x| (x as f32) * 0.25).collect();
        let input = DMatrix::from_row_slice(5, 4, &data);
        let kernel = DMatrix::from_row_slice(
            4,
            3,
            &[
                0.2, -0.3, 0.5, 0.7, 0.1, -0.4, -0.6, 0.8, 0.2, 0.4, -0.1, 0.9,
            ],
        );
        let bias = DVector::from_vec(vec![0.3, -0.2, 0.7]);

        let output = conv_transpose1d(&input, &kernel, &bias);
        assert_eq!(output.nrows(), 5);
        assert_eq!(output.ncols(), 3);

        let kernel_t = kernel.transpose();
        for i in 0..5 {
            let expected_row = &kernel_t * &input.row_vec(i) + bias.clone();
            let actual_row = output.row(i);
            let max_diff = actual_row
                .iter()
                .zip(expected_row.as_slice().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < math_commons::registry::TOLERANCE_FAST_F32);
        }
    }

    #[test]
    #[verified_engine::verified]
    fn test_conv1d_edge_cases() {
        let input_zero_rows = DMatrix::<f32>::zeros(0, 3);
        let kernel = DMatrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bias = DVector::from_vec(vec![0.5, -0.5]);
        let out_zero_rows = conv1d(&input_zero_rows, &kernel, &bias);
        assert_eq!(out_zero_rows.nrows(), 0);
        assert_eq!(out_zero_rows.ncols(), 2);

        let input_zero_cols = DMatrix::<f32>::zeros(3, 0);
        let kernel_zero_in = DMatrix::<f32>::zeros(2, 0);
        let out_zero_cols = conv1d(&input_zero_cols, &kernel_zero_in, &bias);
        assert_eq!(out_zero_cols.nrows(), 3);
        assert_eq!(out_zero_cols.ncols(), 2);
        for i in 0..3 {
            let max_diff = out_zero_cols
                .row(i)
                .iter()
                .zip(bias.as_slice().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < math_commons::registry::TOLERANCE_FAST_F32);
        }
    }

    #[test]
    #[verified_engine::verified]
    fn test_conv_transpose1d_edge_cases() {
        let input_zero_rows = DMatrix::<f32>::zeros(0, 4);
        let kernel = DMatrix::from_row_slice(4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let bias = DVector::from_vec(vec![0.1, -0.2]);
        let out_zero_rows = conv_transpose1d(&input_zero_rows, &kernel, &bias);
        assert_eq!(out_zero_rows.nrows(), 0);
        assert_eq!(out_zero_rows.ncols(), 2);

        let input_zero_cols = DMatrix::<f32>::zeros(3, 0);
        let kernel_zero_in = DMatrix::<f32>::zeros(0, 2);
        let out_zero_cols = conv_transpose1d(&input_zero_cols, &kernel_zero_in, &bias);
        assert_eq!(out_zero_cols.nrows(), 3);
        assert_eq!(out_zero_cols.ncols(), 2);
        for i in 0..3 {
            let max_diff = out_zero_cols
                .row(i)
                .iter()
                .zip(bias.as_slice().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < math_commons::registry::TOLERANCE_FAST_F32);
        }
    }

    #[test]
    #[should_panic(expected = "Input channels must match kernel input channels.")]
    #[verified_engine::verified]
    fn test_conv1d_input_channel_mismatch_panics() {
        let input = DMatrix::<f32>::zeros(2, 4);
        let kernel = DMatrix::<f32>::zeros(3, 5);
        let bias = DVector::<f32>::zeros(3);
        let _ = conv1d(&input, &kernel, &bias);
    }

    #[test]
    #[should_panic(expected = "Kernel output channels must match bias length.")]
    #[verified_engine::verified]
    fn test_conv1d_bias_mismatch_panics() {
        let input = DMatrix::<f32>::zeros(2, 4);
        let kernel = DMatrix::<f32>::zeros(3, 4);
        let bias = DVector::<f32>::zeros(2);
        let _ = conv1d(&input, &kernel, &bias);
    }

    #[test]
    #[should_panic(expected = "Input channels must match kernel output channels.")]
    #[verified_engine::verified]
    fn test_conv_transpose1d_input_channel_mismatch_panics() {
        let input = DMatrix::<f32>::zeros(2, 4);
        let kernel = DMatrix::<f32>::zeros(3, 5);
        let bias = DVector::<f32>::zeros(5);
        let _ = conv_transpose1d(&input, &kernel, &bias);
    }

    #[test]
    #[should_panic(expected = "Kernel input channels must match bias length.")]
    #[verified_engine::verified]
    fn test_conv_transpose1d_bias_mismatch_panics() {
        let input = DMatrix::<f32>::zeros(2, 4);
        let kernel = DMatrix::<f32>::zeros(4, 5);
        let bias = DVector::<f32>::zeros(3);
        let _ = conv_transpose1d(&input, &kernel, &bias);
    }
}
