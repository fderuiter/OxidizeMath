//! Regression tests verifying exact label equivalence of log-posterior `mrf_segment_volume`
//! across `16^3` and `48^3` volumes and uniform fallback on underflow in `mrf_voxel_posteriors`.

use domain_medicine::medicine::freesurfer::{
    MAX_TISSUE_CLASSES, MriVolume, TissueClass, mrf_segment_volume, mrf_voxel_posteriors,
    normalized_posteriors_into,
};

fn build_synthetic_volume(dim: usize) -> MriVolume {
    let total = dim * dim * dim;
    let mut intensities = Vec::with_capacity(total);
    let half = (dim as f64) * 0.5;
    for iz in 0..dim {
        for iy in 0..dim {
            for ix in 0..dim {
                let dx = (ix as f64) - half;
                let dy = (iy as f64) - half;
                let dz = (iz as f64) - half;
                let r = (dx * dx + dy * dy + dz * dz).sqrt() / half;
                let base = if r < 0.45 {
                    110.0
                } else if r < 0.72 {
                    72.0
                } else {
                    28.0
                };
                let hash = ((ix * 73 + iy * 151 + iz * 283) % 29) as f64 - 14.0;
                intensities.push((base + hash * 0.85).clamp(5.0, 155.0));
            }
        }
    }
    MriVolume::new([dim, dim, dim], [0.0, 0.0, 0.0], 1.0, intensities)
        .expect("valid synthetic MRI volume")
}

fn reference_sweep_parity(
    volume: &MriVolume,
    classes: &[TissueClass],
    priors: &[f64; MAX_TISSUE_CLASSES],
    beta: f64,
    parity: usize,
    labels: &mut [u8],
) -> usize {
    let k_len = classes.len().min(MAX_TISSUE_CLASSES);
    let [nx, ny, nz] = volume.dims;
    let mut likelihoods = [0.0_f64; MAX_TISSUE_CLASSES];
    let mut mrf_priors = [0.0_f64; MAX_TISSUE_CLASSES];
    let mut post = [0.0_f64; MAX_TISSUE_CLASSES];
    let mut changes = 0_usize;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                if ((ix + iy + iz) & 1) != parity {
                    continue;
                }
                let mut counts = [0_u8; MAX_TISSUE_CLASSES];
                for (ox, oy, oz) in [
                    (ix.checked_sub(1), Some(iy), Some(iz)),
                    ((ix + 1 < nx).then_some(ix + 1), Some(iy), Some(iz)),
                    (Some(ix), iy.checked_sub(1), Some(iz)),
                    (Some(ix), (iy + 1 < ny).then_some(iy + 1), Some(iz)),
                    (Some(ix), Some(iy), iz.checked_sub(1)),
                    (Some(ix), Some(iy), (iz + 1 < nz).then_some(iz + 1)),
                ] {
                    if let (Some(x), Some(y), Some(z)) = (ox, oy, oz) {
                        let c = usize::from(labels[(z * ny + y) * nx + x]);
                        if c < k_len {
                            counts[c] += 1;
                        }
                    }
                }
                let idx = (iz * ny + iy) * nx + ix;
                let val = volume.intensities[idx];
                for k in 0..k_len {
                    likelihoods[k] = classes[k].gaussian_likelihood(val);
                    mrf_priors[k] = priors[k] * (beta * f64::from(counts[k])).exp();
                }
                let _ = normalized_posteriors_into(
                    &likelihoods[..k_len],
                    &mrf_priors[..k_len],
                    &mut post[..k_len],
                );
                let mut best_k = usize::from(labels[idx]).min(k_len - 1);
                for k in 0..k_len {
                    if post[k] > post[best_k] + 1e-15 {
                        best_k = k;
                    }
                }
                if labels[idx] != best_k as u8 {
                    labels[idx] = best_k as u8;
                    changes += 1;
                }
            }
        }
    }
    changes
}

fn reference_mrf_segment_volume(
    volume: &MriVolume,
    classes: &[TissueClass],
    potts_beta: f64,
    max_iters: usize,
    labels: &mut [u8],
) -> usize {
    let k_len = classes.len().min(MAX_TISSUE_CLASSES);
    let mut likelihoods = [0.0_f64; MAX_TISSUE_CLASSES];
    let mut priors = [0.0_f64; MAX_TISSUE_CLASSES];
    let mut post = [0.0_f64; MAX_TISSUE_CLASSES];
    for k in 0..k_len {
        priors[k] = classes[k].prior.max(0.0);
    }
    for (lbl_out, &val) in labels.iter_mut().zip(&volume.intensities) {
        for (lk, cls) in likelihoods.iter_mut().zip(&classes[..k_len]) {
            *lk = cls.gaussian_likelihood(val);
        }
        let _ =
            normalized_posteriors_into(&likelihoods[..k_len], &priors[..k_len], &mut post[..k_len]);
        let mut best_k = 0_usize;
        for k in 1..k_len {
            if post[k] > post[best_k] {
                best_k = k;
            }
        }
        *lbl_out = best_k as u8;
    }

    let beta = potts_beta.clamp(0.0, 20.0);
    let mut executed = 0_usize;
    while executed < max_iters.min(256) {
        let even = reference_sweep_parity(volume, classes, &priors, beta, 0, labels);
        let odd = reference_sweep_parity(volume, classes, &priors, beta, 1, labels);
        executed += 1;
        if even + odd == 0 {
            break;
        }
    }
    executed
}

#[test]
fn test_mrf_segment_volume_zero_voxel_diff_16_and_48_and_underflow_fallback() {
    let classes = [
        TissueClass::new(28.0, 10.0, 0.35),
        TissueClass::new(72.0, 11.0, 0.30),
        TissueClass::new(110.0, 9.5, 0.35),
    ];

    for dim in [16_usize, 48_usize] {
        let volume = build_synthetic_volume(dim);
        let n = dim * dim * dim;
        let mut fast_labels = vec![0_u8; n];
        let mut ref_labels = vec![0_u8; n];
        let fast_iters = mrf_segment_volume(&volume, &classes, 1.1, 12, &mut fast_labels);
        let ref_iters = reference_mrf_segment_volume(&volume, &classes, 1.1, 12, &mut ref_labels);
        assert_eq!(fast_iters, ref_iters);
        assert_eq!(fast_labels, ref_labels);
    }

    // Extreme underflow (-inf log weights) and zero priors must fall back to uniform 1/K
    let mut out = [0.0_f64; 3];
    let written = mrf_voxel_posteriors(1e200, &classes, &[2, 2, 2], 1.0, &mut out);
    assert_eq!(written, 3);
    for p in out {
        assert!((p - (1.0 / 3.0)).abs() < 1e-12);
    }

    let zero_priors = [
        TissueClass::new(28.0, 10.0, 0.0),
        TissueClass::new(72.0, 11.0, 0.0),
        TissueClass::new(110.0, 9.5, 0.0),
    ];
    let _ = mrf_voxel_posteriors(72.0, &zero_priors, &[1, 3, 2], 1.5, &mut out);
    for p in out {
        assert!((p - (1.0 / 3.0)).abs() < 1e-12);
    }
}
