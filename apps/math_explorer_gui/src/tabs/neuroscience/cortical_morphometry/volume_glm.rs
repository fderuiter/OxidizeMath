//! Thin adapter re-exporting verified synthetic T1 MRI, Potts MRF posterior, and cohort GLM
//! routines from `domain_medicine::medicine::freesurfer::cohort_glm`.

pub(crate) use math_explorer::medicine::freesurfer::cohort_glm::evaluate_cohort_glm;
pub(super) use math_explorer::medicine::freesurfer::cohort_glm::{
    default_t1_tissue_classes as tissue_classes, sample_gm_posteriors_on_cortex,
    synthesize_cortical_mri_and_truth as synthesize_mri_and_truth,
};

// [cite:freesurfer]
