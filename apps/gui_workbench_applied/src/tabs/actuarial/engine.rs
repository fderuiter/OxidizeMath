#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::state::ActuarialState;
use egui_plot::PlotPoint;
use oxidizemath::actuarial::evt::{compare_tail_crash_copulas, GpdDistribution};
use oxidizemath::actuarial::mortality::{
    solve_thiele_reserve, GompertzMakeham, LifeTable, ThieleConfig,
};
use oxidizemath::actuarial::reserving::{
    bornhuetter_ferguson, buhlmann_rate, mack_chain_ladder, LossTriangle,
};
use oxidizemath::actuarial::risk::{
    exponential_ruin_exact, panjer_recursion, pollaczek_khinchine_pareto_ruin,
    stop_loss_net_premium, xl_layer_expected_loss, FrequencyLaw, ParetoSeverity,
};

#[derive(Debug, Clone, Default)]
/// `LifeCache` (a struct).
pub struct LifeCache {
    /// `a_x` (a struct field).
    pub a_x: f64,
    /// `annuity_due` (a struct field).
    pub annuity_due: f64,
    /// `annual_premium` (a struct field).
    pub annual_premium: f64,
    /// `discrete_reserve_t` (a struct field).
    pub discrete_reserve_t: f64,
    /// `thiele_reserve_t` (a struct field).
    pub thiele_reserve_t: f64,
    /// `thiele_premium` (a struct field).
    pub thiele_premium: f64,
    /// `discrete_curve` (a struct field).
    pub discrete_curve: Vec<PlotPoint>,
    /// `thiele_curve` (a struct field).
    pub thiele_curve: Vec<PlotPoint>,
    /// `survival_curve` (a struct field).
    pub survival_curve: Vec<PlotPoint>,
    /// `error` (a struct field).
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
/// `RuinCache` (a struct).
pub struct RuinCache {
    /// `pareto_ruin_at_u` (a struct field).
    pub pareto_ruin_at_u: f64,
    /// `exp_ruin_at_u` (a struct field).
    pub exp_ruin_at_u: f64,
    /// `xl_expected_loss` (a struct field).
    pub xl_expected_loss: f64,
    /// `stop_loss_premium` (a struct field).
    pub stop_loss_premium: f64,
    /// `panjer_mean` (a struct field).
    pub panjer_mean: f64,
    /// `pareto_ruin_curve` (a struct field).
    pub pareto_ruin_curve: Vec<PlotPoint>,
    /// `exp_ruin_curve` (a struct field).
    pub exp_ruin_curve: Vec<PlotPoint>,
    /// `panjer_pmf_curve` (a struct field).
    pub panjer_pmf_curve: Vec<PlotPoint>,
    /// `error` (a struct field).
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
/// `ReservingCache` (a struct).
pub struct ReservingCache {
    /// `total_paid` (a struct field).
    pub total_paid: f64,
    /// `total_ibnr` (a struct field).
    pub total_ibnr: f64,
    /// `total_ultimate` (a struct field).
    pub total_ultimate: f64,
    /// `total_se` (a struct field).
    pub total_se: f64,
    /// `bf_total_ibnr` (a struct field).
    pub bf_total_ibnr: f64,
    /// `credibility_z` (a struct field).
    pub credibility_z: f64,
    /// `credibility_premium` (a struct field).
    pub credibility_premium: f64,
    /// `link_ratios` (a struct field).
    pub link_ratios: Vec<f64>,
    /// `paid_bars` (a struct field).
    pub paid_bars: Vec<PlotPoint>,
    /// `ibnr_bars` (a struct field).
    pub ibnr_bars: Vec<PlotPoint>,
    /// `error` (a struct field).
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
/// `EvtCopulaCache` (a struct).
pub struct EvtCopulaCache {
    /// `scr_995` (a struct field).
    pub scr_995: f64,
    /// `pml_996` (a struct field).
    pub pml_996: f64,
    /// `es_995` (a struct field).
    pub es_995: f64,
    /// `p_gaussian` (a struct field).
    pub p_gaussian: f64,
    /// `p_student_t` (a struct field).
    pub p_student_t: f64,
    /// `p_clayton` (a struct field).
    pub p_clayton: f64,
    /// `p_gumbel` (a struct field).
    pub p_gumbel: f64,
    /// `clayton_amp` (a struct field).
    pub clayton_amp: f64,
    /// `student_t_amp` (a struct field).
    pub student_t_amp: f64,
    /// `gpd_var_curve` (a struct field).
    pub gpd_var_curve: Vec<PlotPoint>,
    /// `clayton_curve` (a struct field).
    pub clayton_curve: Vec<PlotPoint>,
    /// `student_t_curve` (a struct field).
    pub student_t_curve: Vec<PlotPoint>,
    /// `gaussian_curve` (a struct field).
    pub gaussian_curve: Vec<PlotPoint>,
    /// `error` (a struct field).
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
/// `ActuarialCache` (a struct).
pub struct ActuarialCache {
    /// `life` (a struct field).
    pub life: LifeCache,
    /// `ruin` (a struct field).
    pub ruin: RuinCache,
    /// `reserving` (a struct field).
    pub reserving: ReservingCache,
    /// `evt` (a struct field).
    pub evt: EvtCopulaCache,
}

/// `recompute_all` (a function).
pub fn recompute_all(
    state: &ActuarialState,
    custom_triangle: Option<&LossTriangle>,
) -> ActuarialCache {
    ActuarialCache {
        life: recompute_life(state),
        ruin: recompute_ruin(state),
        reserving: recompute_reserving(state, custom_triangle),
        evt: recompute_evt(state),
    }
}

fn recompute_life(state: &ActuarialState) -> LifeCache {
    let mut out = LifeCache::default();
    let law = match GompertzMakeham::new(state.gm_a, state.gm_b, state.gm_c) {
        Ok(l) => l,
        Err(e) => {
            out.error = Some(e.to_string());
            return out;
        }
    };
    let table = match LifeTable::from_gompertz_makeham(&law, 0, 120, 100_000.0) {
        Ok(t) => t,
        Err(e) => {
            out.error = Some(e.to_string());
            return out;
        }
    };
    let (Ok(a_x), Ok(ann), Ok(res_t)) = (
        table.whole_life_nsp(state.issue_age, state.interest_rate),
        table.annuity_due(state.issue_age, state.interest_rate),
        table.net_level_reserve(state.issue_age, state.duration, state.interest_rate),
    ) else {
        out.error = Some("Failed to evaluate discrete life contingencies".into());
        return out;
    };
    out.a_x = a_x * state.face_benefit;
    out.annuity_due = ann;
    out.annual_premium = out.a_x / ann;
    out.discrete_reserve_t = res_t * state.face_benefit;

    let max_plot_t = (110usize.saturating_sub(state.issue_age)).min(60);
    for k in 0..=max_plot_t {
        if let Ok(v) = table.net_level_reserve(state.issue_age, k, state.interest_rate) {
            out.discrete_curve
                .push(PlotPoint::new(k as f64, v * state.face_benefit));
        }
    }

    let cfg = ThieleConfig {
        issue_age: state.issue_age as f64,
        horizon: max_plot_t as f64,
        dt: 0.25,
        interest_rate: state.interest_rate,
        face_benefit: state.face_benefit,
    };
    if let Ok((prem, traj)) = solve_thiele_reserve(&law, &cfg) {
        out.thiele_premium = prem;
        for pt in &traj {
            out.thiele_curve
                .push(PlotPoint::new(pt.duration, pt.reserve));
            out.survival_curve
                .push(PlotPoint::new(pt.duration, pt.survival_probability));
            if (pt.duration - state.duration as f64).abs() < 1e-6 {
                out.thiele_reserve_t = pt.reserve;
            }
        }
    }
    out
}

fn recompute_ruin(state: &ActuarialState) -> RuinCache {
    let mut out = RuinCache::default();
    let pareto = match ParetoSeverity::new(state.pareto_alpha, state.pareto_scale) {
        Ok(p) => p,
        Err(e) => {
            out.error = Some(e.to_string());
            return out;
        }
    };
    if let Ok(pk) =
        pollaczek_khinchine_pareto_ruin(pareto, state.initial_surplus, state.safety_loading, 240)
    {
        out.pareto_ruin_at_u = pk.ruin_probability;
    }
    if let Ok(ex) =
        exponential_ruin_exact(state.initial_surplus, state.safety_loading, pareto.mean())
    {
        out.exp_ruin_at_u = ex.ruin_probability;
    }
    let u_max = (state.initial_surplus * 1.4).max(20.0);
    for step in 1..=20 {
        let u = u_max * (step as f64) / 20.0;
        if let Ok(pk) = pollaczek_khinchine_pareto_ruin(pareto, u, state.safety_loading, 120) {
            out.pareto_ruin_curve
                .push(PlotPoint::new(u, pk.ruin_probability.max(1e-10)));
        }
        if let Ok(ex) = exponential_ruin_exact(u, state.safety_loading, pareto.mean()) {
            out.exp_ruin_curve
                .push(PlotPoint::new(u, ex.ruin_probability.max(1e-10)));
        }
    }
    let severity = [0.0, 0.35, 0.30, 0.20, 0.10, 0.05];
    if let Ok(pmf) = panjer_recursion(
        FrequencyLaw::Poisson {
            lambda: state.poisson_lambda,
        },
        &severity,
        40,
    ) {
        out.panjer_mean = pmf.iter().enumerate().map(|(k, &p)| (k as f64) * p).sum();
        for (k, &p) in pmf.iter().enumerate() {
            out.panjer_pmf_curve.push(PlotPoint::new(k as f64, p));
        }
        if let Ok(xl) = xl_layer_expected_loss(&pmf, 1.0, state.xl_deductible, state.xl_limit) {
            out.xl_expected_loss = xl.expected_ceded_loss;
        }
        if let Ok(sl) = stop_loss_net_premium(&pmf, 1.0, state.xl_deductible, out.panjer_mean) {
            out.stop_loss_premium = sl.expected_ceded_loss;
        }
    }
    out
}

fn recompute_reserving(
    state: &ActuarialState,
    custom_triangle: Option<&LossTriangle>,
) -> ReservingCache {
    let mut out = ReservingCache::default();
    let base = custom_triangle
        .cloned()
        .unwrap_or_else(LossTriangle::benchmark_4x4);
    let scaled_rows: Vec<Vec<f64>> = base
        .rows
        .iter()
        .map(|row| row.iter().map(|&v| v * state.triangle_scale).collect())
        .collect();
    let tri = match LossTriangle::new(scaled_rows) {
        Ok(t) => t,
        Err(e) => {
            out.error = Some(e.to_string());
            return out;
        }
    };
    let cl = match mack_chain_ladder(&tri) {
        Ok(c) => c,
        Err(e) => {
            out.error = Some(e.to_string());
            return out;
        }
    };
    out.total_paid = cl.total_paid;
    out.total_ibnr = cl.total_ibnr;
    out.total_ultimate = cl.total_ultimate;
    out.total_se = cl.total_se;
    out.link_ratios = cl.link_ratios.clone();
    for i in 0..tri.size {
        out.paid_bars
            .push(PlotPoint::new(i as f64 + 1.0, cl.latest_paid[i]));
        out.ibnr_bars
            .push(PlotPoint::new(i as f64 + 1.0, cl.ibnr[i]));
    }
    let apriori: Vec<f64> = cl.ultimates.iter().map(|&u| u * 1.02).collect();
    if let Ok(bf) = bornhuetter_ferguson(&tri, &apriori) {
        out.bf_total_ibnr = bf.total_ibnr;
    }
    if let Ok((z, prem)) = buhlmann_rate(
        state.cred_class_mean,
        state.cred_collective_mean,
        state.cred_exposure,
        state.cred_k,
    ) {
        out.credibility_z = z;
        out.credibility_premium = prem;
    }
    out
}

fn recompute_evt(state: &ActuarialState) -> EvtCopulaCache {
    let mut out = EvtCopulaCache::default();
    let gpd = match GpdDistribution::new(state.gpd_beta, state.gpd_xi) {
        Ok(g) => g,
        Err(e) => {
            out.error = Some(e.to_string());
            return out;
        }
    };
    if let Ok(s) = gpd.var_at(state.gpd_threshold, state.gpd_exceedance_rate, 0.995) {
        out.scr_995 = s;
    }
    if let Ok(p) = gpd.var_at(state.gpd_threshold, state.gpd_exceedance_rate, 0.996) {
        out.pml_996 = p;
    }
    if let Ok(es) = gpd.tvar_at(state.gpd_threshold, state.gpd_exceedance_rate, 0.995) {
        out.es_995 = es;
    }
    for step in 0..=25 {
        let p = 0.90 + 0.098 * (step as f64) / 25.0;
        if let Ok(v) = gpd.var_at(state.gpd_threshold, state.gpd_exceedance_rate, p) {
            out.gpd_var_curve.push(PlotPoint::new(p * 100.0, v));
        }
    }
    if let Ok(cmp) = compare_tail_crash_copulas(
        state.copula_dim,
        state.copula_rho,
        state.copula_t_nu,
        state.copula_q,
    ) {
        out.p_gaussian = cmp.gaussian;
        out.p_student_t = cmp.student_t;
        out.p_clayton = cmp.clayton;
        out.p_gumbel = cmp.gumbel_lower;
        out.clayton_amp = cmp.clayton_amplification;
        out.student_t_amp = cmp.student_t_amplification;
    }
    for step in 1..=18 {
        let r = 0.05 * (step as f64);
        if let Ok(cmp) =
            compare_tail_crash_copulas(state.copula_dim, r, state.copula_t_nu, state.copula_q)
        {
            out.gaussian_curve.push(PlotPoint::new(r, cmp.gaussian));
            out.clayton_curve.push(PlotPoint::new(r, cmp.clayton));
            out.student_t_curve.push(PlotPoint::new(r, cmp.student_t));
        }
    }
    out
}
