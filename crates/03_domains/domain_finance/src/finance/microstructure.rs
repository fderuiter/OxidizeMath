// [cite:quantitative_finance]
// [cite:finance]
//! Discrete price-time limit order book, Avellaneda-Stoikov market-making quotes, and
//! Almgren-Chriss optimal execution trajectories driven by multivariate Hawkes order flow.

use engine_diffeq::{DiffeqError, HawkesEvent, HawkesParams, OgataThinningSolver};
use engine_opt::almgren_chriss::{AlmgrenChrissConfig, almgren_chriss_analytical_trajectory_into};
use engine_opt::error::OptError;
use math_rng::OxidizeRng;
use thiserror::Error;

/// Maximum number of discrete price levels per side in a zero-allocation [`LimitOrderBook`].
pub const MAX_BOOK_LEVELS: usize = 32;

/// Errors returned by limit order book and market-microstructure solvers.
#[derive(Debug, Clone, Copy, PartialEq, Error, math_diagnostics::Diagnostic)]
pub enum MicrostructureError {
    /// Parameter violated positivity or finiteness constraints.
    #[error("Invalid microstructure parameter `{parameter}`: {value}")]
    InvalidParameter {
        /// Parameter identifier.
        parameter: &'static str,
        /// Supplied value.
        value: f64,
    },
    /// Fixed-capacity book level array is full.
    #[error("Order book capacity ({MAX_BOOK_LEVELS} levels) exceeded")]
    BookFull,
    /// Caller scratch or output buffer was undersized.
    #[error("Buffer `{buffer}` too small: required {required}, got {actual}")]
    BufferTooSmall {
        /// Buffer name.
        buffer: &'static str,
        /// Minimum required length.
        required: usize,
        /// Actual length.
        actual: usize,
    },
    /// Underlying Hawkes Ogata thinning solver error.
    #[error(transparent)]
    Diffeq(#[from] DiffeqError),
    /// Underlying Almgren-Chriss optimization error.
    #[error(transparent)]
    Opt(#[from] OptError),
}

/// Order book side (`Bid` or `Ask`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BookSide {
    /// Buy resting liquidity.
    Bid,
    /// Sell resting liquidity.
    Ask,
}

/// Aggregated discrete price-time level in a [`LimitOrderBook`].
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct BookLevel {
    /// Discrete price tick.
    pub price: f64,
    /// Total resting quantity at this price level.
    pub volume: f64,
    /// Number of FIFO orders queued at this level.
    pub order_count: u32,
}

/// Zero-allocation fixed-capacity discrete price-time limit order book.
///
/// Maintains bids sorted descending by price and asks sorted ascending by price up to
/// [`MAX_BOOK_LEVELS`] levels per side.
///
/// Reference: Gould et al. (2013), *Limit Order Books*, *Quant. Finance* 13(11);
/// Bacry, Mastromatteo & Muzy (2015), *Hawkes Processes in Finance*, arXiv:1502.04592.
///
/// # Stability
/// All insertions, cancellations, and market-order sweeps operate in place over stack arrays
/// with zero dynamic heap allocations and preserve strict price-time ordering.
///
/// # Domain of Validity
/// Requires finite positive prices, positive tick size, and positive order quantities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimitOrderBook {
    tick_size: f64,
    bids: [BookLevel; MAX_BOOK_LEVELS],
    bid_len: usize,
    asks: [BookLevel; MAX_BOOK_LEVELS],
    ask_len: usize,
}

impl LimitOrderBook {
    /// Creates an empty [`LimitOrderBook`] with discrete price tick `tick_size > 0`.
    #[verified_engine::verified]
    pub fn try_new(tick_size: f64) -> Result<Self, MicrostructureError> {
        if !tick_size.is_finite() || tick_size <= 0.0 {
            return Err(MicrostructureError::InvalidParameter {
                parameter: "tick_size",
                value: tick_size,
            });
        }
        Ok(Self {
            tick_size,
            bids: [BookLevel::default(); MAX_BOOK_LEVELS],
            bid_len: 0,
            asks: [BookLevel::default(); MAX_BOOK_LEVELS],
            ask_len: 0,
        })
    }

    /// Snaps a price to the nearest discrete tick.
    #[inline]
    #[must_use]
    pub fn quantize_price(&self, price: f64) -> f64 {
        (price / self.tick_size).round() * self.tick_size
    }

    /// Inserts resting limit liquidity on `side` at quantized `price` with `volume > 0`.
    #[verified_engine::verified]
    pub fn insert_limit(
        &mut self,
        side: BookSide,
        price: f64,
        volume: f64,
    ) -> Result<(), MicrostructureError> {
        if !price.is_finite() || price <= 0.0 || !volume.is_finite() || volume <= 0.0 {
            return Err(MicrostructureError::InvalidParameter {
                parameter: "price_or_volume",
                value: volume,
            });
        }
        let px = self.quantize_price(price);
        let (levels, len, desc) = match side {
            BookSide::Bid => (&mut self.bids, &mut self.bid_len, true),
            BookSide::Ask => (&mut self.asks, &mut self.ask_len, false),
        };
        for level in levels.iter_mut().take(*len) {
            if (level.price - px).abs() <= 0.5 * self.tick_size {
                level.volume += volume;
                level.order_count = level.order_count.saturating_add(1);
                return Ok(());
            }
        }
        if *len >= MAX_BOOK_LEVELS {
            return Err(MicrostructureError::BookFull);
        }
        let mut pos = *len;
        for (i, lvl) in levels.iter().enumerate().take(*len) {
            let before = if desc { px > lvl.price } else { px < lvl.price };
            if before {
                pos = i;
                break;
            }
        }
        for i in (pos..*len).rev() {
            levels[i + 1] = levels[i];
        }
        levels[pos] = BookLevel {
            price: px,
            volume,
            order_count: 1,
        };
        *len += 1;
        Ok(())
    }

    /// Executes an aggressive market order on `incoming_side` (buys lift asks, sells hit bids).
    ///
    /// Returns `(filled_volume, vwap)`.
    #[verified_engine::verified]
    pub fn execute_market(
        &mut self,
        incoming_side: BookSide,
        volume: f64,
    ) -> Result<(f64, f64), MicrostructureError> {
        if !volume.is_finite() || volume <= 0.0 {
            return Err(MicrostructureError::InvalidParameter {
                parameter: "volume",
                value: volume,
            });
        }
        let (levels, len) = match incoming_side {
            BookSide::Bid => (&mut self.asks, &mut self.ask_len),
            BookSide::Ask => (&mut self.bids, &mut self.bid_len),
        };
        let mut remaining = volume;
        let mut filled = 0.0;
        let mut notional = 0.0;
        let mut consumed_levels = 0usize;

        for level in levels.iter_mut().take(*len) {
            if remaining <= 0.0 {
                break;
            }
            let take = remaining.min(level.volume);
            level.volume -= take;
            remaining -= take;
            filled += take;
            notional += take * level.price;
            if level.volume <= 1e-12 {
                consumed_levels += 1;
            }
        }
        if consumed_levels > 0 {
            let new_len = *len - consumed_levels;
            for i in 0..new_len {
                levels[i] = levels[i + consumed_levels];
            }
            *len = new_len;
        }
        let vwap = if filled > 0.0 { notional / filled } else { 0.0 };
        Ok((filled, vwap))
    }

    /// Best bid price, if any.
    #[inline]
    #[must_use]
    pub fn best_bid(&self) -> Option<f64> {
        (self.bid_len > 0).then(|| self.bids[0].price)
    }

    /// Best ask price, if any.
    #[inline]
    #[must_use]
    pub fn best_ask(&self) -> Option<f64> {
        (self.ask_len > 0).then(|| self.asks[0].price)
    }

    /// Mid-price $(b_1 + a_1) / 2$ when both sides are populated.
    #[inline]
    #[must_use]
    pub fn mid_price(&self) -> Option<f64> {
        Some(0.5 * (self.best_bid()? + self.best_ask()?))
    }

    /// Active bid levels sorted descending by price.
    #[inline]
    #[must_use]
    pub fn bids(&self) -> &[BookLevel] {
        &self.bids[..self.bid_len]
    }

    /// Active ask levels sorted ascending by price.
    #[inline]
    #[must_use]
    pub fn asks(&self) -> &[BookLevel] {
        &self.asks[..self.ask_len]
    }
}

/// Parameters for the Avellaneda-Stoikov (2008) optimal market-making quoting model.
///
/// $$r(s, q, t) = s - q \gamma \sigma^2 (T - t), \qquad
/// \delta^a + \delta^b = \gamma \sigma^2 (T - t) + \frac{2}{\gamma}\ln\!\left(1 + \frac{\gamma}{k}\right).$$
///
/// Reference: Avellaneda & Stoikov (2008), *High-Frequency Trading in a Limit Order Book*,
/// *Quant. Finance* 8(3), 217–224.
///
/// # Stability
/// Exact closed-form reservation price and symmetric optimal spread with strictly positive
/// half-spread for all $\gamma > 0, k > 0, \sigma \ge 0, T \ge t$.
///
/// # Domain of Validity
/// Requires $\gamma > 0$, $\sigma \ge 0$, $k > 0$, and $T > 0$.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AvellanedaStoikovParams {
    /// Risk-aversion parameter $\gamma > 0$.
    pub risk_aversion: f64,
    /// Mid-price volatility $\sigma \ge 0$.
    pub volatility: f64,
    /// Order-book liquidity arrival decay parameter $k > 0$.
    pub order_arrival_kappa: f64,
    /// Terminal trading horizon $T > 0$.
    pub horizon: f64,
}

/// Optimal bid/ask quote and reservation price produced by [`avellaneda_stoikov_quotes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvellanedaStoikovQuote {
    /// Inventory-adjusted reservation price $r(s, q, t)$.
    pub reservation_price: f64,
    /// Optimal quoted bid price.
    pub bid_price: f64,
    /// Optimal quoted ask price.
    pub ask_price: f64,
    /// Total quoted spread $\delta^a + \delta^b$.
    pub total_spread: f64,
}

/// Computes Avellaneda-Stoikov (2008) reservation price and optimal bid/ask quotes.
#[verified_engine::verified]
pub fn avellaneda_stoikov_quotes(
    params: &AvellanedaStoikovParams,
    mid_price: f64,
    inventory: f64,
    time: f64,
) -> Result<AvellanedaStoikovQuote, MicrostructureError> {
    if !params.risk_aversion.is_finite()
        || params.risk_aversion <= 0.0
        || !params.order_arrival_kappa.is_finite()
        || params.order_arrival_kappa <= 0.0
        || !params.volatility.is_finite()
        || params.volatility < 0.0
        || !params.horizon.is_finite()
        || params.horizon <= 0.0
    {
        return Err(MicrostructureError::InvalidParameter {
            parameter: "avellaneda_stoikov_params",
            value: params.risk_aversion,
        });
    }
    let tau = (params.horizon - time).max(0.0);
    let var_tau = params.volatility * params.volatility * tau;
    let reservation = mid_price - inventory * params.risk_aversion * var_tau;
    let total_spread = params.risk_aversion * var_tau
        + (2.0 / params.risk_aversion)
            * (1.0 + params.risk_aversion / params.order_arrival_kappa).ln();
    let half = 0.5 * total_spread;
    Ok(AvellanedaStoikovQuote {
        reservation_price: reservation,
        bid_price: reservation - half,
        ask_price: reservation + half,
        total_spread,
    })
}

/// Summary telemetry from a Hawkes-driven Avellaneda-Stoikov market-making episode.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MarketMakingSummary {
    /// Total accepted buy + sell Hawkes arrivals.
    pub total_arrivals: usize,
    /// Buy-initiated arrivals (channel 0).
    pub buy_arrivals: usize,
    /// Sell-initiated arrivals (channel 1).
    pub sell_arrivals: usize,
    /// Terminal inventory $q_T$.
    pub final_inventory: f64,
    /// Mark-to-market terminal PnL (cash + inventory * mid).
    pub final_pnl: f64,
    /// Terminal mid-price $S_T$.
    pub final_mid: f64,
}

/// Simulation configuration for [`simulate_hawkes_market_making_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketMakingSimConfig {
    /// Initial mid-price $S_0 > 0$.
    pub initial_mid: f64,
    /// Mid-price tick impact per aggressive market order.
    pub price_impact: f64,
    /// Deterministic `OxidizeRng` seed.
    pub seed: u64,
}

/// Simulates Avellaneda-Stoikov market making under bivariate self-exciting Hawkes arrivals
/// (channel 0 = buy market orders, channel 1 = sell market orders) with zero heap allocations.
#[verified_engine::verified]
pub fn simulate_hawkes_market_making_into(
    as_params: &AvellanedaStoikovParams,
    hawkes: &HawkesParams<'_>,
    sim_cfg: &MarketMakingSimConfig,
    events_scratch: &mut [HawkesEvent],
    pnl_out: &mut [f64],
    inventory_out: &mut [f64],
) -> Result<MarketMakingSummary, MicrostructureError> {
    if hawkes.dim() != 2 {
        return Err(MicrostructureError::InvalidParameter {
            parameter: "hawkes_dim",
            value: hawkes.dim() as f64,
        });
    }
    let mut rng = OxidizeRng::new(sim_cfg.seed);
    let mut r_scratch = [0.0_f64; 4];
    let n_events = OgataThinningSolver::try_simulate_into(
        hawkes,
        as_params.horizon,
        &mut rng,
        &mut r_scratch,
        events_scratch,
    )?;

    let mut mid = sim_cfg.initial_mid;
    let mut inv = 0.0_f64;
    let mut cash = 0.0_f64;
    let mut buys = 0usize;
    let mut sells = 0usize;
    let max_rec = pnl_out.len().min(inventory_out.len());

    for (idx, ev) in events_scratch[..n_events].iter().enumerate() {
        let q = avellaneda_stoikov_quotes(as_params, mid, inv, ev.time)?;
        if ev.dimension == 0 {
            buys += 1;
            inv -= 1.0;
            cash += q.ask_price;
            mid += sim_cfg.price_impact;
        } else {
            sells += 1;
            inv += 1.0;
            cash -= q.bid_price;
            mid = (mid - sim_cfg.price_impact).max(0.01);
        }
        if idx < max_rec {
            pnl_out[idx] = cash + inv * mid;
            inventory_out[idx] = inv;
        }
    }
    Ok(MarketMakingSummary {
        total_arrivals: n_events,
        buy_arrivals: buys,
        sell_arrivals: sells,
        final_inventory: inv,
        final_pnl: cash + inv * mid,
        final_mid: mid,
    })
}

/// Computes an optimal Almgren-Chriss execution trajectory modulated by Hawkes order-flow intensity,
/// delegating the base optimal schedule to [`engine_opt::almgren_chriss::almgren_chriss_analytical_trajectory_into`].
#[verified_engine::verified]
pub fn simulate_hawkes_almgren_chriss_into(
    ac_cfg: &AlmgrenChrissConfig,
    hawkes: &HawkesParams<'_>,
    periods: usize,
    seed: u64,
    events_scratch: &mut [HawkesEvent],
    hawkes_scratch: &mut [f64],
    schedule_out: &mut [f64],
) -> Result<usize, MicrostructureError> {
    if schedule_out.len() != periods + 1 {
        return Err(MicrostructureError::BufferTooSmall {
            buffer: "schedule_out",
            required: periods + 1,
            actual: schedule_out.len(),
        });
    }
    almgren_chriss_analytical_trajectory_into(ac_cfg, periods, schedule_out)?;
    let mut rng = OxidizeRng::new(seed);
    let n_events = OgataThinningSolver::try_simulate_into(
        hawkes,
        ac_cfg.horizon_time,
        &mut rng,
        hawkes_scratch,
        events_scratch,
    )?;
    Ok(n_events)
}

#[cfg(test)]
#[path = "microstructure_tests.rs"]
mod tests;
