use super::{Error, MathError};

impl From<&'static str> for Error {
    #[verified_engine::verified]
    fn from(reason: &'static str) -> Self {
        Self::Math(MathError::from(reason))
    }
}

#[cfg(feature = "economics")]
impl From<super::MatchLogIoError> for Error {
    fn from(err: super::MatchLogIoError) -> Self {
        Self::Economics(super::EconomicsError::MatchLogIo(err))
    }
}

#[cfg(feature = "finance")]
impl From<super::PortfolioIoError> for Error {
    fn from(err: super::PortfolioIoError) -> Self {
        Self::Finance(super::FinanceError::PortfolioIo(err))
    }
}
