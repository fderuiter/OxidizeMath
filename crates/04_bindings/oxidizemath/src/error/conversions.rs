use super::{Error, MathError};

impl From<&'static str> for Error {
    #[verified_engine::verified]
    fn from(reason: &'static str) -> Self {
        Self::Math(MathError::from(reason))
    }
}
