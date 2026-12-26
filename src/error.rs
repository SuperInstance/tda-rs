/// Why something could not be computed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TdaError(pub String);

impl std::fmt::Display for TdaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TdaError {}

pub(crate) fn fail<T>(msg: impl Into<String>) -> Result<T, TdaError> {
    Err(TdaError(msg.into()))
}
