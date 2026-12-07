use thiserror::Error;

pub type Result<T> = std::result::Result<T, ForgeError>;

#[derive(Debug, Error)]
pub enum ForgeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid binary format: {0}")]
    InvalidFormat(String),

    #[error("bounds or alignment error: {0}")]
    Bounds(String),

    #[error("unsupported dtype: {0}")]
    UnsupportedDType(String),

    #[error("unsupported model architecture: {0}")]
    UnsupportedArch(String),

    #[error("missing required metadata or tensor: {0}")]
    Missing(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("backend error: {0}")]
    Backend(String),

    #[error("model hub error: {0}")]
    Hub(String),
}
