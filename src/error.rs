//! The crate's error type.

use thiserror::Error;

pub use crate::mem::MemoryError;

/// Result alias for the crate's fallible operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Anything that can go wrong placing or assembling code.
#[derive(Debug, Error)]
pub enum Error {
    /// Allocating, mapping, or protecting memory failed.
    #[error(transparent)]
    Memory(#[from] MemoryError),

    /// The x86 assembler rejected an instruction or couldn't encode the code.
    #[cfg(feature = "x86")]
    #[error(transparent)]
    X86(#[from] iced_x86::IcedError),

    /// The code's assembler failed with an error of the caller's own type,
    /// which typed helpers hand back to the caller instead.
    #[error("assembling the code failed")]
    Assemble,

    /// Any other error from a custom arena or assembler.
    #[error(transparent)]
    Other(Box<dyn std::error::Error + Send + Sync>),
}
