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

    /// x86 code couldn't be moved to a new address.
    #[cfg(feature = "x86")]
    #[error(transparent)]
    Relocate(#[from] crate::x86::relocate::RelocateError),

    /// The code's assembler failed with an error of the caller's own type,
    /// which typed helpers hand back to the caller instead.
    #[error("assembling the code failed")]
    Assemble,

    /// A stub's parts kept moving between assembly passes, so their
    /// addresses never settled.
    #[error("stub layout did not settle after {0} assembly passes")]
    UnstableLayout(usize),

    /// A stub part was used without being defined.
    #[error("stub part {0} was never defined")]
    UndefinedPart(usize),

    /// A value doesn't fit in the data slot it was written to.
    #[error("value {value:#x} does not fit in a {width} byte slot")]
    SlotOverflow {
        /// The value written.
        value: u64,
        /// The slot's width in bytes.
        width: usize,
    },

    /// Any other error from a custom arena or assembler.
    #[error(transparent)]
    Other(Box<dyn std::error::Error + Send + Sync>),
}
