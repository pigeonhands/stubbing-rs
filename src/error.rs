//! The crate's error type.
//!
//! Everything that places or assembles code returns [`Result`], whose
//! [`Error`](enum@Error) wraps the lower level [`MemoryError`] and the assembler's
//! errors, so `?` works across all of them.
//!
//! ```
//! use stubbing::arch::X86_64;
//! use stubbing::stub::Stub;
//! use stubbing::x86::asm::*;
//!
//! /// `ret` assembled for `ip`, directly and as a stub.
//! fn ret_at(ip: u64) -> stubbing::Result<Vec<u8>> {
//!     let mut a = CodeAssembler::new(64)?;
//!     a.ret()?;
//!     let direct = a.assemble(ip)?; // fails with an iced-x86 error
//!     let stub = Stub::<X86_64>::new()
//!         .code(|a, _| Ok(a.ret()?))
//!         .assemble(ip)?; // fails with a stubbing::Error
//!     assert_eq!(direct, stub.bytes());
//!     Ok(direct)
//! }
//! assert_eq!(ret_at(0x1000).unwrap(), [0xC3]);
//! ```

use thiserror::Error;

pub use crate::mem::MemoryError;

/// Result alias for the crate's fallible operations: `Result<T, Error>`.
///
/// ```
/// # #[cfg(any(target_os = "linux", target_os = "windows"))] {
/// use stubbing::arena::{CodeArena, SealedArena};
///
/// fn place_ret(arena: &dyn CodeArena) -> stubbing::Result<usize> {
///     let code = arena.place(None, &mut |_| Ok(vec![0xC3]))?; // ret
///     Ok(code.as_ptr() as usize)
/// }
/// assert_ne!(place_ret(&SealedArena::new()).unwrap(), 0);
/// # }
/// ```
pub type Result<T> = std::result::Result<T, Error>;

/// Anything that can go wrong placing or assembling code.
///
/// Match on it to tell mistakes in the code being built from failures of
/// the system:
///
/// ```
/// use stubbing::Error;
/// use stubbing::arch::X86;
/// use stubbing::stub::{Ptr, Stub};
///
/// // A part reserved but never defined.
/// let mut stub = Stub::<X86>::new();
/// stub.code_part();
/// assert!(matches!(stub.assemble(0x1000), Err(Error::UndefinedPart(0))));
///
/// // A 64-bit pointer in a 32-bit instruction set's pointer slot.
/// let mut stub = Stub::<X86>::new().code(|a, _| Ok(a.ret()?));
/// stub.data(Ptr(0x1_0000_0000));
/// let err = stub.assemble(0x1000).unwrap_err();
/// assert!(matches!(err, Error::SlotOverflow { width: 4, .. }));
/// assert_eq!(err.to_string(), "value 0x100000000 does not fit in a 4 byte slot");
/// ```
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
