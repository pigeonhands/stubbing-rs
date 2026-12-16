//! Page protection and the RAII guard that changes it, over the platform
//! memory primitives in [`os`](crate::os). Used by arenas and patchers.
//!
//! ```
//! # #[cfg(any(target_os = "linux", target_os = "windows"))] {
//! # fn main() -> Result<(), stubbing::mem::MemoryError> {
//! use stubbing::mem::{ProtectGuard, Protection};
//! use stubbing::os::{Host, Os};
//!
//! let page = Host::page_size();
//! let code = unsafe { Host::alloc(page, Protection::ReadExecute, None)? };
//! {
//!     // Writable (and still executable) until the guard drops.
//!     let _guard = unsafe { ProtectGuard::new(code, 1, Protection::ReadWriteExecute)? };
//!     unsafe { code.write(0xC3) }; // ret
//! }
//! assert_eq!(Host::query_protection(code)?, Protection::ReadExecute);
//! unsafe { Host::free(code, page) };
//! # Ok(())
//! # }
//! # main().unwrap();
//! # }
//! ```

/// Errors from allocating, mapping, querying, or protecting memory.
///
/// Both are re-exported from [`mem`](crate::mem), and [`MemoryError`]
/// converts into the crate's [`Error`](crate::Error) with `?`.
///
/// ```
/// # #[cfg(any(target_os = "linux", target_os = "windows"))] {
/// use stubbing::mem::error::{MemoryError, Result};
/// use stubbing::module::Module;
///
/// fn has_module(name: &str) -> Result<bool> {
///     match Module::loaded(name) {
///         Ok(_) => Ok(true),
///         Err(MemoryError::CantFindModule(_)) => Ok(false),
///         Err(err) => Err(err),
///     }
/// }
/// assert!(!has_module("not-a-real-module-1234").unwrap());
/// # }
/// ```
pub mod error;

pub use error::{MemoryError, Result};

/// Access rights a range of pages can carry.
///
/// Passed to and returned by the [`Os`](crate::os::Os) primitives. Arenas
/// write code into [`ReadWrite`](Protection::ReadWrite) memory and run it
/// from [`ReadExecute`](Protection::ReadExecute) memory; memory that is
/// writable and executable at once is avoided.
///
/// ```
/// # #[cfg(any(target_os = "linux", target_os = "windows"))] {
/// use stubbing::mem::Protection;
/// use stubbing::os::{Host, Os};
///
/// let page = Host::page_size();
/// unsafe {
///     let mem = Host::alloc(page, Protection::ReadWrite, None).unwrap();
///     mem.write(0xC3); // ret
///     Host::protect(mem, page, Protection::ReadExecute).unwrap();
///     assert_eq!(Host::query_protection(mem).unwrap(), Protection::ReadExecute);
///     Host::free(mem, page);
/// }
/// # }
/// ```
#[cfg_attr(feature = "reflect", derive(facet::Facet))]
#[cfg_attr(feature = "reflect", repr(u8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protection {
    /// No access at all.
    NoAccess,
    /// Readable only.
    Read,
    /// Readable and writable.
    ReadWrite,
    /// Readable and executable.
    ReadExecute,
    /// Readable, writable, and executable.
    ReadWriteExecute,
    /// A platform specific protection value.
    Native(usize),
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod guard;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use guard::ProtectGuard;
