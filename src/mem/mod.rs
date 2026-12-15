//! Page protection and the RAII guard that changes it, over the platform
//! memory primitives in [`os`](crate::os). Used by arenas and patchers.
//!
//! ```
//! use stubbing::mem::Protection;
//! let writable = Protection::ReadWrite; // to copy code in
//! let runnable = Protection::ReadExecute; // to run it
//! # let _ = (writable, runnable);
//! ```

/// Errors from allocating, mapping, querying, or protecting memory.
pub mod error;

pub use error::{MemoryError, Result};

/// Access rights a range of pages can carry.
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
