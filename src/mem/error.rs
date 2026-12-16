use thiserror::Error;

/// Result alias for memory operations: `Result<T, MemoryError>`.
///
/// ```
/// # #[cfg(any(target_os = "linux", target_os = "windows"))] {
/// use stubbing::mem::{Protection, Result};
/// use stubbing::os::{Host, Os};
///
/// fn is_executable(ptr: std::ptr::NonNull<u8>) -> Result<bool> {
///     Ok(matches!(
///         Host::query_protection(ptr)?,
///         Protection::ReadExecute | Protection::ReadWriteExecute
///     ))
/// }
/// let page = Host::page_size();
/// let mem = unsafe { Host::alloc(page, Protection::ReadWrite, None).unwrap() };
/// assert!(!is_executable(mem).unwrap());
/// unsafe { Host::free(mem, page) };
/// # }
/// ```
pub type Result<T> = std::result::Result<T, MemoryError>;

/// Something went wrong allocating, mapping, querying, or protecting memory.
///
/// Returned by the [`os`](crate::os), [`mem`](crate::mem),
/// [`module`](crate::module) and [`patch`](crate::patch) layers, and wrapped
/// in [`Error::Memory`](crate::Error::Memory) by the layers above them.
///
/// ```
/// # #[cfg(any(target_os = "linux", target_os = "windows"))] {
/// use stubbing::mem::MemoryError;
/// use stubbing::module::Module;
///
/// let err = Module::loaded("not-a-real-module-1234").unwrap_err();
/// assert!(matches!(err, MemoryError::CantFindModule(ref name) if name == "not-a-real-module-1234"));
///
/// // Converts into the crate's error with `?`.
/// let err: stubbing::Error = err.into();
/// assert!(matches!(err, stubbing::Error::Memory(MemoryError::CantFindModule(_))));
/// # }
/// ```
#[derive(Debug, Error)]
pub enum MemoryError {
    /// A mutex guarding arena or alias state was poisoned by a panic.
    #[error("A lock was poisoned by a panic while it was held")]
    PoisonedLock,

    /// The platform page size could not be determined.
    #[error("Failed to retrieve page size")]
    NoPageSize,

    /// A request for fresh pages from the OS failed.
    #[error("Failed to allocate page memory")]
    CantAllocate,

    /// Setting up the two views (read/write and read/execute) of dual-mapped
    /// memory failed.
    #[error("Failed to map dual-view memory")]
    CantMapMemory,

    /// The current protection of the page at this address could not be read.
    #[error("Failed to query memory protection. Address: {0:x}")]
    CantQueryProtection(usize),

    /// The protection of the page at this address could not be changed.
    #[error("Failed to set memroy protection. Address: {0:x}")]
    CantSetMemoryProtection(usize),

    /// An allocation asked for more memory than is available.
    #[error("Not enough memory left in heap. Needs: {needs} | Has: {has}")]
    NoMemory {
        /// Bytes requested.
        needs: usize,
        /// Bytes available.
        has: usize,
    },

    /// No loaded module with this name could be found.
    #[error("Cant find module with name {0}")]
    CantFindModule(String),

    /// No symbol with this name could be found in the target module.
    #[error("Cant find symbol with name {0}")]
    CantFindSymbol(String),

    /// An address falls outside any region this code can act on.
    #[error("Address is not usable for this situation")]
    BadAdress(*const std::ffi::c_void),
}

// SAFETY: `BadAdress` only records an address to report; it is never
// dereferenced, so the error can move and be shared between threads (and
// so can the errors that wrap it, such as `stubbing::Error`).
unsafe impl Send for MemoryError {}
// SAFETY: as above.
unsafe impl Sync for MemoryError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync + 'static>() {}

    #[test]
    fn errors_cross_threads() {
        assert_send_sync::<MemoryError>();
        assert_send_sync::<crate::Error>();
        let error = std::thread::spawn(|| MemoryError::BadAdress(std::ptr::null()))
            .join()
            .unwrap();
        let _: Box<dyn std::error::Error + Send + Sync> = Box::new(error);
    }
}
