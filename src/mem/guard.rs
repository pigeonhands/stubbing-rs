use std::ptr::NonNull;

use super::{MemoryError, Protection, Result};
use crate::os::{self, Host, Os};

/// Changes the protection of every page covering a byte range and restores
/// each page's original protection when dropped.
///
/// Pages in the range keep their own original protection, even when they
/// differ. Here a range straddling a read/execute and a read-only page is
/// made writable for a scope:
///
/// ```
/// # fn main() -> Result<(), stubbing::mem::MemoryError> {
/// use stubbing::mem::{ProtectGuard, Protection};
/// use stubbing::os::{Host, Os};
///
/// let page = Host::page_size();
/// let mem = unsafe { Host::alloc(2 * page, Protection::ReadExecute, None)? };
/// let second = unsafe { mem.add(page) };
/// unsafe { Host::protect(second, page, Protection::Read)? };
///
/// let straddling = unsafe { mem.add(page - 2) };
/// {
///     let _guard = unsafe { ProtectGuard::new(straddling, 4, Protection::ReadWrite)? };
///     unsafe { straddling.write_bytes(0x90, 4) };
///     assert_eq!(Host::query_protection(second)?, Protection::ReadWrite);
/// }
/// assert_eq!(Host::query_protection(mem)?, Protection::ReadExecute);
/// assert_eq!(Host::query_protection(second)?, Protection::Read);
/// unsafe { Host::free(mem, 2 * page) };
/// # Ok(())
/// # }
/// ```
pub struct ProtectGuard {
    page_size: usize,
    original: Vec<(NonNull<u8>, Protection)>,
}

impl ProtectGuard {
    /// Give every page covering `ptr..ptr + len` the protection
    /// `protection`, remembering each one's current protection.
    ///
    /// # Safety
    /// Every page covering `ptr..ptr + len` must be mapped, and no code may
    /// rely on those pages keeping their protection until the guard drops.
    pub unsafe fn new(ptr: NonNull<u8>, len: usize, protection: Protection) -> Result<Self> {
        let page_size = Host::page_size();
        let (start, range_len) = os::page_range(ptr.as_ptr() as usize, len);

        let mut guard = Self {
            page_size,
            original: Vec::with_capacity(range_len / page_size),
        };

        for page in (start..start + range_len).step_by(page_size) {
            let page =
                NonNull::new(page as *mut u8).ok_or(MemoryError::BadAdress(ptr.as_ptr().cast()))?;
            let original = Host::query_protection(page)?;
            unsafe { Host::protect(page, page_size, protection)? };
            // Pushed only once changed, so a failure part way restores just these.
            guard.original.push((page, original));
        }

        Ok(guard)
    }
}

impl Drop for ProtectGuard {
    fn drop(&mut self) {
        for &(page, protection) in &self.original {
            // Nothing useful can be done with a failure while dropping.
            let _ = unsafe { Host::protect(page, self.page_size, protection) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_covers_page_crossing_range_and_restores() {
        let page_size = Host::page_size();
        let pages = unsafe { Host::alloc(2 * page_size, Protection::ReadExecute, None).unwrap() };
        let second = unsafe { pages.add(page_size) };
        unsafe { Host::protect(second, page_size, Protection::Read).unwrap() };

        // Two bytes either side of the page boundary.
        let ptr = unsafe { pages.add(page_size - 2) };
        {
            let _guard =
                unsafe { ProtectGuard::new(ptr, 4, Protection::ReadWriteExecute).unwrap() };
            assert_eq!(
                Host::query_protection(pages).unwrap(),
                Protection::ReadWriteExecute
            );
            assert_eq!(
                Host::query_protection(second).unwrap(),
                Protection::ReadWriteExecute
            );
            unsafe { ptr.as_ptr().write_bytes(0xCC, 4) };
        }

        // Each page gets its own original protection back.
        assert_eq!(
            Host::query_protection(pages).unwrap(),
            Protection::ReadExecute
        );
        assert_eq!(Host::query_protection(second).unwrap(), Protection::Read);
        unsafe { Host::free(pages, 2 * page_size) };
    }
}
