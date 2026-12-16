use std::ptr::NonNull;

use super::{Assemble, CodeArena};
use crate::error::Result;
use crate::mem::{MemoryError, Protection};
use crate::os::{self, Host, Os};

/// Gives each piece of code fresh read/write memory, which is made
/// read/execute once the code is copied in and never written again.
/// Executable memory never changes protection after it can be run, at the
/// cost of at least a page per hook.
///
/// Useful where mapping memory twice is not allowed or wanted. Its
/// [`write_at`](CodeArena::write_at) makes the pages briefly writable (and
/// not executable), so only use it on code nothing is running.
///
/// ```
/// use stubbing::arena::{CodeArena, SealedArena};
/// use stubbing::mem::Protection;
/// use stubbing::os::{Host, Os};
///
/// let arena = SealedArena::new();
/// let code = arena.place(None, &mut |_| Ok(vec![0xB8, 7, 0, 0, 0, 0xC3])).unwrap();
/// assert_eq!(Host::query_protection(code).unwrap(), Protection::ReadExecute);
/// # #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] {
/// let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(code.as_ptr()) };
/// assert_eq!(f(), 7);
/// # }
/// ```
#[derive(Debug)]
pub struct SealedArena;

impl SealedArena {
    /// Creates the arena; it holds no state and allocates per placement.
    pub const fn new() -> Self {
        Self
    }
}

impl Default for SealedArena {
    fn default() -> Self {
        Self::new()
    }
}

/// Copy `code` into `memory` and make it executable.
unsafe fn seal(memory: NonNull<u8>, size: usize, code: &[u8]) -> Result<()> {
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), memory.as_ptr(), code.len());
        Host::protect(memory, size, Protection::ReadExecute)?;
        Host::flush_icache(memory, code.len());
    }
    Ok(())
}

impl CodeArena for SealedArena {
    fn place(&self, near: Option<usize>, assemble: &mut Assemble) -> Result<NonNull<u8>> {
        let page_size = Host::page_size();
        let mut size = page_size;

        loop {
            let memory = unsafe { Host::alloc(size, Protection::ReadWrite, near)? };

            let code = match assemble(memory.as_ptr() as usize) {
                Ok(code) if code.len() <= size => code,
                Ok(code) => {
                    // Too big; try again with enough pages.
                    unsafe { Host::free(memory, size) };
                    size = os::align_up(code.len(), page_size);
                    continue;
                }
                Err(err) => {
                    unsafe { Host::free(memory, size) };
                    return Err(err);
                }
            };

            if let Err(err) = unsafe { seal(memory, size, &code) } {
                unsafe { Host::free(memory, size) };
                return Err(err);
            }
            return Ok(memory);
        }
    }

    unsafe fn write_at(&self, at: usize, bytes: &[u8]) -> Result<()> {
        // Sealed memory is plain RX pages: flip the affected pages to RW,
        // write, then seal them back to RX.
        let page = Host::page_size();
        let base = at & !(page - 1);
        let span = os::align_up(at + bytes.len(), page) - base;
        let page_ptr =
            NonNull::new(base as *mut u8).ok_or(MemoryError::BadAdress(at as *const _))?;
        unsafe {
            Host::protect(page_ptr, span, Protection::ReadWrite)?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
            Host::protect(page_ptr, span, Protection::ReadExecute)?;
            Host::flush_icache(page_ptr, span);
        }
        Ok(())
    }
}
