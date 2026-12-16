use std::ptr::NonNull;

use super::{PatchWriter, staged_write};
use crate::mem::{ProtectGuard, Protection, Result};
use crate::os::{Host, Os};

/// Makes the target's pages read/write/execute while patching, then restores
/// their original protection. The pages stay executable throughout, so other
/// code on them keeps running.
///
/// Works wherever pages can be made writable and executable at once; the
/// default on Windows. That excludes the executable view of a
/// [`DualMappedArena`](crate::arena::DualMappedArena) on Windows, which is
/// mapped without write access: rewrite code placed in an arena with
/// [`CodeArena::write_at`](crate::arena::CodeArena::write_at) instead.
///
/// ```
/// use std::hint::black_box;
/// use std::ptr::NonNull;
///
/// use stubbing::os::{Host, Os};
/// use stubbing::patch::{PatchWriter, ProtectPatcher};
///
/// #[inline(never)]
/// extern "C" fn answer() -> u32 {
///     black_box(1)
/// }
///
/// let target = NonNull::new(answer as *mut u8).unwrap();
/// let before = Host::query_protection(target).unwrap();
/// let original = unsafe { std::slice::from_raw_parts(target.as_ptr(), 6) }.to_vec();
///
/// let patcher = ProtectPatcher::new();
/// unsafe { patcher.write(target, &[0xB8, 7, 0, 0, 0, 0xC3]).unwrap() }; // mov eax, 7; ret
/// assert_eq!(black_box(answer as extern "C" fn() -> u32)(), 7);
/// assert_eq!(Host::query_protection(target).unwrap(), before); // restored
///
/// unsafe { patcher.write(target, &original).unwrap() };
/// assert_eq!(black_box(answer as extern "C" fn() -> u32)(), 1);
/// ```
#[derive(Debug)]
pub struct ProtectPatcher;

impl ProtectPatcher {
    /// Creates the patcher; it holds no state.
    pub const fn new() -> Self {
        Self
    }
}

impl Default for ProtectPatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl PatchWriter for ProtectPatcher {
    unsafe fn write(&self, target: NonNull<u8>, bytes: &[u8]) -> Result<()> {
        let _guard =
            unsafe { ProtectGuard::new(target, bytes.len(), Protection::ReadWriteExecute)? };
        unsafe {
            staged_write(target, bytes, |i| target.as_ptr().add(i));
            Host::flush_icache(target, bytes.len());
        }
        Ok(())
    }
}
