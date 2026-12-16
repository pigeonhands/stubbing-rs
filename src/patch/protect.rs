use std::ptr::NonNull;
use std::sync::Mutex;

use super::{PatchWriter, staged_write};
use crate::mem::{ProtectGuard, Protection, Result};
use crate::os::{Host, Os};

/// Makes the target's pages read/write/execute while patching, then restores
/// their original protection. The pages stay executable throughout, so other
/// code on them keeps running.
///
/// Every `ProtectPatcher` write is serialised by one process-wide lock, so
/// threads patching code on the same page can't restore its protection
/// under each other.
///
/// Works wherever pages can be made writable and executable at once,
/// including code placed in a
/// [`DualMappedArena`](crate::arena::DualMappedArena); the default on
/// Windows.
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

/// Held while a page's protection is raised: two writers to one page would
/// otherwise save each other's raised protection as "original", restoring
/// it to read/write/execute for good, or drop it back to read/execute while
/// the other is still writing.
static WRITING: Mutex<()> = Mutex::new(());

impl PatchWriter for ProtectPatcher {
    unsafe fn write(&self, target: NonNull<u8>, bytes: &[u8]) -> Result<()> {
        // The lock guards no data, so a poisoned lock is still usable.
        let _writing = WRITING
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _guard =
            unsafe { ProtectGuard::new(target, bytes.len(), Protection::ReadWriteExecute)? };
        unsafe {
            staged_write(target, bytes, |i| target.as_ptr().add(i));
            Host::flush_icache(target, bytes.len());
        }
        Ok(())
    }
}
