//! Patch writers overwrite live code in this process. They must never leave
//! the target's pages non-executable, as other threads may be running code
//! on them.
//!
//! ```
//! use stubbing::arena::{CodeArena, SealedArena};
//! use stubbing::patch::{DefaultPatcher, PatchWriter};
//!
//! // mov eax, 1; ret
//! let f = SealedArena::new()
//!     .place(None, &mut |_| Ok(vec![0xB8, 1, 0, 0, 0, 0xC3]))
//!     .unwrap();
//! let call: extern "C" fn() -> u32 = unsafe { std::mem::transmute(f.as_ptr()) };
//! assert_eq!(call(), 1);
//!
//! // Patch it to `mov eax, 2`.
//! unsafe { DefaultPatcher::new().write(f, &[0xB8, 2, 0, 0, 0]).unwrap() };
//! assert_eq!(call(), 2);
//! ```

use std::fmt::Debug;
use std::ptr::NonNull;
use std::sync::atomic::{Ordering, fence};

use crate::mem::Result;

#[cfg(target_os = "linux")]
mod alias;
mod protect;
mod reversible;

#[cfg(target_os = "linux")]
pub use alias::AliasPatcher;
pub use protect::ProtectPatcher;
pub use reversible::Patch;

/// The patch writer used by hooks that don't pick one explicitly:
/// [`AliasPatcher`] on Linux, [`ProtectPatcher`] elsewhere.
///
/// ```
/// use stubbing::arena::{CodeArena, SealedArena};
/// use stubbing::patch::{DefaultPatcher, PatchWriter};
///
/// static PATCHER: DefaultPatcher = DefaultPatcher::new();
///
/// // xor eax, eax; ret
/// let f = SealedArena::new().place(None, &mut |_| Ok(vec![0x31, 0xC0, 0xC3])).unwrap();
/// let call: extern "C" fn() -> u8 = unsafe { std::mem::transmute(f.as_ptr()) };
/// assert_eq!(call(), 0);
/// unsafe { PATCHER.write(f, &[0xB0, 9]).unwrap() }; // mov al, 9
/// assert_eq!(call(), 9);
/// ```
#[cfg(target_os = "linux")]
pub type DefaultPatcher = AliasPatcher;
/// The patch writer used by hooks that don't pick one explicitly:
/// [`AliasPatcher`] on Linux, [`ProtectPatcher`] elsewhere.
///
/// ```
/// use stubbing::arena::{CodeArena, SealedArena};
/// use stubbing::patch::{DefaultPatcher, PatchWriter};
///
/// static PATCHER: DefaultPatcher = DefaultPatcher::new();
///
/// // xor eax, eax; ret
/// let f = SealedArena::new().place(None, &mut |_| Ok(vec![0x31, 0xC0, 0xC3])).unwrap();
/// let call: extern "C" fn() -> u8 = unsafe { std::mem::transmute(f.as_ptr()) };
/// assert_eq!(call(), 0);
/// unsafe { PATCHER.write(f, &[0xB0, 9]).unwrap() }; // mov al, 9
/// assert_eq!(call(), 9);
/// ```
#[cfg(not(target_os = "linux"))]
pub type DefaultPatcher = ProtectPatcher;

/// Overwrites live code in a hooked function without ever making its pages
/// non-executable.
///
/// Take `&dyn PatchWriter` to let callers choose how code is patched:
///
/// ```
/// use std::ptr::NonNull;
///
/// use stubbing::arena::{CodeArena, SealedArena};
/// use stubbing::patch::{PatchWriter, ProtectPatcher};
///
/// /// Make the function at `f` return immediately.
/// unsafe fn disable(patcher: &dyn PatchWriter, f: NonNull<u8>) -> stubbing::mem::Result<()> {
///     unsafe { patcher.write(f, &[0xC3]) } // ret
/// }
///
/// // mov eax, 1; ret
/// let f = SealedArena::new().place(None, &mut |_| Ok(vec![0xB8, 1, 0, 0, 0, 0xC3])).unwrap();
/// let call: extern "C" fn() -> u32 = unsafe { std::mem::transmute(f.as_ptr()) };
/// unsafe { disable(&ProtectPatcher::new(), f).unwrap() };
/// let _ = call(); // returns at once, eax unset
/// assert_eq!(unsafe { f.as_ptr().read() }, 0xC3);
/// ```
pub trait PatchWriter: Debug + Send + Sync {
    /// Write `bytes` over the live code at `target`.
    ///
    /// # Safety
    /// `target..target + bytes.len()` must be mapped code, and `bytes` must
    /// leave it as valid instructions that start at instruction boundaries.
    unsafe fn write(&self, target: NonNull<u8>, bytes: &[u8]) -> Result<()>;
}

/// `jmp $` (`EB FE`) as a little endian `u16`.
const SPIN: u16 = 0xFEEB;
const CACHE_LINE: usize = 64;

/// Write `bytes` over the code at `target` so that a thread entering
/// `target` never runs a half written patch:
///
/// 1. the first two bytes become `jmp $`, so entering threads spin,
/// 2. the rest of the bytes are written,
/// 3. the first two bytes are replaced with the real ones.
///
/// Steps 1 and 3 are single stores, which x86 makes atomic as long as they
/// don't cross a cache line. When they would, the bytes are written in order.
///
/// `writable` gives the address to store the byte at each offset from
/// `target`, for patchers that write through another view of the memory.
///
/// A thread already running the overwritten instructions can still see them
/// half written; avoiding that needs every other thread suspended.
///
/// Patch writers are built on it; a custom one can be too, for example to
/// write through a view of the code it mapped itself. Here into a plain
/// buffer:
///
/// ```
/// use std::ptr::NonNull;
///
/// use stubbing::patch::staged_write;
///
/// let mut code = [0x90_u8; 8]; // nops
/// let target = NonNull::new(code.as_mut_ptr()).unwrap();
/// // jmp rel32 +0, written in place: the view is the target itself.
/// unsafe { staged_write(target, &[0xE9, 0, 0, 0, 0], |offset| target.as_ptr().add(offset)) };
/// assert_eq!(code, [0xE9, 0, 0, 0, 0, 0x90, 0x90, 0x90]);
/// ```
///
/// # Safety
/// `writable(offset)` must be a writable address whose byte is the byte at
/// `target + offset`, for every offset in `bytes`, and `bytes` must leave the
/// code valid.
pub unsafe fn staged_write(target: NonNull<u8>, bytes: &[u8], writable: impl Fn(usize) -> *mut u8) {
    let head_crosses_cache_line = (target.as_ptr() as usize) % CACHE_LINE == CACHE_LINE - 1;
    if bytes.len() < 2 || head_crosses_cache_line {
        for (offset, &byte) in bytes.iter().enumerate() {
            unsafe { writable(offset).write_volatile(byte) };
        }
        return;
    }

    unsafe {
        store_u16(writable(0), SPIN);
        fence(Ordering::SeqCst);
        for (offset, &byte) in bytes.iter().enumerate().skip(2) {
            writable(offset).write_volatile(byte);
        }
        fence(Ordering::SeqCst);
        store_u16(writable(0), u16::from_le_bytes([bytes[0], bytes[1]]));
    }
}

/// Store `value` with a single `mov`.
unsafe fn store_u16(ptr: *mut u8, value: u16) {
    unsafe {
        core::arch::asm!(
            "mov word ptr [{ptr}], {value:x}",
            ptr = in(reg) ptr,
            value = in(reg) value,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::{CodeArena, DualMappedArena, SealedArena};
    use crate::mem::Protection;
    #[cfg(target_os = "linux")]
    use crate::os;
    use crate::os::{Host, Os};

    // mov eax, 1; ret
    const RETURN_1: &[u8] = &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3];
    // mov eax, 2
    const SET_2: &[u8] = &[0xB8, 0x02, 0x00, 0x00, 0x00];

    /// Patch a function in `arena` that returns 1 to return 2, then patch
    /// it back. Returns the patched function's address.
    fn patch_and_restore(patcher: &dyn PatchWriter, arena: &dyn CodeArena) -> NonNull<u8> {
        let target = arena.place(None, &mut |_| Ok(RETURN_1.to_vec())).unwrap();
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(target.as_ptr()) };
        assert_eq!(f(), 1);

        unsafe { patcher.write(target, SET_2).unwrap() };
        assert_eq!(f(), 2);
        assert_eq!(
            Host::query_protection(target).unwrap(),
            Protection::ReadExecute
        );

        unsafe { patcher.write(target, &RETURN_1[..SET_2.len()]).unwrap() };
        assert_eq!(f(), 1);
        target
    }

    #[test]
    fn protect_patcher() {
        patch_and_restore(&ProtectPatcher::new(), &SealedArena::new());
    }

    /// Code in a dual-mapped arena runs from a view that is never writable
    /// while it runs, but must still be patchable (Windows maps that view
    /// with write access, then protects it down to read/execute).
    #[test]
    fn protect_patcher_on_dual_mapped_code() {
        patch_and_restore(&ProtectPatcher::new(), &DualMappedArena::new());
    }

    #[test]
    fn default_patcher_on_dual_mapped_code() {
        patch_and_restore(&DefaultPatcher::new(), &DualMappedArena::new());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn alias_patcher_replaces_page_with_memfd() {
        let target = patch_and_restore(&AliasPatcher::new(), &SealedArena::new()).as_ptr() as usize;

        let page = os::align_down(target, Host::page_size());
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let line = maps
            .lines()
            .find(|line| line.starts_with(&format!("{page:x}-")))
            .expect("patched page is mapped");
        assert!(
            line.contains(" r-xs ") && line.contains("memfd:stubbing"),
            "{line}"
        );
    }

    /// Two patchers on one page: the second must not swap the page again,
    /// or the first one's later writes (e.g. removing a hook) would go to a
    /// copy that no longer runs.
    #[cfg(target_os = "linux")]
    #[test]
    fn alias_patchers_share_swapped_pages() {
        let arena = SealedArena::new();
        let target = arena.place(None, &mut |_| Ok(RETURN_1.to_vec())).unwrap();
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(target.as_ptr()) };
        let (first, second) = (AliasPatcher::new(), AliasPatcher::new());

        unsafe { first.write(target, SET_2).unwrap() };
        assert_eq!(f(), 2);
        unsafe { second.write(target, &RETURN_1[..SET_2.len()]).unwrap() };
        assert_eq!(f(), 1);
        unsafe { first.write(target, SET_2).unwrap() };
        assert_eq!(f(), 2);
        unsafe { first.write(target, &RETURN_1[..SET_2.len()]).unwrap() };
        assert_eq!(f(), 1);
    }

    /// Threads patching neighbouring functions on one page must not restore
    /// the page's protection under each other.
    #[test]
    fn protect_patcher_threads_on_one_page() {
        const THREADS: usize = 8;
        // THREADS copies of `RETURN_1`, 8 bytes apart, all on one page.
        let code: Vec<u8> = (0..THREADS)
            .flat_map(|_| RETURN_1.iter().copied().chain([0xCC, 0xCC]))
            .collect();
        let base = SealedArena::new()
            .place(None, &mut |_| Ok(code.clone()))
            .unwrap()
            .as_ptr() as usize;
        let page = crate::os::align_down(base, Host::page_size());
        if crate::os::align_down(base + code.len() - 1, Host::page_size()) != page {
            return; // straddles a page; nothing to test
        }
        let before = Host::query_protection(NonNull::new(base as *mut u8).unwrap()).unwrap();

        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                scope.spawn(move || {
                    let target = NonNull::new((base + thread * 8) as *mut u8).unwrap();
                    let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(target.as_ptr()) };
                    for _ in 0..200 {
                        unsafe { ProtectPatcher.write(target, SET_2).unwrap() };
                        assert_eq!(f(), 2);
                        unsafe { ProtectPatcher.write(target, &RETURN_1[..5]).unwrap() };
                        assert_eq!(f(), 1);
                    }
                });
            }
        });
        let after = Host::query_protection(NonNull::new(base as *mut u8).unwrap()).unwrap();
        assert_eq!(after, before);
    }

    #[test]
    fn reversible_patch_toggles() {
        let patcher = ProtectPatcher::new();
        let target = SealedArena::new()
            .place(None, &mut |_| Ok(RETURN_1.to_vec()))
            .unwrap();
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(target.as_ptr()) };

        let mut patch = unsafe { Patch::new(&patcher, target, SET_2.to_vec()) };
        assert_eq!(patch.original(), &RETURN_1[..SET_2.len()]);
        for _ in 0..2 {
            unsafe { patch.apply().unwrap() };
            unsafe { patch.apply().unwrap() }; // already applied: nothing to do
            assert!(patch.is_applied());
            assert_eq!(f(), 2);
            unsafe { patch.remove().unwrap() };
            unsafe { patch.remove().unwrap() };
            assert!(!patch.is_applied());
            assert_eq!(f(), 1);
        }
    }

    #[test]
    fn staged_write_any_alignment() {
        let mut buf = [0u8; 3 * CACHE_LINE];
        let base = buf.as_ptr() as usize;
        let first_line = base.next_multiple_of(CACHE_LINE) - base;

        // The last offset puts the first two bytes in different cache lines.
        for line_offset in [0, CACHE_LINE - 2, CACHE_LINE - 1] {
            buf.fill(0);
            let start = first_line + line_offset;
            let target = NonNull::new(buf.as_mut_ptr().wrapping_add(start)).unwrap();
            unsafe { staged_write(target, &[1, 2, 3, 4, 5], |i| target.as_ptr().add(i)) };
            assert_eq!(&buf[start..start + 5], &[1, 2, 3, 4, 5]);
        }
    }
}
