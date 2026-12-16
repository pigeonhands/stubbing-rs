//! The host operating system's memory and module primitives.
//!
//! Each supported OS implements [`Os`] on a zero-sized type, and [`Host`] is
//! the one this crate was built for. Everything else in the crate (arenas,
//! patchers, modules) is written against [`Os`], so adding a platform means
//! adding one module that implements it.
//!
//! ```
//! # fn main() -> Result<(), stubbing::mem::MemoryError> {
//! use stubbing::mem::Protection;
//! use stubbing::os::{Host, Os};
//!
//! let page = Host::page_size();
//! assert!(page.is_power_of_two());
//!
//! // A fresh page, writable while code is copied in, then executable.
//! let code = unsafe { Host::alloc(page, Protection::ReadWrite, None)? };
//! unsafe {
//!     std::ptr::copy_nonoverlapping([0xB8, 42, 0, 0, 0, 0xC3].as_ptr(), code.as_ptr(), 6);
//!     Host::protect(code, page, Protection::ReadExecute)?;
//!     Host::flush_icache(code, 6);
//! }
//! # #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] {
//! let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(code.as_ptr()) };
//! assert_eq!(f(), 42); // mov eax, 42; ret
//! # }
//! unsafe { Host::free(code, page) };
//! # Ok(())
//! # }
//! ```

use std::ffi::{CStr, OsStr, c_void};
use std::ptr::NonNull;

use crate::mem::{Protection, Result};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::Linux;
/// The operating system this crate was built for. Use it for the [`Os`]
/// primitives, which are associated functions.
///
/// ```
/// use stubbing::mem::Protection;
/// use stubbing::os::{Host, Os, in_near_range};
///
/// // A page within rel32 reach of this function's code, if one is free.
/// let near = Host::page_size as fn() -> usize as usize;
/// let page = Host::page_size();
/// let mem = unsafe { Host::alloc(page, Protection::ReadWrite, Some(near)).unwrap() };
/// assert!(in_near_range(near, mem.as_ptr() as usize));
/// unsafe { Host::free(mem, page) };
/// ```
#[cfg(target_os = "linux")]
pub type Host = Linux;

#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
pub use windows::Windows;
/// The operating system this crate was built for. Use it for the [`Os`]
/// primitives, which are associated functions.
///
/// ```
/// use stubbing::mem::Protection;
/// use stubbing::os::{Host, Os, in_near_range};
///
/// // A page within rel32 reach of this function's code, if one is free.
/// let near = Host::page_size as fn() -> usize as usize;
/// let page = Host::page_size();
/// let mem = unsafe { Host::alloc(page, Protection::ReadWrite, Some(near)).unwrap() };
/// assert!(in_near_range(near, mem.as_ptr() as usize));
/// unsafe { Host::free(mem, page) };
/// ```
#[cfg(target_os = "windows")]
pub type Host = Windows;

use crate::arch::REL32_REACH;

/// The same memory mapped twice: once writable, once executable.
///
/// Made by [`Os::dual_map`]. Writes through [`rw`](Self::rw) show up at
/// [`rx`](Self::rx), which stays read/execute, so code can be added next to
/// running code without ever making it writable.
///
/// ```
/// use stubbing::mem::Protection;
/// use stubbing::os::{DualMapping, Host, Os};
///
/// let map: DualMapping = unsafe { Host::dual_map(Host::page_size(), None).unwrap() };
/// unsafe {
///     map.rw.as_ptr().write(0xC3); // ret
///     Host::flush_icache(map.rx, 1);
/// }
/// assert_eq!(unsafe { map.rx.as_ptr().read() }, 0xC3);
/// assert_eq!(Host::query_protection(map.rx).unwrap(), Protection::ReadExecute);
/// ```
#[derive(Debug)]
pub struct DualMapping {
    /// The read/write view, for writing code.
    pub rw: NonNull<u8>,
    /// The read/execute view, for running it.
    pub rx: NonNull<u8>,
    /// Length of each view in bytes.
    pub len: usize,
}

/// A handle to a loaded module (shared object / DLL), as the OS gives it:
/// the `dlopen` handle on Linux, the `HMODULE` on Windows.
///
/// Usually reached through [`Module::handle`](crate::module::Module::handle),
/// and usable with the [`Os`] module primitives or the OS's own API.
///
/// ```
/// use stubbing::module::Module;
/// use stubbing::os::{Host, ModuleHandle, Os};
///
/// # #[cfg(target_os = "linux")]
/// let (name, symbol) = ("libc.so.6", c"getpid");
/// # #[cfg(windows)]
/// # let (name, symbol) = ("kernel32.dll", c"GetCurrentProcessId");
/// let module = Module::loaded(name).unwrap();
/// let handle: ModuleHandle = module.handle();
/// let by_handle = Host::module_symbol(handle, symbol).unwrap();
/// assert_eq!(by_handle, module.symbol(symbol).unwrap());
/// ```
#[cfg_attr(feature = "reflect", derive(facet::Facet))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModuleHandle(#[cfg_attr(feature = "reflect", facet(opaque))] pub NonNull<c_void>);

// Module handles are process-wide identifiers, usable from any thread.
unsafe impl Send for ModuleHandle {}
unsafe impl Sync for ModuleHandle {}

/// The primitives an operating system provides. Implemented by a zero-sized
/// type per OS; use [`Host`] for the current one.
///
/// Everything is an associated function, so code written against the
/// trait takes the OS as a type parameter:
///
/// ```
/// use stubbing::mem::{Protection, Result};
/// use stubbing::os::{Host, Os};
///
/// /// A read-only page holding `bytes`.
/// fn read_only_page<O: Os>(bytes: &[u8]) -> Result<std::ptr::NonNull<u8>> {
///     let page = O::page_size();
///     assert!(bytes.len() <= page);
///     unsafe {
///         let mem = O::alloc(page, Protection::ReadWrite, None)?;
///         std::ptr::copy_nonoverlapping(bytes.as_ptr(), mem.as_ptr(), bytes.len());
///         O::protect(mem, page, Protection::Read)?;
///         Ok(mem)
///     }
/// }
///
/// let mem = read_only_page::<Host>(b"hello").unwrap();
/// assert_eq!(Host::query_protection(mem).unwrap(), Protection::Read);
/// assert_eq!(unsafe { mem.as_ptr().read() }, b'h');
/// unsafe { Host::free(mem, Host::page_size()) };
/// ```
pub trait Os {
    /// The size of a page of memory.
    fn page_size() -> usize;

    /// Allocate `len` bytes of fresh pages with `protection`, as close to
    /// `near` as possible (see [`in_near_range`]), falling back to anywhere.
    ///
    /// # Safety
    /// The memory must be released with [`free`](Os::free) and the same `len`.
    unsafe fn alloc(len: usize, protection: Protection, near: Option<usize>)
    -> Result<NonNull<u8>>;

    /// Release memory from [`alloc`](Os::alloc).
    ///
    /// # Safety
    /// `ptr` and `len` must come from one `alloc`, and nothing may use the
    /// memory afterwards.
    unsafe fn free(ptr: NonNull<u8>, len: usize);

    /// Change the protection of the pages covering `ptr..ptr + len`.
    ///
    /// # Safety
    /// The pages must be mapped, and nothing may rely on their old protection.
    unsafe fn protect(ptr: NonNull<u8>, len: usize, protection: Protection) -> Result<()>;

    /// The protection of the page containing `ptr`.
    fn query_protection(ptr: NonNull<u8>) -> Result<Protection>;

    /// Map `len` bytes twice, writable and executable, with the executable
    /// view as close to `near` as possible.
    ///
    /// # Safety
    /// The views are never unmapped; they live for the rest of the process.
    unsafe fn dual_map(len: usize, near: Option<usize>) -> Result<DualMapping>;

    /// Make code written to `ptr..ptr + len` visible to instruction fetch.
    ///
    /// # Safety
    /// The range must be mapped.
    unsafe fn flush_icache(ptr: NonNull<u8>, len: usize);

    /// Load the module `name` (a path or a name the OS searches for),
    /// taking a reference that [`close_module`](Os::close_module) releases.
    ///
    /// # Safety
    /// Loading a module runs its initialisers.
    unsafe fn open_module(name: &OsStr) -> Result<ModuleHandle>;

    /// An already-loaded module, without loading it. Returns whether the
    /// handle holds a reference that must be released with
    /// [`close_module`](Os::close_module).
    fn loaded_module(name: &OsStr) -> Result<(ModuleHandle, bool)>;

    /// The main program's module. Returns whether the handle holds a
    /// reference, as for [`loaded_module`](Os::loaded_module).
    fn current_module() -> Result<(ModuleHandle, bool)>;

    /// Release a reference taken by [`open_module`](Os::open_module) or
    /// [`loaded_module`](Os::loaded_module).
    ///
    /// # Safety
    /// Nothing from the module may be used once its last reference is gone.
    unsafe fn close_module(module: ModuleHandle);

    /// The address of `symbol` in `module`.
    fn module_symbol(module: ModuleHandle, symbol: &CStr) -> Result<NonNull<c_void>>;

    /// The address of `symbol` in the loaded module named `module`, or in any
    /// loaded module when `module` is `None`.
    ///
    /// # Safety
    /// On Linux a named module that isn't loaded yet is loaded (and kept).
    unsafe fn find_symbol(module: Option<&CStr>, symbol: &CStr) -> Result<NonNull<c_void>>;
}

/// Round `value` up to a multiple of `align`, a power of two.
///
/// ```
/// use stubbing::os::align_up;
/// assert_eq!(align_up(0x1001, 0x1000), 0x2000);
/// assert_eq!(align_up(0x1000, 0x1000), 0x1000);
/// ```
pub const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

/// Round `value` down to a multiple of `align`, a power of two.
///
/// ```
/// use stubbing::os::align_down;
/// assert_eq!(align_down(0x1FFF, 0x1000), 0x1000);
/// ```
pub const fn align_down(value: usize, align: usize) -> usize {
    value & !(align - 1)
}

/// The page-aligned start and length of the pages covering `[ptr, ptr + len)`.
/// An empty range still covers the page `ptr` is on.
///
/// ```
/// use stubbing::os::{Host, Os, page_range};
///
/// let page = Host::page_size();
/// // Two bytes either side of a page boundary cover both pages.
/// assert_eq!(page_range(3 * page - 2, 4), (2 * page, 2 * page));
/// assert_eq!(page_range(page, 0), (page, page));
/// ```
pub fn page_range(ptr: usize, len: usize) -> (usize, usize) {
    let page_size = Host::page_size();
    let start = align_down(ptr, page_size);
    let end = align_up(ptr + len.max(1), page_size);
    (start, end - start)
}

/// Whether host code at `from` can reach `to` with a rel32 branch or
/// RIP-relative operand. Arenas use this for their `near` hint, since the
/// code they place runs on the host. For other instruction sets use
/// [`Arch::in_near_range`](crate::arch::Arch::in_near_range).
///
/// ```
/// use stubbing::os::in_near_range;
///
/// let here = in_near_range as fn(usize, usize) -> bool as usize;
/// assert!(in_near_range(here, here + 0x1000));
/// # #[cfg(target_pointer_width = "64")]
/// assert!(!in_near_range(here, here + 0x1_0000_0000)); // beyond ±2GB
/// ```
pub fn in_near_range(from: usize, to: usize) -> bool {
    // On 32bit, rel32 offsets wrap around and reach every address.
    cfg!(target_pointer_width = "32") || from.abs_diff(to) < REL32_REACH
}

/// Addresses within near range of `near`, `step` apart, moving outwards
/// from it alternately up and down.
#[allow(dead_code)] // unused on hosts whose allocators take no hint
fn near_candidates(near: usize, step: usize) -> impl Iterator<Item = usize> {
    let base = align_down(near, step);
    (1..REL32_REACH / step)
        .flat_map(move |i| [base.checked_add(i * step), base.checked_sub(i * step)])
        .flatten()
        .filter(move |&addr| addr != 0 && in_near_range(near, addr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_protect_query_free() {
        let page = Host::page_size();
        unsafe {
            let mem = Host::alloc(page, Protection::ReadWrite, None).unwrap();
            assert_eq!(Host::query_protection(mem).unwrap(), Protection::ReadWrite);
            Host::protect(mem, page, Protection::ReadExecute).unwrap();
            assert_eq!(
                Host::query_protection(mem).unwrap(),
                Protection::ReadExecute
            );
            Host::free(mem, page);
        }
    }

    #[test]
    fn protect_covers_the_pages_of_an_unaligned_range() {
        let page = Host::page_size();
        unsafe {
            let mem = Host::alloc(2 * page, Protection::ReadWrite, None).unwrap();
            // A range starting mid-page and crossing into the next page.
            let inner = mem.add(page / 2);
            Host::protect(inner, page, Protection::ReadExecute).unwrap();
            for at in [mem, mem.add(page)] {
                assert_eq!(Host::query_protection(at).unwrap(), Protection::ReadExecute);
            }
            Host::free(mem, 2 * page);
        }
    }

    #[test]
    fn alloc_near() {
        let near = alloc_near as fn() as usize;
        let page = Host::page_size();
        unsafe {
            let mem = Host::alloc(page, Protection::ReadWrite, Some(near)).unwrap();
            assert!(in_near_range(near, mem.as_ptr() as usize));
            Host::free(mem, page);
        }
    }

    #[test]
    fn dual_map_views_share_memory() {
        let page = Host::page_size();
        let map = unsafe { Host::dual_map(page, None).unwrap() };
        unsafe { map.rw.as_ptr().write(0xC3) };
        assert_eq!(unsafe { map.rx.as_ptr().read() }, 0xC3);
        assert_eq!(
            Host::query_protection(map.rx).unwrap(),
            Protection::ReadExecute
        );
    }

    #[test]
    fn page_range_covers_crossing() {
        let page = Host::page_size();
        assert_eq!(page_range(page - 1, 2), (0, 2 * page));
        assert_eq!(page_range(page, 1), (page, page));
    }
}
