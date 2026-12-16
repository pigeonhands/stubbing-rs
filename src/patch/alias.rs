use std::ptr::NonNull;
use std::sync::Mutex;

use super::{PatchWriter, staged_write};
use crate::mem::{MemoryError, Result};
use crate::os::{self, Host, Linux, Os};

/// A writable view of one page of code.
#[derive(Debug)]
struct Alias {
    page: usize,
    /// Address of the writable view.
    rw: usize,
}

/// Every page swapped so far, by any `AliasPatcher`.
///
/// This is process-wide: swapping a page again would map a new copy over
/// the old one, leaving whoever wrote through the old view writing to
/// memory that no longer runs. Holding it also serialises all writes.
static ALIASES: Mutex<Vec<Alias>> = Mutex::new(Vec::new());

/// Patches through a second, writable view of the target's pages, so their
/// protection never changes.
///
/// The first patch to a page swaps it for a memfd-backed copy (same bytes,
/// same protection) that also has a writable view. Later patches to that
/// page, including removing the hook, go straight through that view.
///
/// All `AliasPatcher`s share one record of swapped pages, so any number of
/// them (in any crate) can patch the same page.
///
/// Caveats:
/// - A swapped page is no longer file-backed, so `/proc/self/maps` shows it
///   as `memfd:stubbing` and debuggers/profilers may not symbolize it.
/// - Nothing else may write to the page while it is being swapped.
///
/// ```
/// use std::hint::black_box;
/// use std::ptr::NonNull;
///
/// use stubbing::patch::{AliasPatcher, PatchWriter};
///
/// #[inline(never)]
/// extern "C" fn answer() -> u32 {
///     black_box(1)
/// }
///
/// static PATCHER: AliasPatcher = AliasPatcher::new();
///
/// let target = NonNull::new(answer as *mut u8).unwrap();
/// let original = unsafe { std::slice::from_raw_parts(target.as_ptr(), 6) }.to_vec();
/// unsafe { PATCHER.write(target, &[0xB8, 7, 0, 0, 0, 0xC3]).unwrap() }; // mov eax, 7; ret
/// let call = black_box(answer as extern "C" fn() -> u32);
/// assert_eq!(call(), 7);
///
/// // The page now shows up as `memfd:stubbing`; writing again reuses it.
/// unsafe { PATCHER.write(target, &original).unwrap() };
/// assert_eq!(call(), 1);
/// ```
#[derive(Debug)]
pub struct AliasPatcher {
    _private: (),
}

impl AliasPatcher {
    /// Creates a patcher with no aliased pages yet; pages are aliased lazily
    /// on first patch.
    pub const fn new() -> Self {
        Self { _private: () }
    }
}

impl Default for AliasPatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl PatchWriter for AliasPatcher {
    unsafe fn write(&self, target: NonNull<u8>, bytes: &[u8]) -> Result<()> {
        let mut aliases = ALIASES.lock().map_err(|_| MemoryError::PoisonedLock)?;
        let page_size = Host::page_size();
        let (start, len) = os::page_range(target.as_ptr() as usize, bytes.len());

        // Each page is aliased separately, as neighbouring pages can have
        // different protections.
        for page in (start..start + len).step_by(page_size) {
            if aliases.iter().any(|alias| alias.page == page) {
                continue;
            }
            let page_ptr =
                NonNull::new(page as *mut u8).expect("pages of a valid pointer are not null");
            let rw = unsafe { Linux::alias_pages(page_ptr, page_size)? };
            aliases.push(Alias {
                page,
                rw: rw.as_ptr() as usize,
            });
        }

        let writable = |offset: usize| {
            let addr = target.as_ptr() as usize + offset;
            let page = os::align_down(addr, page_size);
            let alias = aliases
                .iter()
                .find(|alias| alias.page == page)
                .expect("every page in range was aliased");
            (alias.rw + (addr - page)) as *mut u8
        };

        unsafe {
            staged_write(target, bytes, writable);
            Host::flush_icache(target, bytes.len());
        }
        Ok(())
    }
}
