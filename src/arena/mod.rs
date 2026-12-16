//! Arenas hold generated code in executable memory. Placing code in an
//! arena must never change the protection of code that may already be
//! running.
//!
//! ```
//! use stubbing::arena::{self, DualMappedArena};
//!
//! static ARENA: DualMappedArena = DualMappedArena::new();
//!
//! // `assemble` gets the address the code will run at; it may be called
//! // again with another address if the code doesn't fit there.
//! let code = arena::place(&ARENA, None, |_at| -> stubbing::Result<Vec<u8>> {
//!     Ok(vec![0xB8, 42, 0, 0, 0, 0xC3]) // mov eax, 42; ret
//! })
//! .unwrap();
//! # #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] {
//! let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(code.as_ptr()) };
//! assert_eq!(f(), 42);
//! # }
//! ```

use std::fmt::Debug;
use std::ptr::NonNull;

use crate::error::{Error, Result};
use crate::mem::MemoryError;

pub(crate) mod dual;
mod sealed;

pub use dual::DualMappedArena;
pub use sealed::SealedArena;

/// The arena to use when there's no reason to pick another: a
/// [`DualMappedArena`], which packs many pieces of code into shared chunks.
///
/// Arenas never free their code, so keep one in a `static` (its
/// constructor is `const`) and share it.
///
/// ```
/// use stubbing::arena::{CodeArena, DefaultArena};
///
/// static ARENA: DefaultArena = DefaultArena::new();
///
/// let ret = ARENA.place(None, &mut |_| Ok(vec![0xC3])).unwrap(); // ret
/// # #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] {
/// let f: extern "C" fn() = unsafe { std::mem::transmute(ret.as_ptr()) };
/// f();
/// # }
/// ```
pub type DefaultArena = DualMappedArena;

/// Assembles code to run at the given address: the callback
/// [`CodeArena::place`] takes.
///
/// ```
/// use stubbing::arena::{Assemble, CodeArena, SealedArena};
///
/// // A `jmp rel32` to `target`, which depends on where it is placed.
/// let target: usize = 0x1000;
/// let mut jmp_to_target = |at: usize| {
///     let rel = (target as isize).wrapping_sub(at as isize + 5) as i32;
///     let mut code = vec![0xE9];
///     code.extend_from_slice(&rel.to_le_bytes());
///     Ok(code)
/// };
/// let assemble: &mut Assemble = &mut jmp_to_target;
/// let at = SealedArena::new().place(None, assemble).unwrap();
/// assert_eq!(unsafe { at.as_ptr().read() }, 0xE9);
/// ```
pub type Assemble<'a> = dyn FnMut(usize) -> Result<Vec<u8>> + 'a;

/// A place to put generated code without ever making running code
/// non-executable.
///
/// [`DualMappedArena`] and [`SealedArena`] implement it; anything that
/// hands out executable memory can, for example to wrap another arena:
///
/// ```
/// use std::ptr::NonNull;
/// use std::sync::atomic::{AtomicUsize, Ordering};
///
/// use stubbing::arena::{Assemble, CodeArena, DefaultArena};
///
/// /// Counts the bytes placed in an inner arena.
/// #[derive(Debug, Default)]
/// struct Counting {
///     inner: DefaultArena,
///     bytes: AtomicUsize,
/// }
///
/// impl CodeArena for Counting {
///     fn place(&self, near: Option<usize>, assemble: &mut Assemble) -> stubbing::Result<NonNull<u8>> {
///         self.inner.place(near, &mut |at| {
///             let code = assemble(at)?;
///             self.bytes.fetch_add(code.len(), Ordering::Relaxed);
///             Ok(code)
///         })
///     }
///
///     unsafe fn write_at(&self, at: usize, bytes: &[u8]) -> stubbing::Result<()> {
///         unsafe { self.inner.write_at(at, bytes) }
///     }
/// }
///
/// let arena = Counting::default();
/// arena.place(None, &mut |_| Ok(vec![0xB8, 1, 0, 0, 0, 0xC3])).unwrap();
/// assert_eq!(arena.bytes.load(Ordering::Relaxed), 6);
/// ```
pub trait CodeArena: Debug + Send + Sync {
    /// Place code in the arena, preferably within near-branch range of
    /// `near` (see [`os::in_near_range`](crate::os::in_near_range)), and
    /// return the address it was placed at.
    ///
    /// Generated code depends on the address it runs at, so `assemble` is
    /// given the address its code will be placed at. If the code doesn't fit
    /// there, `assemble` is called again with a new address.
    ///
    /// To return an error of your own type from `assemble`, use [`place`].
    fn place(&self, near: Option<usize>, assemble: &mut Assemble) -> Result<NonNull<u8>>;

    /// Overwrite `bytes` of already-placed code at executable address `at`,
    /// through whatever writable view of it the arena keeps. The default
    /// returns an error; arenas that support it (the built-in ones do)
    /// override it.
    ///
    /// # Safety
    /// `at..at + bytes.len()` must lie within a single region this arena
    /// placed, and `bytes` must keep it valid for whatever runs or reads it.
    unsafe fn write_at(&self, at: usize, bytes: &[u8]) -> Result<()> {
        let _ = bytes;
        Err(MemoryError::BadAdress(at as *const _).into())
    }
}

/// [`CodeArena::place`] with an `assemble` that returns the caller's own
/// error type, which is handed back unchanged if it fails.
///
/// The error type only needs `From<stubbing::Error>`, for failures of the
/// arena itself.
///
/// ```
/// use stubbing::arena::{self, DefaultArena};
///
/// #[derive(Debug)]
/// enum MyError {
///     TooFar(usize),
///     Stubbing(stubbing::Error),
/// }
/// impl From<stubbing::Error> for MyError {
///     fn from(err: stubbing::Error) -> Self {
///         MyError::Stubbing(err)
///     }
/// }
///
/// static ARENA: DefaultArena = DefaultArena::new();
///
/// // Code that can only run at address 0x1000.
/// let result = arena::place(&ARENA, None, |at| match at {
///     0x1000 => Ok(vec![0xC3]),
///     _ => Err(MyError::TooFar(at)),
/// });
/// assert!(matches!(result, Err(MyError::TooFar(_))));
/// ```
pub fn place<E, F>(
    arena: &(impl CodeArena + ?Sized),
    near: Option<usize>,
    mut assemble: F,
) -> std::result::Result<NonNull<u8>, E>
where
    E: From<Error>,
    F: FnMut(usize) -> std::result::Result<Vec<u8>, E>,
{
    let mut failed = None;
    let placed = arena.place(near, &mut |at| {
        assemble(at).map_err(|err| {
            failed = Some(err);
            Error::Assemble
        })
    });
    placed.map_err(|err| failed.take().unwrap_or_else(|| err.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::Protection;
    use crate::os::{self, Host, Os};

    // mov eax, 42; ret
    const RETURN_42: &[u8] = &[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3];

    /// Place `RETURN_42`, check it runs, and return where it was placed.
    fn place_and_call(arena: &dyn CodeArena) -> usize {
        let code = arena.place(None, &mut |_| Ok(RETURN_42.to_vec())).unwrap();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(code.as_ptr()) };
            assert_eq!(f(), 42);
        }
        code.as_ptr() as usize
    }

    /// Place `RETURN_42` padded to `len` bytes. Returns every address
    /// `assemble` was given, and where the code was placed.
    fn place_padded(arena: &dyn CodeArena, len: usize) -> (Vec<usize>, usize) {
        let mut offered = Vec::new();
        let placed = arena
            .place(None, &mut |at| {
                offered.push(at);
                let mut code = RETURN_42.to_vec();
                code.resize(len, 0x90);
                Ok(code)
            })
            .unwrap();
        (offered, placed.as_ptr() as usize)
    }

    fn protection_at(addr: usize) -> Protection {
        Host::query_protection(NonNull::new(addr as *mut u8).unwrap()).unwrap()
    }

    fn assert_places_near(arena: &dyn CodeArena) {
        let near = assert_places_near as fn(&dyn CodeArena) as usize;
        let placed = arena
            .place(Some(near), &mut |_| Ok(RETURN_42.to_vec()))
            .unwrap();
        assert!(os::in_near_range(near, placed.as_ptr() as usize));
    }

    #[test]
    fn dual_mapped_shares_chunks() {
        let arena = DualMappedArena::new();
        let first = place_and_call(&arena);
        let second = place_and_call(&arena);
        assert_eq!(second, first + RETURN_42.len());
    }

    #[test]
    fn dual_mapped_is_never_writable() {
        let arena = DualMappedArena::new();
        assert_eq!(
            protection_at(place_and_call(&arena)),
            Protection::ReadExecute
        );
    }

    #[test]
    fn dual_mapped_retries_when_full() {
        let arena = DualMappedArena::new();
        let first = place_and_call(&arena);

        let (offered, placed) = place_padded(&arena, dual::CHUNK_SIZE + 1);
        assert_eq!(offered.len(), 2, "should retry in a new chunk");
        assert_eq!(offered[0], first + RETURN_42.len());
        assert_eq!(offered[1], placed);
    }

    #[test]
    fn sealed_uses_fresh_executable_pages() {
        let arena = SealedArena::new();
        let first = place_and_call(&arena);
        let second = place_and_call(&arena);
        let page_size = Host::page_size();
        assert_ne!(
            os::align_down(first, page_size),
            os::align_down(second, page_size)
        );
        assert_eq!(protection_at(first), Protection::ReadExecute);
    }

    #[test]
    fn sealed_retries_with_more_pages() {
        let arena = SealedArena::new();
        let (offered, placed) = place_padded(&arena, Host::page_size() + 1);
        assert_eq!(offered.len(), 2, "should retry with more pages");
        assert_eq!(offered[1], placed);
    }

    #[test]
    fn arenas_place_near() {
        assert_places_near(&DualMappedArena::new());
        assert_places_near(&SealedArena::new());
    }

    #[test]
    fn write_at_rewrites_placed_code() {
        for arena in [
            &DualMappedArena::new() as &dyn CodeArena,
            &SealedArena::new(),
        ] {
            let at = place_and_call(arena);
            unsafe { arena.write_at(at + 1, &[7]).unwrap() };
            assert_eq!(unsafe { *((at + 1) as *const u8) }, 7);
        }
    }

    #[derive(Debug, PartialEq)]
    enum MyError {
        Mine,
        Stubbing,
    }

    impl From<Error> for MyError {
        fn from(_: Error) -> Self {
            Self::Stubbing
        }
    }

    #[test]
    fn typed_place_returns_callers_error() {
        for arena in [
            &DualMappedArena::new() as &dyn CodeArena,
            &SealedArena::new(),
        ] {
            let result = place(arena, None, |_| Err::<Vec<u8>, _>(MyError::Mine));
            assert_eq!(result.unwrap_err(), MyError::Mine);
        }
    }

    #[test]
    fn dyn_place_returns_assemble_error() {
        let arena = SealedArena::new();
        let result = arena.place(None, &mut |_| Err(MemoryError::NoPageSize.into()));
        assert!(matches!(
            result,
            Err(Error::Memory(MemoryError::NoPageSize))
        ));
    }
}
