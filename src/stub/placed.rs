//! Stubs placed in an executable arena, to run in this process.

use std::ptr::NonNull;

use super::{AsPart, Assembled, Slot, SlotValue};
use crate::arena::CodeArena;
use crate::error::{Error, Result};

/// A stub placed in a [`CodeArena`]. Arenas never free their code, so its
/// parts stay valid for as long as the arena is borrowed.
///
/// Returned by [`Stub::place`](super::Stub::place). Call its code parts
/// through [`entry_fn`](Placed::entry_fn) / [`fn_at`](Placed::fn_at), and
/// change its data slots while it is live with [`write`](Placed::write).
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::HostArch;
/// use stubbing::arena::DefaultArena;
/// use stubbing::stub::{Placed, Stub};
/// use stubbing::x86::asm::*;
///
/// static ARENA: DefaultArena = DefaultArena::new();
///
/// let mut stub = Stub::<HostArch>::new();
/// let get = stub.code_part();
/// let double = stub.code_part();
/// let value = stub.data(1_u32);
/// stub.define(get, move |a, l| {
///     a.mov(eax, dword_ptr(l.mem(value)))?;
///     a.ret()?;
///     Ok(())
/// });
/// stub.define(double, move |a, l| {
///     a.mov(eax, dword_ptr(l.mem(value)))?;
///     a.add(eax, eax)?;
///     a.ret()?;
///     Ok(())
/// });
///
/// let placed: Placed = stub.place(&ARENA)?;
/// let get_fn: extern "C" fn() -> u32 = unsafe { placed.entry_fn() };
/// let double_fn: extern "C" fn() -> u32 = unsafe { placed.fn_at(double) };
/// assert_eq!((get_fn(), double_fn()), (1, 2));
/// assert_eq!(placed.bytes(value), 1_u32.to_le_bytes());
///
/// // Arena code isn't writable: data slots are written through the arena.
/// unsafe { placed.write(value, 5)? };
/// assert_eq!((get_fn(), double_fn()), (5, 10));
/// assert_eq!(placed.addr(get), placed.as_ptr().as_ptr() as usize);
/// assert_eq!(placed.addr(double) - placed.addr(get), placed.assembled().offset(double));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Placed<'a> {
    arena: &'a dyn CodeArena,
    at: NonNull<u8>,
    assembled: Assembled,
    pointer_size: usize,
}

impl<'a> Placed<'a> {
    /// The start of the stub.
    pub fn as_ptr(&self) -> NonNull<u8> {
        self.at
    }

    /// The address of `part`.
    pub fn addr(&self, part: impl AsPart) -> usize {
        self.at.as_ptr() as usize + self.assembled.offset(part)
    }

    /// The placed bytes of `part`, read from executable memory.
    pub fn bytes(&self, part: impl AsPart) -> &'a [u8] {
        let range = self.assembled.range(part);
        unsafe { std::slice::from_raw_parts(self.at.as_ptr().add(range.start), range.len()) }
    }

    /// The stub as it was assembled for its address.
    pub fn assembled(&self) -> &Assembled {
        &self.assembled
    }

    /// The arena the stub lives in.
    pub fn arena(&self) -> &'a dyn CodeArena {
        self.arena
    }

    /// Overwrite a data slot through the arena (see
    /// [`CodeArena::write_at`]).
    ///
    /// # Safety
    /// Code reading the slot must be fine with seeing the new value, or a
    /// torn mix of old and new if it runs concurrently.
    pub unsafe fn write<T: SlotValue>(&self, slot: Slot<T>, value: T) -> Result<()> {
        let bytes = value.to_bytes(self.pointer_size)?;
        let width = self.assembled.part(slot).len();
        if bytes.len() != width {
            return Err(Error::SlotOverflow {
                value: u64::from_le_bytes(pad8(&bytes)),
                width,
            });
        }
        unsafe { self.arena.write_at(self.addr(slot), &bytes) }
    }

    /// The first part as a function pointer of type `F`.
    ///
    /// # Safety
    /// `F` must be a function pointer type matching the code of the first
    /// part.
    pub unsafe fn entry_fn<F: Copy>(&self) -> F {
        unsafe { self.fn_at(super::Part(0)) }
    }

    /// `part` as a function pointer of type `F`.
    ///
    /// # Safety
    /// `F` must be a function pointer type matching the code of `part`.
    pub unsafe fn fn_at<F: Copy>(&self, part: impl AsPart) -> F {
        assert_eq!(
            size_of::<F>(),
            size_of::<usize>(),
            "F must be a function pointer"
        );
        let addr = self.addr(part);
        unsafe { std::mem::transmute_copy(&addr) }
    }
}

fn pad8(bytes: &[u8]) -> [u8; 8] {
    let mut out = [0; 8];
    let len = bytes.len().min(8);
    out[..len].copy_from_slice(&bytes[..len]);
    out
}

#[cfg(all(feature = "x86", any(target_arch = "x86", target_arch = "x86_64")))]
impl<'f, E: From<Error>> super::Stub<'f, crate::arch::HostArch, E> {
    /// Assemble the stub into `arena`, near the address given to
    /// [`near`](super::Stub::near) if possible, re-assembling it whenever the
    /// arena offers a different address.
    ///
    /// Only for the host's instruction set, as the code runs in this
    /// process; use [`assemble`](super::Stub::assemble) for any other.
    ///
    /// ```
    /// # fn main() -> stubbing::Result<()> {
    /// use stubbing::arch::HostArch;
    /// use stubbing::arena::SealedArena;
    /// use stubbing::stub::Stub;
    /// use stubbing::x86::asm::*;
    ///
    /// let arena = SealedArena::new();
    /// let placed = Stub::<HostArch>::new()
    ///     .code(|a, _| {
    ///         a.mov(eax, 42)?;
    ///         a.ret()?;
    ///         Ok(())
    ///     })
    ///     .place(&arena)?;
    /// let f: extern "C" fn() -> u32 = unsafe { placed.entry_fn() };
    /// assert_eq!(f(), 42);
    /// # Ok(())
    /// # }
    /// ```
    pub fn place<'a>(&self, arena: &'a dyn CodeArena) -> std::result::Result<Placed<'a>, E> {
        use crate::arch::Arch;

        let near = self.near.map(|near| near as usize);
        let mut last = None;
        let at = crate::arena::place::<E, _>(arena, near, |at| {
            let assembled = self.assemble(at as u64)?;
            let bytes = assembled.bytes().to_vec();
            last = Some(assembled);
            Ok(bytes)
        })?;
        let assembled = last.expect("place assembles the code it places");
        Ok(Placed {
            arena,
            at,
            assembled,
            pointer_size: crate::arch::HostArch::POINTER_SIZE,
        })
    }
}
