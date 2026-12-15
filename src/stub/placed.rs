//! Stubs placed in an executable arena, to run in this process.

use std::ptr::NonNull;

use super::{AsPart, Assembled, Slot, SlotValue};
use crate::arena::CodeArena;
use crate::error::{Error, Result};

/// A stub placed in a [`CodeArena`]. Arenas never free their code, so its
/// parts stay valid for as long as the arena is borrowed.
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
