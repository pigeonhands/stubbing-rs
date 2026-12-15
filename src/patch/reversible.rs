use std::ptr::NonNull;

use super::PatchWriter;
use crate::mem::Result;

/// Bytes to write over live code, together with the bytes they replace, so
/// the patch can be applied and removed any number of times.
///
/// Dropping a `Patch` leaves the code as it is: remove it first to restore
/// the original bytes.
///
/// ```
/// use stubbing::arena::{CodeArena, SealedArena};
/// use stubbing::patch::{DefaultPatcher, Patch};
///
/// static PATCHER: DefaultPatcher = DefaultPatcher::new();
///
/// // mov eax, 1; ret
/// let f = SealedArena::new()
///     .place(None, &mut |_| Ok(vec![0xB8, 1, 0, 0, 0, 0xC3]))
///     .unwrap();
/// let call: extern "C" fn() -> u32 = unsafe { std::mem::transmute(f.as_ptr()) };
///
/// // Patch it to `mov eax, 2`.
/// let mut patch = unsafe { Patch::new(&PATCHER, f, vec![0xB8, 2, 0, 0, 0]) };
/// unsafe { patch.apply().unwrap() };
/// assert_eq!(call(), 2);
/// unsafe { patch.remove().unwrap() };
/// assert_eq!(call(), 1);
/// ```
#[derive(Debug)]
pub struct Patch<'a> {
    patcher: &'a dyn PatchWriter,
    target: NonNull<u8>,
    bytes: Vec<u8>,
    original: Vec<u8>,
    applied: bool,
}

// The target is an address in this process, only written through the
// unsafe `apply` / `remove`, and patchers are `Sync`.
unsafe impl Send for Patch<'_> {}
unsafe impl Sync for Patch<'_> {}

impl<'a> Patch<'a> {
    /// A patch writing `bytes` over `target` with `patcher`, reading the
    /// bytes it will replace from `target` now. It starts unapplied.
    ///
    /// # Safety
    /// `target..target + bytes.len()` must be readable.
    pub unsafe fn new(patcher: &'a dyn PatchWriter, target: NonNull<u8>, bytes: Vec<u8>) -> Self {
        let original = unsafe { std::slice::from_raw_parts(target.as_ptr(), bytes.len()) }.to_vec();
        Self::with_original(patcher, target, bytes, original)
    }

    /// A patch writing `bytes` over `target`, with `original` the bytes it
    /// replaces (read beforehand). It starts unapplied.
    ///
    /// # Panics
    /// If `bytes` and `original` differ in length.
    pub fn with_original(
        patcher: &'a dyn PatchWriter,
        target: NonNull<u8>,
        bytes: Vec<u8>,
        original: Vec<u8>,
    ) -> Self {
        assert_eq!(
            bytes.len(),
            original.len(),
            "a patch replaces as many bytes as it writes"
        );
        Self {
            patcher,
            target,
            bytes,
            original,
            applied: false,
        }
    }

    /// The patched address.
    pub fn target(&self) -> NonNull<u8> {
        self.target
    }

    /// The bytes written when applied.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The bytes restored when removed.
    pub fn original(&self) -> &[u8] {
        &self.original
    }

    /// Whether the patch is currently written over the target.
    pub fn is_applied(&self) -> bool {
        self.applied
    }

    /// Write the patch over the target. Does nothing if it is applied.
    ///
    /// # Safety
    /// As for [`PatchWriter::write`], and the target must still hold the
    /// original bytes.
    pub unsafe fn apply(&mut self) -> Result<()> {
        if !self.applied {
            unsafe { self.patcher.write(self.target, &self.bytes)? };
            self.applied = true;
        }
        Ok(())
    }

    /// Write the original bytes back. Does nothing if it isn't applied.
    ///
    /// # Safety
    /// As for [`PatchWriter::write`], and nothing else may have changed the
    /// patched bytes since the patch was applied.
    pub unsafe fn remove(&mut self) -> Result<()> {
        if self.applied {
            unsafe { self.patcher.write(self.target, &self.original)? };
            self.applied = false;
        }
        Ok(())
    }
}
