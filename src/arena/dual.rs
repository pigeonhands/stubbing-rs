use std::ptr::NonNull;
use std::sync::Mutex;

use super::{Assemble, CodeArena};
use crate::error::Result;
use crate::mem::MemoryError;
use crate::os::{self, DualMapping, Host, Os};

pub(crate) const CHUNK_SIZE: usize = 64 * 1024;

#[derive(Debug)]
struct Chunk {
    map: DualMapping,
    used: usize,
}

impl Chunk {
    /// Executable address of the next free byte.
    fn cursor(&self) -> usize {
        self.map.rx.as_ptr() as usize + self.used
    }

    /// Bytes left after the cursor.
    fn free(&self) -> usize {
        self.map.len - self.used
    }

    /// Copy `code` to the cursor, returning its executable address, or
    /// `None` if it doesn't fit.
    fn push(&mut self, code: &[u8]) -> Option<NonNull<u8>> {
        if self.used + code.len() > self.map.len {
            return None;
        }
        unsafe {
            let rw = self.map.rw.add(self.used);
            let rx = self.map.rx.add(self.used);
            std::ptr::copy_nonoverlapping(code.as_ptr(), rw.as_ptr(), code.len());
            Host::flush_icache(rx, code.len());
            self.used += code.len();
            Some(rx)
        }
    }
}

/// Maps each chunk twice: code is written through a read/write view and run
/// from a separate read/execute view of the same memory. Executable memory
/// never changes protection, so chunks are shared between hooks.
///
/// Chunks are 64KB (or as big as the code needs) and mapped on first use;
/// code placed one after another is packed together.
///
/// ```
/// use stubbing::arena::{CodeArena, DualMappedArena};
/// use stubbing::mem::Protection;
/// use stubbing::os::{Host, Os};
///
/// static ARENA: DualMappedArena = DualMappedArena::new();
///
/// let first = ARENA.place(None, &mut |_| Ok(vec![0xB8, 1, 0, 0, 0, 0xC3])).unwrap();
/// let second = ARENA.place(None, &mut |_| Ok(vec![0xC3])).unwrap();
/// assert_eq!(second.as_ptr() as usize, first.as_ptr() as usize + 6); // same chunk
/// assert_eq!(Host::query_protection(first).unwrap(), Protection::ReadExecute);
///
/// // Change `mov eax, 1` to `mov eax, 2` through the writable view.
/// unsafe { ARENA.write_at(first.as_ptr() as usize + 1, &[2]).unwrap() };
/// # #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] {
/// let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(first.as_ptr()) };
/// assert_eq!(f(), 2);
/// # }
/// ```
#[derive(Debug)]
pub struct DualMappedArena {
    chunks: Mutex<Vec<Chunk>>,
}

// Chunks are raw memory, only accessed under the mutex.
unsafe impl Send for DualMappedArena {}
unsafe impl Sync for DualMappedArena {}

impl DualMappedArena {
    /// Creates an empty arena; chunks are mapped lazily on first use.
    pub const fn new() -> Self {
        Self {
            chunks: Mutex::new(Vec::new()),
        }
    }
}

impl Default for DualMappedArena {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeArena for DualMappedArena {
    fn place(&self, near: Option<usize>, assemble: &mut Assemble) -> Result<NonNull<u8>> {
        let mut chunks = self.chunks.lock().map_err(|_| MemoryError::PoisonedLock)?;

        let usable = |chunk: &Chunk, needed: usize| {
            chunk.free() >= needed
                && near.is_none_or(|near| os::in_near_range(near, chunk.cursor()))
        };

        // Try the usable chunks newest first (older ones are usually full),
        // only mapping a new chunk once none of them can take the code.
        // Candidates are `chunks[..untried]`.
        let mut untried = chunks.len();
        let mut needed = 1;

        loop {
            let index = match chunks[..untried]
                .iter()
                .rposition(|chunk| usable(chunk, needed))
            {
                Some(index) => {
                    untried = index;
                    index
                }
                None => {
                    let size = os::align_up(needed.max(CHUNK_SIZE), CHUNK_SIZE);
                    let map = unsafe { Host::dual_map(size, near)? };
                    chunks.push(Chunk { map, used: 0 });
                    // Should the code grow at its new address, the next
                    // attempt maps another, bigger chunk.
                    untried = 0;
                    chunks.len() - 1
                }
            };

            let code = assemble(chunks[index].cursor())?;
            if let Some(placed) = chunks[index].push(&code) {
                return Ok(placed);
            }

            // Too big for this chunk; try one with enough room.
            needed = code.len();
        }
    }

    unsafe fn write_at(&self, at: usize, bytes: &[u8]) -> Result<()> {
        let chunks = self.chunks.lock().map_err(|_| MemoryError::PoisonedLock)?;
        for chunk in chunks.iter() {
            let base = chunk.map.rx.as_ptr() as usize;
            if at >= base && at + bytes.len() <= base + chunk.used {
                let offset = at - base;
                // Write through the read/write alias of the same physical
                // memory, then flush the executable alias.
                unsafe {
                    let rw = chunk.map.rw.add(offset);
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), rw.as_ptr(), bytes.len());
                    Host::flush_icache(chunk.map.rx.add(offset), bytes.len());
                }
                return Ok(());
            }
        }
        Err(MemoryError::BadAdress(at as *const _).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk_count(arena: &DualMappedArena) -> usize {
        arena.chunks.lock().unwrap().len()
    }

    #[test]
    fn small_code_still_fits_a_chunk_after_a_large_one_did_not() {
        let arena = DualMappedArena::new();
        // Leave only a few bytes in the first chunk.
        arena
            .place(None, &mut |_| Ok(vec![0xCC; CHUNK_SIZE - 4]))
            .unwrap();
        // Doesn't fit the first chunk, so a second one is mapped...
        arena.place(None, &mut |_| Ok(vec![0xCC; 16])).unwrap();
        assert_eq!(chunk_count(&arena), 2);
        // ...and later code goes there rather than into a new chunk each time.
        for _ in 0..100 {
            arena.place(None, &mut |_| Ok(vec![0xCC; 16])).unwrap();
        }
        assert_eq!(chunk_count(&arena), 2);
        // Code small enough for the old chunk's tail still finds the newest
        // chunk first, keeping older chunks' leftovers for later.
        let tail = arena.place(None, &mut |_| Ok(vec![0xC3; 4])).unwrap();
        let chunks = arena.chunks.lock().unwrap();
        assert_eq!(tail.as_ptr() as usize + 4, chunks[1].cursor());
    }

    #[test]
    fn an_older_chunk_with_room_is_used_before_mapping_a_new_one() {
        let arena = DualMappedArena::new();
        arena
            .place(None, &mut |_| Ok(vec![0xCC; CHUNK_SIZE - 64]))
            .unwrap();
        // Too big for the first chunk's 64 bytes: goes to a second chunk.
        arena
            .place(None, &mut |_| Ok(vec![0xCC; CHUNK_SIZE - 8]))
            .unwrap();
        // Too big for the second chunk's 8 bytes, fits the first chunk.
        let placed = arena.place(None, &mut |_| Ok(vec![0xC3; 32])).unwrap();
        assert_eq!(chunk_count(&arena), 2);
        let chunks = arena.chunks.lock().unwrap();
        assert_eq!(placed.as_ptr() as usize + 32, chunks[0].cursor());
    }
}
