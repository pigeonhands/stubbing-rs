use super::Arch;
use super::REL32_REACH;

/// 32-bit x86.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct X86;

/// 64-bit x86 (AMD64).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct X86_64;

impl Arch for X86 {
    const NAME: &'static str = "x86";
    const BITNESS: u32 = 32;

    /// rel32 offsets wrap around the 32-bit address space, reaching all of it.
    fn in_near_range(_from: u64, _to: u64) -> bool {
        true
    }
}

impl Arch for X86_64 {
    const NAME: &'static str = "x86_64";
    const BITNESS: u32 = 64;

    fn in_near_range(from: u64, to: u64) -> bool {
        from.abs_diff(to) < REL32_REACH as u64
    }
}
