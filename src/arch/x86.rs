use super::Arch;
use super::REL32_REACH;

/// 32-bit x86.
///
/// rel32 branches wrap around its 4GB address space, so everything is in
/// near range; data is read at absolute addresses, as there is no
/// EIP-relative addressing.
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::X86;
/// use stubbing::stub::Stub;
/// use stubbing::x86::asm::*;
///
/// let out = Stub::<X86>::new()
///     .code(|a, _| {
///         a.push(ebp)?; // 32-bit registers only
///         a.pop(ebp)?;
///         a.ret()?;
///         Ok(())
///     })
///     .assemble(0x40_1000)?;
/// assert_eq!(out.bytes(), [0x55, 0x5D, 0xC3]);
/// # Ok(())
/// # }
/// ```
#[cfg_attr(feature = "reflect", derive(facet::Facet))]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct X86;

/// 64-bit x86 (AMD64).
///
/// rel32 branches and RIP-relative operands reach ±2GB; further targets
/// need an absolute form, as [`jump`](crate::x86::jump::jump) picks.
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::X86_64;
/// use stubbing::stub::Stub;
/// use stubbing::x86::asm::*;
///
/// let out = Stub::<X86_64>::new()
///     .code(|a, _| {
///         a.mov(rax, 0x1122_3344_5566_7788_u64)?;
///         a.ret()?;
///         Ok(())
///     })
///     .assemble(0x1_4000_1000)?;
/// assert_eq!(out.bytes()[..2], [0x48, 0xB8]); // mov rax, imm64
/// # Ok(())
/// # }
/// ```
#[cfg_attr(feature = "reflect", derive(facet::Facet))]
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
