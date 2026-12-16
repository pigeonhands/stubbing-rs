//! x86 and x86_64: the re-exported assembler and decoder, plus generic code
//! placement helpers that work for either instruction set on any host.
//!
//! - [`emit`]: instruction sequences, such as jumping through a pointer with
//!   every register preserved.
//! - [`jump`]: the shortest jump from one address to another.
//! - [`relocate`]: move instructions to a new address.
//!
//! The assembler and decoder are re-exported so dependents never need their
//! own `iced-x86` dependency (and can't end up with a mismatched version).
//!
//! ```
//! use stubbing::x86::asm::*;
//! let mut a = CodeAssembler::new(64).unwrap();
//! a.mov(eax, 42).unwrap();
//! a.ret().unwrap();
//! assert_eq!(a.assemble(0).unwrap(), [0xB8, 42, 0, 0, 0, 0xC3]);
//! ```

pub mod emit;
pub mod jump;
pub mod relocate;

use iced_x86::code_asm::{CodeAssembler, CodeLabel};

use crate::arch::{X86, X86_64};
use crate::stub::Backend;

/// The whole `iced-x86` crate: `Decoder`, `Instruction`, `Code`, `Register`,
/// `BlockEncoder`, … (and `IntelFormatter` with the `x86-format` feature).
///
/// ```
/// use stubbing::x86::iced::{Code, Decoder, DecoderOptions};
///
/// let code = [0x48, 0x89, 0xE5, 0xC3]; // mov rbp, rsp; ret
/// let codes: Vec<Code> = Decoder::with_ip(64, &code, 0x1000, DecoderOptions::NONE)
///     .into_iter()
///     .map(|instr| instr.code())
///     .collect();
/// assert_eq!(codes, [Code::Mov_rm64_r64, Code::Retnq]);
/// ```
pub use iced_x86 as iced;

/// The code assembler: `CodeAssembler`, registers (`rax`, `eax`, …) and
/// memory operand helpers (`qword_ptr`, …). Glob-import it.
///
/// It is what [`Stub`](crate::stub::Stub) part closures for
/// [`X86`] and [`X86_64`] are given.
///
/// ```
/// use stubbing::x86::asm::*;
///
/// let mut a = CodeAssembler::new(64).unwrap();
/// let mut skip = a.create_label();
/// a.xor(eax, eax).unwrap();
/// a.jmp(skip).unwrap();
/// a.int3().unwrap();
/// a.set_label(&mut skip).unwrap();
/// a.ret().unwrap();
/// assert_eq!(a.assemble(0x1000).unwrap(), [0x31, 0xC0, 0xEB, 0x01, 0xCC, 0xC3]);
/// ```
pub mod asm {
    pub use iced_x86::code_asm::*;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::X86 {}
    impl Sealed for super::X86_64 {}
}

/// [`X86`] or [`X86_64`]: the instruction sets the helpers in this module
/// generate code for.
///
/// Sealed: it only exists to make the helpers generic over the two.
///
/// ```
/// use stubbing::arch::{X86, X86_64};
/// use stubbing::x86::X86Family;
///
/// /// Bytes a hook must overwrite to fit any jump, and how many it may read.
/// fn patch_budget<A: X86Family>() -> (usize, usize) {
///     (A::MAX_JUMP_LEN, A::MAX_JUMP_LEN + A::MAX_INSTRUCTION_LEN)
/// }
/// assert_eq!(patch_budget::<X86>(), (5, 20));
/// assert_eq!(patch_budget::<X86_64>(), (14, 29));
/// ```
pub trait X86Family:
    Backend<Assembler = CodeAssembler, Label = CodeLabel> + sealed::Sealed
{
    /// The longest jump [`jump::jump`] produces.
    const MAX_JUMP_LEN: usize;
    /// The longest x86 instruction, in bytes.
    const MAX_INSTRUCTION_LEN: usize = 15;
}

impl X86Family for X86 {
    /// rel32 reaches the whole 32-bit address space, so a jump is always
    /// `jmp rel32`.
    const MAX_JUMP_LEN: usize = 5;
}

impl X86Family for X86_64 {
    /// `jmp [rip+0]` followed by the 8 byte destination, used when the
    /// destination is out of rel32 range.
    const MAX_JUMP_LEN: usize = 6 + 8;
}
