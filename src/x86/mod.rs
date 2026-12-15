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
pub use iced_x86 as iced;

/// The code assembler: `CodeAssembler`, registers (`rax`, `eax`, …) and
/// memory operand helpers (`qword_ptr`, …). Glob-import it.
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
