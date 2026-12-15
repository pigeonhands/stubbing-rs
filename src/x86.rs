//! The x86 assembler and decoder, re-exported so dependents never need their
//! own `iced-x86` dependency (and can't end up with a mismatched version).
//!
//! ```
//! use stubbing::x86::asm::*;
//! let mut a = CodeAssembler::new(64).unwrap();
//! a.mov(eax, 42).unwrap();
//! a.ret().unwrap();
//! assert_eq!(a.assemble(0).unwrap(), [0xB8, 42, 0, 0, 0, 0xC3]);
//! ```

/// The whole `iced-x86` crate: `Decoder`, `Instruction`, `Code`, `Register`,
/// `BlockEncoder`, … (and `IntelFormatter` with the `x86-format` feature).
pub use iced_x86 as iced;

/// The code assembler: `CodeAssembler`, registers (`rax`, `eax`, …) and
/// memory operand helpers (`qword_ptr`, …). Glob-import it.
pub mod asm {
    pub use iced_x86::code_asm::*;
}
