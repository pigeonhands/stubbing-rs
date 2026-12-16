//! Instruction sequences for x86 and x86_64, emitted into a
//! [`CodeAssembler`].
//!
//! Each works for either instruction set and any address, so they suit
//! code that reaches far away pointers, such as a hook's trampoline.
//!
//! ```
//! # fn main() -> stubbing::Result<()> {
//! use stubbing::arch::X86_64;
//! use stubbing::stub::Stub;
//! use stubbing::x86::emit;
//!
//! // Jump through a pointer more than 2GB away from the stub.
//! let pointer_at = 0x7F00_0000_0000;
//! let out = Stub::<X86_64>::new()
//!     .code(move |a, _| Ok(emit::jmp_to_pointer_at::<X86_64>(a, pointer_at)?))
//!     .assemble(0x1000)?;
//! assert_eq!(out.bytes()[0], 0x50); // push rax
//! # Ok(())
//! # }
//! ```

use iced_x86::IcedError;
use iced_x86::code_asm::*;

use super::X86Family;

/// Jump to the pointer stored at `address`, with every register, flag and
/// the stack as they were.
///
/// On x86_64, where `address` may be out of reach of a RIP-relative operand:
/// ```text
/// push rax              ; save rax, making room for the destination
/// mov rax, address
/// mov rax, [rax]        ; the destination
/// xchg [rsp], rax       ; restore rax, leaving the destination on the stack
/// ret                   ; pop it and jump there
/// ```
/// On x86: `jmp [address]`.
///
/// The x86_64 sequence returns to an address that was never called, so it
/// faults under a hardware shadow stack (CET).
///
/// ```
/// use stubbing::arch::{X86, X86_64};
/// use stubbing::x86::asm::*;
/// use stubbing::x86::emit::jmp_to_pointer_at;
///
/// let mut a = CodeAssembler::new(32).unwrap();
/// jmp_to_pointer_at::<X86>(&mut a, 0x1234_5678).unwrap();
/// assert_eq!(a.assemble(0).unwrap(), [0xFF, 0x25, 0x78, 0x56, 0x34, 0x12]);
///
/// let mut a = CodeAssembler::new(64).unwrap();
/// jmp_to_pointer_at::<X86_64>(&mut a, 0x7F00_0000_0000).unwrap();
/// let code = a.assemble(0).unwrap();
/// assert_eq!((code[0], code[code.len() - 1]), (0x50, 0xC3)); // push rax ... ret
/// ```
pub fn jmp_to_pointer_at<A: X86Family>(
    a: &mut CodeAssembler,
    address: u64,
) -> Result<(), IcedError> {
    if A::BITNESS == 32 {
        return a.jmp(dword_ptr(address));
    }
    a.push(rax)?;
    a.mov(rax, address)?;
    a.mov(rax, qword_ptr(rax))?;
    a.xchg(qword_ptr(rsp), rax)?;
    a.ret()
}

/// Call the pointer stored at `address`. The callee sees the normal stack
/// layout and returns to whatever is emitted next, which must be something.
///
/// On x86_64 this goes through [`jmp_to_pointer_at`], so it shares its
/// shadow stack (CET) limitation.
///
/// On x86_64 this calls a thunk that jumps through the pointer (see
/// [`jmp_to_pointer_at`]), then skips over the thunk:
/// ```text
///         call thunk
///         jmp after
/// thunk:  (jmp_to_pointer_at address)
/// after:
/// ```
/// On x86: `call [address]`.
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::HostArch;
/// use stubbing::arena::DefaultArena;
/// use stubbing::stub::{Ptr, Stub};
/// use stubbing::x86::asm::*;
/// use stubbing::x86::emit::call_pointer_at;
///
/// extern "C" fn forty_one() -> u32 {
///     41
/// }
///
/// static ARENA: DefaultArena = DefaultArena::new();
///
/// // Call the function pointer in a slot and return its result plus one.
/// let mut stub = Stub::<HostArch>::new();
/// let entry = stub.code_part();
/// let callee = stub.data(Ptr(forty_one as *const () as u64));
/// stub.define(entry, move |a, l| {
///     if cfg!(target_arch = "x86_64") {
///         a.sub(rsp, 40)?; // shadow space and 16-byte alignment for the callee
///     }
///     call_pointer_at::<HostArch>(a, l.addr(callee))?;
///     if cfg!(target_arch = "x86_64") {
///         a.add(rsp, 40)?;
///     }
///     a.inc(eax)?;
///     a.ret()?;
///     Ok(())
/// });
///
/// let placed = stub.place(&ARENA)?;
/// let f: extern "C" fn() -> u32 = unsafe { placed.entry_fn() };
/// assert_eq!(f(), 42);
/// # Ok(())
/// # }
/// ```
pub fn call_pointer_at<A: X86Family>(a: &mut CodeAssembler, address: u64) -> Result<(), IcedError> {
    if A::BITNESS == 32 {
        return a.call(dword_ptr(address));
    }
    let mut thunk = a.create_label();
    let mut after = a.create_label();
    a.call(thunk)?;
    a.jmp(after)?;
    a.set_label(&mut thunk)?;
    jmp_to_pointer_at::<A>(a, address)?;
    a.set_label(&mut after)
}

#[cfg(test)]
mod tests {
    use iced_x86::{Code, Decoder, DecoderOptions, Instruction};

    use super::*;
    use crate::arch::{X86, X86_64};

    fn emitted<A: X86Family>(
        emit: impl Fn(&mut CodeAssembler) -> Result<(), IcedError>,
    ) -> Vec<Instruction> {
        let mut a = CodeAssembler::new(A::BITNESS).unwrap();
        emit(&mut a).unwrap();
        a.int3().unwrap(); // something after `call_pointer_at`
        let bytes = a.assemble(0x1000).unwrap();
        Decoder::with_ip(A::BITNESS, &bytes, 0x1000, DecoderOptions::NONE)
            .into_iter()
            .collect()
    }

    fn codes(instructions: &[Instruction]) -> Vec<Code> {
        instructions.iter().map(Instruction::code).collect()
    }

    #[test]
    fn x86_64_jmp_to_pointer_preserves_registers() {
        let out = emitted::<X86_64>(|a| jmp_to_pointer_at::<X86_64>(a, 0x7000_0000_0000));
        assert_eq!(
            codes(&out[..5]),
            [
                Code::Push_r64,
                Code::Mov_r64_imm64,
                Code::Mov_r64_rm64,
                Code::Xchg_rm64_r64,
                Code::Retnq
            ]
        );
        assert_eq!(out[1].immediate64(), 0x7000_0000_0000);
    }

    #[test]
    fn x86_jmp_to_pointer_is_absolute() {
        let out = emitted::<X86>(|a| jmp_to_pointer_at::<X86>(a, 0x1234_5678));
        assert_eq!(out[0].code(), Code::Jmp_rm32);
        assert_eq!(out[0].memory_displacement64(), 0x1234_5678);
    }

    #[test]
    fn x86_64_call_through_pointer_returns_after_thunk() {
        let out = emitted::<X86_64>(|a| call_pointer_at::<X86_64>(a, 0x7000_0000_0000));
        let (call, skip) = (&out[0], &out[1]);
        assert_eq!(call.code(), Code::Call_rel32_64);
        assert_eq!(call.near_branch_target(), out[2].ip(), "calls the thunk");
        assert_eq!(out[2].code(), Code::Push_r64);
        let after = out.last().unwrap();
        assert_eq!(skip.near_branch_target(), after.ip(), "skips the thunk");
        assert_eq!(after.code(), Code::Int3);
    }

    #[test]
    fn x86_call_through_pointer_is_absolute() {
        let out = emitted::<X86>(|a| call_pointer_at::<X86>(a, 0x1234_5678));
        assert_eq!(out[0].code(), Code::Call_rm32);
        assert_eq!(out[0].memory_displacement64(), 0x1234_5678);
    }
}
