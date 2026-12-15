//! Instruction sequences for x86 and x86_64, emitted into a
//! [`CodeAssembler`].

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
/// On x86_64 this calls a thunk that jumps through the pointer (see
/// [`jmp_to_pointer_at`]), then skips over the thunk:
/// ```text
///         call thunk
///         jmp after
/// thunk:  (jmp_to_pointer_at address)
/// after:
/// ```
/// On x86: `call [address]`.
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
