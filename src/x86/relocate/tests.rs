use iced_x86::{BlockEncoder, BlockEncoderOptions, InstructionBlock};

use super::*;
use crate::arch::{X86, X86_64};

fn encode(bits: u32, ip: u64, instructions: &[Instruction]) -> Vec<u8> {
    let block = InstructionBlock::new(instructions, ip);
    BlockEncoder::encode(bits, block, BlockEncoderOptions::NONE)
        .unwrap()
        .code_buffer
}

fn decode(bits: u32, bytes: &[u8], ip: u64) -> Vec<Instruction> {
    Decoder::with_ip(bits, bytes, ip, DecoderOptions::NONE)
        .into_iter()
        .collect()
}

/// Relocate `code` from `from` to `to` and decode the result.
fn relocated<A: X86Family>(
    code: &[u8],
    from: u64,
    to: u64,
    min_len: usize,
    options: &RelocateOptions,
) -> Result<Vec<Instruction>, RelocateError> {
    let mut a = CodeAssembler::new(A::BITNESS)?;
    relocate::<A>(&mut a, code, from, to, min_len, options)?;
    Ok(decode(A::BITNESS, &a.assemble(to)?, to))
}

mod x86_64 {
    use super::*;

    const FROM: u64 = 0x7000_0000_0000;
    const NEAR: u64 = FROM + 0x1000;
    const FAR: u64 = FROM + 0x1_0000_0000;
    const DATA: u64 = FROM + 0x100;

    fn rip_data() -> MemoryOperand {
        MemoryOperand::with_base_displ(Register::RIP, DATA as i64)
    }

    /// Encode `instructions` at `FROM`, padded so the decoder never runs out of bytes.
    fn assemble(instructions: &[Instruction]) -> Vec<u8> {
        let mut instructions = instructions.to_vec();
        instructions.push(Instruction::with(Code::Int3));
        encode(64, FROM, &instructions)
    }

    fn relocate_one(instruction: Instruction, to: u64) -> Vec<Instruction> {
        relocated::<X86_64>(
            &assemble(&[instruction]),
            FROM,
            to,
            1,
            &RelocateOptions::new(),
        )
        .unwrap()
    }

    fn sysv() -> RelocateOptions<'static> {
        RelocateOptions::new().red_zone(RelocateOptions::SYSV_RED_ZONE)
    }

    #[test]
    fn near_rip_relative_is_kept() {
        let instr = Instruction::with2(Code::Mov_r64_rm64, Register::RAX, rip_data()).unwrap();
        let out = relocate_one(instr, NEAR);
        assert_eq!(out[0].code(), Code::Mov_r64_rm64);
        assert_eq!(out[0].ip_rel_memory_address(), DATA);
    }

    #[test]
    fn far_lea_loads_the_address() {
        let instr = Instruction::with2(Code::Lea_r64_m, Register::RCX, rip_data()).unwrap();
        let out = relocate_one(instr, FAR);
        assert_eq!(out[0].code(), Code::Mov_r64_imm64);
        assert_eq!(out[0].op0_register(), Register::RCX);
        assert_eq!(out[0].immediate64(), DATA);
    }

    #[test]
    fn far_mov_r64_loads_through_its_own_register() {
        let instr = Instruction::with2(Code::Mov_r64_rm64, Register::R10, rip_data()).unwrap();
        let out = relocate_one(instr, FAR);
        assert_eq!(out[0].code(), Code::Mov_r64_imm64);
        assert_eq!(out[0].immediate64(), DATA);
        assert_eq!(out[1].code(), Code::Mov_r64_rm64);
        assert_eq!(out[1].memory_base(), Register::R10);
        assert_eq!(out[1].op0_register(), Register::R10);
    }

    #[test]
    fn far_jmp_indirect_jumps_through_the_pointer() {
        let instr = Instruction::with1(Code::Jmp_rm64, rip_data()).unwrap();
        let out = relocate_one(instr, FAR);
        assert_eq!(out[0].code(), Code::Push_r64);
        assert_eq!(out[1].immediate64(), DATA);
        assert_eq!(out[4].code(), Code::Retnq);
    }

    #[test]
    fn far_call_indirect_calls_a_thunk() {
        let instr = Instruction::with1(Code::Call_rm64, rip_data()).unwrap();
        let out = relocate_one(instr, FAR);
        assert_eq!(out[0].code(), Code::Call_rel32_64);
        assert_eq!(out[1].code(), Code::Jmp_rel8_64);
        assert_eq!(out[0].near_branch_target(), out[2].ip());
        assert_eq!(out[3].immediate64(), DATA);
        // After the thunk: the jump back to the original code.
        let back = &out[1];
        let landing = out
            .iter()
            .find(|i| i.ip() == back.near_branch_target())
            .unwrap();
        assert_eq!(landing.code(), Code::Jmp_rm64);
    }

    #[test]
    fn far_other_instructions_borrow_an_unused_register() {
        // cmpxchg uses rax and rcx, so rdx is borrowed.
        let instr = Instruction::with2(Code::Cmpxchg_rm32_r32, rip_data(), Register::ECX).unwrap();
        for (options, red_zone) in [(RelocateOptions::new(), false), (sysv(), true)] {
            let code = assemble(&[instr]);
            let out = relocated::<X86_64>(&code, FROM, FAR, 1, &options).unwrap();
            let body = if red_zone {
                assert_eq!(out[0].code(), Code::Lea_r64_m);
                assert_eq!(out[0].memory_displacement64() as i64, -128);
                assert_eq!(out[5].code(), Code::Lea_r64_m);
                &out[1..5]
            } else {
                &out[..4]
            };
            assert_eq!(body[0].code(), Code::Push_r64);
            assert_eq!(body[0].op0_register(), Register::RDX);
            assert_eq!(body[1].immediate64(), DATA);
            assert_eq!(body[2].code(), Code::Cmpxchg_rm32_r32);
            assert_eq!(body[2].memory_base(), Register::RDX);
            assert_eq!(body[3].code(), Code::Pop_r64);
        }
    }

    #[test]
    fn far_segment_overrides_are_kept() {
        let mut mov = Instruction::with2(Code::Mov_r64_rm64, Register::RAX, rip_data()).unwrap();
        mov.set_segment_prefix(Register::GS);
        let out = relocate_one(mov, FAR);
        let load = out.iter().find(|i| i.code() == Code::Mov_r64_rm64).unwrap();
        assert_eq!(load.segment_prefix(), Register::GS);
        assert_ne!(load.memory_base(), Register::RAX); // through a scratch register

        // A jump or call can't borrow a register (control leaves before it
        // could be restored), so they are refused rather than relocated
        // without their segment.
        for (code, segment) in [
            (Code::Jmp_rm64, Register::FS),
            (Code::Call_rm64, Register::GS),
        ] {
            let mut branch = Instruction::with1(code, rip_data()).unwrap();
            branch.set_segment_prefix(segment);
            let bytes = assemble(&[branch]);
            assert!(matches!(
                relocated::<X86_64>(&bytes, FROM, FAR, 1, &RelocateOptions::new()),
                Err(RelocateError::Unsupported(refused)) if refused == code
            ));
        }
    }

    #[test]
    fn far_stack_users_are_refused() {
        let code = assemble(&[Instruction::with1(Code::Push_rm64, rip_data()).unwrap()]);
        assert!(matches!(
            relocated::<X86_64>(&code, FROM, FAR, 1, &RelocateOptions::new()),
            Err(RelocateError::Unsupported(Code::Push_rm64))
        ));
    }

    /// The 64bit value a `jmp/call qword ptr [rip+x]` reads, from the
    /// relocated bytes at `ip`.
    fn pointer_read_by(instr: &Instruction, bytes: &[u8], ip: u64) -> u64 {
        let offset = (instr.ip_rel_memory_address() - ip) as usize;
        u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
    }

    fn relocated_bytes(code: &[u8], to: u64) -> Vec<u8> {
        let mut a = CodeAssembler::new(64).unwrap();
        relocate::<X86_64>(&mut a, code, FROM, to, 1, &RelocateOptions::new()).unwrap();
        a.assemble(to).unwrap()
    }

    #[test]
    fn far_conditional_branches_reach_original_target() {
        let target = FROM + 0x50;
        let branches = [
            (Code::Je_rel8_64, Code::Jne_rel8_64),
            (Code::Je_rel32_64, Code::Jne_rel8_64),
            (Code::Jb_rel32_64, Code::Jae_rel8_64),
            (Code::Jl_rel8_64, Code::Jge_rel8_64),
            (Code::Js_rel32_64, Code::Jns_rel8_64),
        ];

        for (code, inverted) in branches {
            let original = assemble(&[Instruction::with_branch(code, target).unwrap()]);
            let branch_len = (original.len() - 1) as u64;
            let bytes = relocated_bytes(&original, FAR);
            let out = decode(64, &bytes, FAR);

            // The inverted condition skips an absolute jump to the original target...
            let (skip, jmp, back) = (&out[0], &out[1], &out[2]);
            assert_eq!(skip.code(), inverted, "{code:?}");
            assert_eq!(skip.near_branch_target(), jmp.next_ip(), "{code:?}");
            assert_eq!(jmp.code(), Code::Jmp_rm64, "{code:?}");
            assert_eq!(pointer_read_by(jmp, &bytes, FAR), target, "{code:?}");

            // ...to the jump back to the original function.
            assert_eq!(back.ip(), jmp.next_ip(), "{code:?}");
            assert_eq!(pointer_read_by(back, &bytes, FAR), FROM + branch_len);
        }
    }

    #[test]
    fn far_loop_and_jrcxz_reach_original_target() {
        let target = FROM + 0x50;
        for code in [Code::Loop_rel8_64_RCX, Code::Jrcxz_rel8_64] {
            let original = assemble(&[Instruction::with_branch(code, target).unwrap()]);
            let bytes = relocated_bytes(&original, FAR);
            let out = decode(64, &bytes, FAR);

            // The branch keeps its condition and lands on an absolute jump
            // to the original target.
            let branch = &out[0];
            assert_eq!(branch.code(), code);
            let landing = out
                .iter()
                .find(|instr| instr.ip() == branch.near_branch_target())
                .expect("branch lands on an instruction");
            assert_eq!(landing.code(), Code::Jmp_rm64, "{code:?}");
            assert_eq!(pointer_read_by(landing, &bytes, FAR), target, "{code:?}");
        }
    }

    #[test]
    fn far_call_uses_long_form() {
        let target = FROM + 0x50;
        let original = assemble(&[Instruction::with_branch(Code::Call_rel32_64, target).unwrap()]);
        let bytes = relocated_bytes(&original, FAR);
        let call = &decode(64, &bytes, FAR)[0];
        assert_eq!(call.code(), Code::Call_rm64);
        assert_eq!(pointer_read_by(call, &bytes, FAR), target);
    }

    #[test]
    fn copies_whole_instructions_then_jumps_back() {
        let code = assemble(&[
            Instruction::with1(Code::Push_r64, Register::RBP).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, Register::RBP, Register::RSP).unwrap(),
            Instruction::with2(Code::Sub_rm64_imm8, Register::RSP, 0x20u32).unwrap(),
        ]);
        // 5 bytes ends inside `sub rsp, 0x20`, so all 8 bytes are copied.
        let mut a = CodeAssembler::new(64).unwrap();
        let copied =
            relocate::<X86_64>(&mut a, &code, FROM, NEAR, 5, &RelocateOptions::new()).unwrap();
        assert_eq!(copied, 8);
        let out = decode(64, &a.assemble(NEAR).unwrap(), NEAR);
        assert_eq!(out[3].near_branch_target(), FROM + 8);
    }

    #[test]
    fn running_out_of_code_is_an_error() {
        let code = [0x48, 0x89]; // half a `mov`
        assert!(matches!(
            relocated::<X86_64>(&code, FROM, NEAR, 2, &RelocateOptions::new()),
            Err(RelocateError::Decode)
        ));
    }
}

mod x86 {
    use super::*;

    const LOW: u64 = 0x1000_0000;
    const HIGH: u64 = 0xF000_0000;

    /// Where the fake code reader has a `__x86.get_pc_thunk.bx`.
    const PC_THUNK_AT: u64 = 0x2000_0000;
    /// mov ebx, [esp]; ret
    const PC_THUNK_BX: [u8; 4] = [0x8B, 0x1C, 0x24, 0xC3];
    /// Where the fake code reader has something that isn't a thunk.
    const NOT_A_THUNK_AT: u64 = 0x3000_0000;

    fn read_fake(address: u64, buf: &mut [u8]) -> bool {
        let code = match address {
            PC_THUNK_AT => PC_THUNK_BX,
            NOT_A_THUNK_AT => [0x90, 0x90, 0x90, 0xC3],
            _ => return false,
        };
        buf.copy_from_slice(&code[..buf.len()]);
        true
    }

    fn relocate_from_low(instructions: &[Instruction], min_len: usize) -> Vec<Instruction> {
        let mut instructions = instructions.to_vec();
        instructions.push(Instruction::with(Code::Int3));
        let original = encode(32, LOW, &instructions);
        let options = RelocateOptions::new().read_code(&read_fake);
        relocated::<X86>(&original, LOW, HIGH, min_len, &options).unwrap()
    }

    #[test]
    fn call_next_instruction_pushes_original_address() {
        let call_next = Instruction::with_branch(Code::Call_rel32_32, LOW + 5).unwrap();
        let out = relocate_from_low(&[call_next], 1);
        assert_eq!(out[0].code(), Code::Pushd_imm32);
        assert_eq!(out[0].immediate32(), (LOW + 5) as u32);
    }

    #[test]
    fn call_pc_thunk_loads_original_address() {
        let call_thunk = Instruction::with_branch(Code::Call_rel32_32, PC_THUNK_AT).unwrap();
        let out = relocate_from_low(&[call_thunk], 1);
        assert_eq!(out[0].code(), Code::Mov_r32_imm32);
        assert_eq!(out[0].op0_register(), Register::EBX);
        assert_eq!(out[0].immediate32(), (LOW + 5) as u32);
    }

    #[test]
    fn pc_thunk_needs_a_reader() {
        let call_thunk = Instruction::with_branch(Code::Call_rel32_32, PC_THUNK_AT).unwrap();
        let original = encode(32, LOW, &[call_thunk, Instruction::with(Code::Int3)]);
        let out = relocated::<X86>(&original, LOW, HIGH, 1, &RelocateOptions::new()).unwrap();
        assert_eq!(out[0].code(), Code::Call_rel32_32);
        assert_eq!(out[0].near_branch_target(), PC_THUNK_AT);
    }

    #[test]
    fn relocated_branches_keep_their_targets() {
        let je = Instruction::with_branch(Code::Je_rel32_32, NOT_A_THUNK_AT).unwrap();
        let call = Instruction::with_branch(Code::Call_rel32_32, NOT_A_THUNK_AT).unwrap();
        let copied_len = 6 + 5;

        let out = relocate_from_low(&[je, call], copied_len);
        assert_eq!(out[0].code(), Code::Je_rel32_32);
        assert_eq!(out[0].near_branch_target(), NOT_A_THUNK_AT);
        assert_eq!(out[1].code(), Code::Call_rel32_32);
        assert_eq!(out[1].near_branch_target(), NOT_A_THUNK_AT);
        assert_eq!(out[2].near_branch_target(), LOW + copied_len as u64);
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[test]
fn code_window_stops_at_the_page_end() {
    use crate::arch::HostArch;
    use crate::os::{Host, Os};

    let page = Host::page_size();
    let mem = unsafe { Host::alloc(page, crate::mem::Protection::ReadWrite, None).unwrap() };
    let window = |offset: usize| unsafe {
        code_window::<HostArch>(mem.add(offset), HostArch::MAX_JUMP_LEN).len()
    };
    assert_eq!(
        window(0),
        HostArch::MAX_JUMP_LEN + HostArch::MAX_INSTRUCTION_LEN
    );
    assert_eq!(
        window(page - HostArch::MAX_JUMP_LEN),
        HostArch::MAX_JUMP_LEN
    );
    unsafe { Host::free(mem, page) };
}
