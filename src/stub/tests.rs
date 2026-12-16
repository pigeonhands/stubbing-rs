use iced_x86::{Code, Decoder, DecoderOptions, Instruction, Register};

use super::*;
use crate::arch::{X86, X86_64};
use crate::x86::asm::*;

fn decode(bits: u32, bytes: &[u8], ip: u64) -> Vec<Instruction> {
    Decoder::with_ip(bits, bytes, ip, DecoderOptions::NONE)
        .into_iter()
        .collect()
}

const IP: u64 = 0x7000_0000_0000;

#[test]
fn x86_64_parts_refer_to_each_other() {
    let mut stub = Stub::<X86_64>::new();
    let entry = stub.code_part();
    let other = stub.code_part();
    let slot = stub.pointer_to(other);
    let ctx = stub.data(0xAABB_CCDD_u32);

    stub.define(entry, move |a, l| {
        a.mov(rax, qword_ptr(l.mem(slot)))?;
        a.mov(ecx, dword_ptr(l.mem(ctx)))?;
        a.jmp(l[other])?;
        Ok(())
    });
    stub.define(other, move |a, _| {
        a.ret()?;
        Ok(())
    });

    let out = stub.assemble(IP).unwrap();
    assert_eq!(out.addr(entry), IP);

    let code = decode(64, out.part(entry), IP);
    assert_eq!(code[0].ip_rel_memory_address(), out.addr(slot));
    assert_eq!(code[1].ip_rel_memory_address(), out.addr(ctx));
    assert_eq!(code[2].near_branch_target(), out.addr(other));

    assert_eq!(out.part(slot), out.addr(other).to_le_bytes());
    assert_eq!(out.part(ctx), 0xAABB_CCDD_u32.to_le_bytes());
    assert_eq!(out.part(other), [0xC3]);
}

/// A part that emits nothing sits where the next part starts (or at the
/// end); a part may also label its own first instruction.
#[test]
fn empty_parts_and_parts_that_set_labels() {
    let mut stub = Stub::<X86_64>::new();
    let entry = stub.code_part();
    let empty = stub.code_part();
    let body = stub.code_part();
    let last = stub.code_part();
    stub.define(entry, move |a, l| {
        a.jmp(l[empty])?;
        Ok(())
    });
    stub.define(empty, |_, _| Ok(()));
    stub.define(body, |a, _| {
        let mut top = a.create_label();
        a.set_label(&mut top)?;
        a.nop()?;
        a.jmp(top)?;
        Ok(())
    });
    stub.define(last, |_, _| Ok(()));

    let out = stub.assemble(IP).unwrap();
    assert_eq!(out.addr(empty), out.addr(body));
    assert!(out.part(empty).is_empty());
    assert!(out.part(last).is_empty());
    let body_code = decode(64, out.part(body), out.addr(body));
    assert_eq!(body_code[1].near_branch_target(), out.addr(body));
    let entry_code = decode(64, out.part(entry), IP);
    assert_eq!(entry_code[0].near_branch_target(), out.addr(body));
}

#[test]
fn x86_reads_data_at_absolute_addresses() {
    const IP32: u64 = 0x1000_0000;
    let mut stub = Stub::<X86>::new();
    let entry = stub.code_part();
    let other = stub.code_part();
    let slot = stub.pointer_to(other);

    stub.define(entry, move |a, l| {
        a.mov(eax, dword_ptr(l.mem(slot)))?;
        a.jmp(eax)?;
        Ok(())
    });
    stub.define(other, move |a, _| {
        a.ret()?;
        Ok(())
    });

    let out = stub.assemble(IP32).unwrap();
    let code = decode(32, out.part(entry), IP32);
    assert_eq!(code[0].code(), Code::Mov_EAX_moffs32);
    assert_eq!(code[0].memory_displacement64(), out.addr(slot));
    // Pointers are 4 bytes on x86.
    assert_eq!(out.part(slot), (out.addr(other) as u32).to_le_bytes());
}

#[test]
fn addresses_settle_when_code_uses_them() {
    // The entry loads the address of a part that comes after it, so the
    // first pass guesses and a later pass corrects it.
    let mut stub = Stub::<X86_64>::new();
    let entry = stub.code_part();
    let other = stub.code_part();
    stub.define(entry, move |a, l| {
        a.mov(rax, l.addr(other))?;
        a.ret()?;
        Ok(())
    });
    stub.define(other, move |a, _| {
        a.int3()?;
        Ok(())
    });

    let out = stub.assemble(IP).unwrap();
    let mov = &decode(64, out.part(entry), IP)[0];
    assert_eq!(mov.op0_register(), Register::RAX);
    assert_eq!(mov.immediate64(), out.addr(other));
}

#[test]
fn builder_style_single_part() {
    let out = Stub::<X86_64>::new()
        .code(|a, _| {
            a.mov(eax, 42)?;
            a.ret()?;
            Ok(())
        })
        .assemble(IP)
        .unwrap();
    assert_eq!(out.bytes(), [0xB8, 42, 0, 0, 0, 0xC3]);
}

#[test]
fn undefined_part_is_an_error() {
    let mut stub = Stub::<X86_64>::new();
    stub.code_part();
    assert!(matches!(stub.assemble(IP), Err(Error::UndefinedPart(0))));
}

#[test]
fn pointer_too_wide_for_x86() {
    let mut stub = Stub::<X86>::new();
    stub.data(Ptr(0x1_0000_0000));
    assert!(matches!(
        stub.assemble(0x1000),
        Err(Error::SlotOverflow { width: 4, .. })
    ));
}

#[derive(Debug)]
enum MyError {
    Mine,
    Stubbing(#[allow(dead_code)] Error),
}

impl From<Error> for MyError {
    fn from(err: Error) -> Self {
        Self::Stubbing(err)
    }
}

impl From<IcedError> for MyError {
    fn from(err: IcedError) -> Self {
        Self::Stubbing(err.into())
    }
}

#[test]
fn part_errors_are_the_callers_type() {
    let stub = Stub::<X86_64, MyError>::new().code(|_, _| Err(MyError::Mine));
    assert!(matches!(stub.assemble(IP), Err(MyError::Mine)));

    let stub = Stub::<X86_64, MyError>::new().code(|a, _| {
        a.ret()?;
        Ok(())
    });
    assert!(stub.assemble(IP).is_ok());
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod host {
    use super::*;
    use crate::arch::HostArch;
    use crate::arena::{CodeArena, DualMappedArena, SealedArena};

    /// entry: load the pointer in `slot` and jump to it; `ret7`: return 7.
    /// Returns the stub, its entry and the slot.
    fn jump_through_slot<'f>() -> (Stub<'f, HostArch>, Slot<Ptr>) {
        let mut stub = Stub::<HostArch>::new();
        let entry = stub.code_part();
        let ret7 = stub.code_part();
        let slot = stub.pointer_to(ret7);
        let ret9 = stub.code_part();
        stub.define(entry, move |a, l| {
            #[cfg(target_arch = "x86_64")]
            {
                a.mov(rax, qword_ptr(l.mem(slot)))?;
                a.jmp(rax)?;
            }
            #[cfg(target_arch = "x86")]
            {
                a.mov(eax, dword_ptr(l.mem(slot)))?;
                a.jmp(eax)?;
            }
            Ok(())
        });
        let ret_value = |value: u32| {
            move |a: &mut CodeAssembler, _: &Labels<HostArch>| {
                a.mov(eax, value)?;
                a.ret()?;
                Ok(())
            }
        };
        stub.define(ret7, ret_value(7));
        stub.define(ret9, ret_value(9));
        let _ = entry;
        (stub, slot)
    }

    #[test]
    fn placed_stub_runs() {
        for arena in [
            &DualMappedArena::new() as &dyn CodeArena,
            &SealedArena::new(),
        ] {
            let (stub, _) = jump_through_slot();
            let placed = stub.place(arena).unwrap();
            let f: extern "C" fn() -> u32 = unsafe { placed.entry_fn() };
            assert_eq!(f(), 7);
        }
    }

    #[test]
    fn placed_slots_can_be_rewritten() {
        for arena in [
            &DualMappedArena::new() as &dyn CodeArena,
            &SealedArena::new(),
        ] {
            let (stub, slot) = jump_through_slot();
            let placed = stub.place(arena).unwrap();
            let ret9 = Part(3);
            unsafe { placed.write(slot, Ptr(placed.addr(ret9) as u64)).unwrap() };
            let f: extern "C" fn() -> u32 = unsafe { placed.entry_fn() };
            assert_eq!(f(), 9);
        }
    }

    #[test]
    fn reassembled_when_moved_to_a_new_chunk() {
        let arena = DualMappedArena::new();
        // Leave only a few bytes in the first chunk.
        let filler = crate::arena::dual::CHUNK_SIZE - 4;
        arena.place(None, &mut |_| Ok(vec![0xCC; filler])).unwrap();

        let (stub, slot) = jump_through_slot();
        let placed = stub.place(&arena).unwrap();
        let ret7 = Part(1);
        assert_eq!(
            placed.bytes(slot),
            &(placed.addr(ret7) as u64).to_le_bytes()[..size_of::<usize>()]
        );
        let f: extern "C" fn() -> u32 = unsafe { placed.entry_fn() };
        assert_eq!(f(), 7);
    }

    #[test]
    fn placed_near() {
        let near = placed_near as fn() as usize;
        let arena = DualMappedArena::new();
        let placed = Stub::<HostArch>::new()
            .near(near as u64)
            .code(|a, _| {
                a.ret()?;
                Ok(())
            })
            .place(&arena)
            .unwrap();
        assert!(crate::os::in_near_range(near, placed.addr(Part(0))));
    }
}
