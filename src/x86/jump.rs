//! The shortest jump from one address to another, for overwriting the start
//! of existing code with as few bytes as possible.
//!
//! ```
//! use stubbing::arch::X86_64;
//! use stubbing::x86::{X86Family, jump::jump};
//!
//! let near = jump::<X86_64>(0x7000_0000, 0x7000_1000).unwrap();
//! assert_eq!(near.len(), 5); // jmp rel32
//! let far = jump::<X86_64>(0x7000_0000, 0x7F00_0000_0000).unwrap();
//! assert_eq!(far.len(), X86_64::MAX_JUMP_LEN); // jmp [rip+0]; dq target
//! ```

use iced_x86::IcedError;
use iced_x86::code_asm::*;

use super::X86Family;

/// Encode a jump at `ip` to `target`: `jmp rel32` when `target` is in range,
/// otherwise (x86_64 only) `jmp [rip+0]` with the target straight after it.
/// Never longer than [`X86Family::MAX_JUMP_LEN`].
///
/// The bytes only work at `ip`: write them there, e.g. with a
/// [`Patch`](crate::patch::Patch) (see the [crate example](crate#example-patching-live-code)).
///
/// ```
/// use stubbing::arch::X86;
/// use stubbing::x86::jump::jump;
///
/// let jmp = jump::<X86>(0x40_1000, 0x40_2000).unwrap();
/// assert_eq!(jmp, [0xE9, 0xFB, 0x0F, 0, 0]); // jmp rel32, relative to 0x40_1005
/// ```
pub fn jump<A: X86Family>(ip: u64, target: u64) -> Result<Vec<u8>, IcedError> {
    let mut a = CodeAssembler::new(A::BITNESS)?;
    if A::in_near_range(ip, target) {
        a.jmp(target)?;
    } else {
        // The block encoder's own far form pads the destination to 8 byte
        // alignment, so lay it out by hand.
        let mut destination = a.create_label();
        a.jmp(qword_ptr(destination))?;
        a.set_label(&mut destination)?;
        a.dq(&[target])?;
    }
    a.assemble(ip)
}

#[cfg(test)]
mod tests {
    use iced_x86::{Code, Decoder, DecoderOptions, Instruction};

    use super::*;
    use crate::arch::{X86, X86_64};

    fn decode(bits: u32, bytes: &[u8], ip: u64) -> Vec<Instruction> {
        Decoder::with_ip(bits, bytes, ip, DecoderOptions::NONE)
            .into_iter()
            .collect()
    }

    const FROM: u64 = 0x7000_0000_0000;

    #[test]
    fn x86_64_near_is_a_rel32_jmp() {
        let near = jump::<X86_64>(FROM, FROM + 0x1000).unwrap();
        assert_eq!(near.len(), 5);
        assert_eq!(
            decode(64, &near, FROM)[0].near_branch_target(),
            FROM + 0x1000
        );
    }

    #[test]
    fn x86_64_far_is_an_unpadded_indirect_jmp() {
        let far_target = FROM + 0x1_0000_0000;
        let far = jump::<X86_64>(FROM, far_target).unwrap();
        assert_eq!(far.len(), X86_64::MAX_JUMP_LEN);
        let jmp = &decode(64, &far, FROM)[0];
        assert_eq!(jmp.code(), Code::Jmp_rm64);
        let offset = (jmp.ip_rel_memory_address() - FROM) as usize;
        assert_eq!(far[offset..offset + 8], far_target.to_le_bytes());
    }

    #[test]
    fn x86_reaches_across_the_address_space() {
        const LOW: u64 = 0x1000_0000;
        const HIGH: u64 = 0xF000_0000;
        for (from, to) in [(LOW, HIGH), (HIGH, LOW)] {
            let jmp = jump::<X86>(from, to).unwrap();
            assert_eq!(jmp.len(), X86::MAX_JUMP_LEN);
            let decoded = &decode(32, &jmp, from)[0];
            assert_eq!(decoded.code(), Code::Jmp_rel32_32);
            assert_eq!(decoded.near_branch_target(), to);
        }
    }
}
