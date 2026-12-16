//! The iced-x86 backend, for both x86 and x86_64.

use iced_x86::BlockEncoderOptions;
use iced_x86::code_asm::{AsmMemoryOperand, CodeAssembler, CodeLabel, ptr};

use super::{AsPart, Backend, Labels};
use crate::arch::{Arch, X86, X86_64};
use crate::error::Error;

macro_rules! iced_backend {
    ($arch:ty) => {
        impl Backend for $arch {
            type Assembler = CodeAssembler;
            type Label = CodeLabel;

            fn new_assembler() -> Result<CodeAssembler, Error> {
                Ok(CodeAssembler::new(<$arch as Arch>::BITNESS)?)
            }

            fn create_label(a: &mut CodeAssembler) -> CodeLabel {
                a.create_label()
            }

            fn set_label(a: &mut CodeAssembler, label: &mut CodeLabel) -> Result<(), Error> {
                // Anchor the label to a zero-size instruction, so it has a
                // position even if nothing follows it (an empty part) and
                // never shares an instruction with a label the part sets.
                a.set_label(label)?;
                Ok(a.zero_bytes()?)
            }

            fn emit_bytes(a: &mut CodeAssembler, bytes: &[u8]) -> Result<(), Error> {
                Ok(a.db(bytes)?)
            }

            fn assemble(
                a: &mut CodeAssembler,
                ip: u64,
                labels: &[CodeLabel],
            ) -> Result<(Vec<u8>, Vec<u64>), Error> {
                let options = BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS;
                let result = a.assemble_options(ip, options)?;
                let addrs = labels
                    .iter()
                    .map(|label| result.label_ip(label))
                    .collect::<Result<_, _>>()?;
                Ok((result.inner.code_buffer, addrs))
            }
        }
    };
}

iced_backend!(X86);
iced_backend!(X86_64);

impl Labels<X86_64> {
    /// A memory operand reading `part`, RIP-relative: wrap it in the
    /// operand size, e.g. `qword_ptr(l.mem(slot))`.
    pub fn mem(&self, part: impl AsPart) -> AsmMemoryOperand {
        ptr(self[part])
    }
}

impl Labels<X86> {
    /// A memory operand reading `part` at its absolute address (x86 has no
    /// EIP-relative data references): wrap it in the operand size, e.g.
    /// `dword_ptr(l.mem(slot))`.
    pub fn mem(&self, part: impl AsPart) -> AsmMemoryOperand {
        ptr(self.addr(part))
    }
}
