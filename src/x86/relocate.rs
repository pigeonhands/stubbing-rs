//! Move instructions to a new address.
//!
//! [`relocate`] copies whole instructions from the start of some code into a
//! [`CodeAssembler`], rewritten so they behave the same at their new
//! address, then jumps back to the first instruction it didn't copy. This is
//! what lets code whose start is overwritten (by a jump, say) still run:
//! its first instructions run from the relocated copy.
//!
//! ```
//! use stubbing::arch::X86_64;
//! use stubbing::x86::asm::*;
//! use stubbing::x86::relocate::{RelocateOptions, relocate};
//!
//! // push rbp; mov rbp, rsp; sub rsp, 0x20 — at 0x1000
//! let code = [0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xCC];
//! let mut a = CodeAssembler::new(64).unwrap();
//! // Relocate at least 5 bytes (room for a jmp rel32) to 0x2000.
//! let copied = relocate::<X86_64>(&mut a, &code, 0x1000, 0x2000, 5, &RelocateOptions::new()).unwrap();
//! assert_eq!(copied, 8); // whole instructions: 5 bytes ends inside the `sub`
//! let relocated = a.assemble(0x2000).unwrap();
//! assert_eq!(relocated[..8], code[..8]); // position independent: copied as is
//! assert_eq!(relocated[8], 0xE9); // jmp 0x1008, back to the `int3`
//! ```

use std::fmt;

use iced_x86::code_asm::*;
use iced_x86::{
    Code, Decoder, DecoderError, DecoderOptions, IcedError, Instruction, InstructionInfoFactory,
    MemoryOperand, Register,
};
use thiserror::Error;

use super::{X86Family, emit};

/// Why code couldn't be relocated.
///
/// Converts into the crate's [`Error`](crate::Error) with `?`.
///
/// ```
/// use stubbing::arch::X86_64;
/// use stubbing::x86::iced::Code;
/// use stubbing::x86::asm::*;
/// use stubbing::x86::relocate::{RelocateError, RelocateOptions, relocate};
///
/// let options = RelocateOptions::new();
/// let mut a = CodeAssembler::new(64).unwrap();
///
/// // Code that ends before `min_len` bytes of whole instructions.
/// let truncated = [0x48, 0x89]; // half a `mov`
/// let err = relocate::<X86_64>(&mut a, &truncated, 0x1000, 0x2000, 5, &options);
/// assert!(matches!(err, Err(RelocateError::Decode)));
///
/// // `push qword [rip+0]` with its operand out of reach of the new address:
/// // it uses the stack, so no register can be borrowed to rewrite it.
/// let push = [0xFF, 0x35, 0, 0, 0, 0];
/// let err = relocate::<X86_64>(&mut a, &push, 0x7F00_0000_0000, 0x1000, 5, &options);
/// assert!(matches!(err, Err(RelocateError::Unsupported(Code::Push_rm64))));
/// ```
#[derive(Debug, Error)]
pub enum RelocateError {
    /// Fewer bytes than needed could be decoded into whole instructions.
    #[error("could not decode enough whole instructions to relocate")]
    Decode,

    /// An instruction can't be rewritten to work at the new address.
    #[error("relocating {0:?} is not supported")]
    Unsupported(Code),

    /// The assembler rejected the rewritten code.
    #[error(transparent)]
    Iced(#[from] IcedError),
}

/// Reads code at an address into a buffer, returning whether it could.
///
/// Given to [`RelocateOptions::read_code`]; for code in another process
/// (or a file), read from there.
///
/// ```
/// use stubbing::x86::relocate::{ReadCode, RelocateOptions};
///
/// // Code of a "remote" image, loaded at 0x40_0000.
/// let image: Vec<u8> = vec![0xC3; 0x100];
/// let read = |address: u64, buf: &mut [u8]| {
///     let Some(offset) = address.checked_sub(0x40_0000) else { return false };
///     match image.get(offset as usize..offset as usize + buf.len()) {
///         Some(bytes) => {
///             buf.copy_from_slice(bytes);
///             true
///         }
///         None => false,
///     }
/// };
/// let read: &ReadCode = &read;
///
/// let mut buf = [0; 4];
/// assert!(read(0x40_0010, &mut buf)); // inside the image
/// assert!(!read(0x1000, &mut buf)); // not code we have: relocated as is
/// let options = RelocateOptions::new().read_code(read);
/// # let _ = options;
/// ```
pub type ReadCode<'r> = dyn Fn(u64, &mut [u8]) -> bool + 'r;

/// What [`relocate`] needs to know about where the code runs.
///
/// Use [`host`](RelocateOptions::host) for code in this process. For other
/// code, give the ABI's red zone and, for x86 position independent code, a
/// way to read the helpers it calls:
///
/// ```
/// use stubbing::arch::X86;
/// use stubbing::x86::asm::*;
/// use stubbing::x86::iced::{Code, Decoder, DecoderOptions, Register};
/// use stubbing::x86::relocate::{RelocateOptions, relocate};
///
/// // `call __x86.get_pc_thunk.bx` at 0x1000, the thunk at 0x2000.
/// let code = [0xE8, 0xFB, 0x0F, 0, 0];
/// let thunk = [0x8B, 0x1C, 0x24, 0xC3]; // mov ebx, [esp]; ret
/// let read = |address: u64, buf: &mut [u8]| {
///     let found = address == 0x2000 && buf.len() <= thunk.len();
///     if found {
///         buf.copy_from_slice(&thunk[..buf.len()]);
///     }
///     found
/// };
/// let options = RelocateOptions::new().red_zone(0).read_code(&read);
///
/// let mut a = CodeAssembler::new(32).unwrap();
/// relocate::<X86>(&mut a, &code, 0x1000, 0x8000, 5, &options).unwrap();
/// let out = a.assemble(0x8000).unwrap();
///
/// // The call became `mov ebx, 0x1005`: the address the original saw.
/// let first = Decoder::with_ip(32, &out, 0x8000, DecoderOptions::NONE).decode();
/// assert_eq!(first.code(), Code::Mov_r32_imm32);
/// assert_eq!((first.op0_register(), first.immediate32()), (Register::EBX, 0x1005));
/// ```
#[derive(Clone, Copy)]
pub struct RelocateOptions<'r> {
    red_zone: u64,
    read_code: Option<&'r ReadCode<'r>>,
}

impl fmt::Debug for RelocateOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelocateOptions")
            .field("red_zone", &self.red_zone)
            .field("read_code", &self.read_code.is_some())
            .finish()
    }
}

impl Default for RelocateOptions<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'r> RelocateOptions<'r> {
    /// The red zone of the System V x86_64 ABI.
    pub const SYSV_RED_ZONE: u64 = 128;

    /// No red zone, and no way to read code beyond what is relocated.
    pub const fn new() -> Self {
        Self {
            red_zone: 0,
            read_code: None,
        }
    }

    /// Bytes below the stack pointer that code may use without moving it,
    /// which rewritten instructions must step over before pushing anything:
    /// [`SYSV_RED_ZONE`](Self::SYSV_RED_ZONE) for System V x86_64 code, 0 on
    /// Windows and x86.
    pub const fn red_zone(mut self, bytes: u64) -> Self {
        self.red_zone = bytes;
        self
    }

    /// How to read code the relocated instructions call. On x86, calls to a
    /// `__x86.get_pc_thunk.*` helper are recognised by reading it; without a
    /// reader they are copied as ordinary calls.
    pub fn read_code(mut self, read: &'r ReadCode<'r>) -> Self {
        self.read_code = Some(read);
        self
    }

    fn read(&self, address: u64, buf: &mut [u8]) -> bool {
        self.read_code.is_some_and(|read| read(address, buf))
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl RelocateOptions<'static> {
    /// For code in this process: the host ABI's red zone, reading code
    /// straight from memory.
    ///
    /// See the [crate example](crate#example-relocating-code-into-a-trampoline)
    /// for relocating a function of this process into a trampoline.
    ///
    /// ```
    /// use stubbing::x86::relocate::RelocateOptions;
    ///
    /// let options = unsafe { RelocateOptions::host() };
    /// # #[cfg(all(target_arch = "x86_64", not(windows)))]
    /// assert!(format!("{options:?}").contains("red_zone: 128"));
    /// ```
    ///
    /// # Safety
    /// The targets of calls in relocated code must be readable.
    pub unsafe fn host() -> Self {
        static READ_HOST: fn(u64, &mut [u8]) -> bool = |address, buf| {
            // The caller of `host` vouched that call targets are readable.
            unsafe {
                std::ptr::copy_nonoverlapping(address as *const u8, buf.as_mut_ptr(), buf.len())
            };
            true
        };
        let red_zone = if cfg!(all(target_arch = "x86_64", not(windows))) {
            Self::SYSV_RED_ZONE
        } else {
            0
        };
        Self::new().red_zone(red_zone).read_code(&READ_HOST)
    }
}

/// Registers that can be borrowed to hold a far address (x86_64 only, as
/// nothing is out of range on x86).
const SCRATCH_REGISTERS: &[Register] = &[
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::RBX,
    Register::RSI,
    Register::RDI,
    Register::R8,
    Register::R9,
    Register::R10,
    Register::R11,
];

/// Copy whole instructions from the start of `code` (which runs at `from`)
/// into `a` until at least `min_len` bytes are covered, rewritten to run at
/// about `to`, then jump back to the first instruction that wasn't copied.
/// Returns how many bytes of `code` were copied.
///
/// `to` decides which RIP-relative operands are out of reach and rewritten;
/// it only needs to be within a megabyte of where the code ends up, so the
/// start of the stub being assembled will do. Relative branches are
/// re-targeted by the assembler itself, which uses longer forms for
/// branches that end up out of range.
///
/// Instructions that reach data out of range of `to` are rewritten:
///
/// ```
/// use stubbing::arch::X86_64;
/// use stubbing::x86::asm::*;
/// use stubbing::x86::iced::{Code, Decoder, DecoderOptions};
/// use stubbing::x86::relocate::{RelocateOptions, relocate};
///
/// // `mov rax, [rip+0x100]` at 0x7F00_0000_0000, relocated to 0x1000.
/// let code = [0x48, 0x8B, 0x05, 0x00, 0x01, 0, 0];
/// let mut a = CodeAssembler::new(64).unwrap();
/// let copied =
///     relocate::<X86_64>(&mut a, &code, 0x7F00_0000_0000, 0x1000, 5, &RelocateOptions::new())
///         .unwrap();
/// assert_eq!(copied, 7);
///
/// let out = a.assemble(0x1000).unwrap();
/// let codes: Vec<Code> = Decoder::with_ip(64, &out, 0x1000, DecoderOptions::NONE)
///     .into_iter()
///     .map(|instr| instr.code())
///     .collect();
/// // mov rax, 0x7F00_0000_0107; mov rax, [rax]; jmp back (through a pointer)
/// assert_eq!(codes[..2], [Code::Mov_r64_imm64, Code::Mov_r64_rm64]);
/// ```
pub fn relocate<A: X86Family>(
    a: &mut CodeAssembler,
    code: &[u8],
    from: u64,
    to: u64,
    min_len: usize,
    options: &RelocateOptions,
) -> Result<usize, RelocateError> {
    let mut decoder = Decoder::with_ip(A::BITNESS, code, from, DecoderOptions::NONE);
    let mut info = InstructionInfoFactory::new();

    let mut copied = 0;
    while copied < min_len {
        if !decoder.can_decode() {
            return Err(RelocateError::Decode);
        }
        let instr = decoder.decode();
        if decoder.last_error() != DecoderError::None {
            return Err(RelocateError::Decode);
        }
        copied += instr.len();

        if A::BITNESS == 32 && relocate_pc_capture(a, &instr, options)? {
            continue;
        }

        let is_far_memory_operand = instr.is_ip_rel_memory_operand()
            && !A::in_near_range(to, instr.ip_rel_memory_address());
        if is_far_memory_operand {
            relocate_far_memory_operand::<A>(a, &mut info, instr, options)?;
        } else {
            a.add_instruction(instr)?;
        }
    }

    a.jmp(from + copied as u64)?;
    Ok(copied)
}

/// The code at `target` that relocating at least `min_len` bytes may decode:
/// `min_len` bytes plus one more instruction that may start inside them.
///
/// Reading stops at the end of the page holding byte `min_len`, so it never
/// touches a page that overwriting `min_len` bytes wouldn't.
///
/// ```
/// use std::ptr::NonNull;
///
/// use stubbing::arch::HostArch;
/// use stubbing::x86::X86Family;
/// use stubbing::x86::relocate::code_window;
///
/// extern "C" fn target() -> u32 {
///     std::hint::black_box(1)
/// }
///
/// let target = NonNull::new(target as *mut u8).unwrap();
/// let window = unsafe { code_window::<HostArch>(target, HostArch::MAX_JUMP_LEN) };
/// assert!(window.len() >= HostArch::MAX_JUMP_LEN);
/// assert!(window.len() <= HostArch::MAX_JUMP_LEN + HostArch::MAX_INSTRUCTION_LEN);
/// ```
///
/// # Safety
/// The pages covering `target..target + min_len` must be readable.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub unsafe fn code_window<'a, A: X86Family>(
    target: std::ptr::NonNull<u8>,
    min_len: usize,
) -> &'a [u8] {
    use crate::os::{Host, Os, align_up};

    let start = target.as_ptr() as usize;
    let page_end = align_up(start + min_len, Host::page_size());
    let len = (min_len + A::MAX_INSTRUCTION_LEN).min(page_end - start);
    unsafe { std::slice::from_raw_parts(target.as_ptr(), len) }
}

/// Position independent x86 code finds its own address by calling the next
/// instruction, or a `__x86.get_pc_thunk.*` helper, and reading the return
/// address. Relocated as a real call it would see the relocated address, so
/// these calls are emulated with the original one:
/// ```text
/// call next_ip           ->  push original_next_ip
/// call get_pc_thunk.reg  ->  mov reg, original_next_ip
/// ```
/// Returns whether `instr` was one of these.
fn relocate_pc_capture(
    a: &mut CodeAssembler,
    instr: &Instruction,
    options: &RelocateOptions,
) -> Result<bool, RelocateError> {
    if instr.code() != Code::Call_rel32_32 {
        return Ok(false);
    }
    let target = instr.near_branch_target();
    let return_address = instr.next_ip() as u32;

    if target == instr.next_ip() {
        a.add_instruction(Instruction::with1(Code::Pushd_imm32, return_address)?)?;
        return Ok(true);
    }
    if let Some(reg) = pc_thunk_register(target, options) {
        a.add_instruction(Instruction::with2(
            Code::Mov_r32_imm32,
            reg,
            return_address,
        )?)?;
        return Ok(true);
    }
    Ok(false)
}

/// The register loaded by the function at `address` if it is a
/// `__x86.get_pc_thunk.*`:
/// ```text
/// mov reg, [esp]
/// ret
/// ```
fn pc_thunk_register(address: u64, options: &RelocateOptions) -> Option<Register> {
    let mut code = [0u8; 3 + 1];
    if !options.read(address, &mut code) {
        return None;
    }
    let mut decoder = Decoder::with_ip(32, &code, address, DecoderOptions::NONE);
    let (mov, ret) = (decoder.decode(), decoder.decode());

    let loads_return_address = mov.code() == Code::Mov_r32_rm32
        && mov.memory_base() == Register::ESP
        && mov.memory_index() == Register::None
        && mov.memory_displacement32() == 0;
    (loads_return_address && ret.code() == Code::Retnd).then(|| mov.op0_register())
}

/// Rewrite an instruction whose RIP relative memory operand, at `address`,
/// is out of rel32 range of the relocated code. x86_64 only, as x86 has no
/// RIP relative operands. All rewrites preserve every register and flag
/// the original instruction didn't change.
fn relocate_far_memory_operand<A: X86Family>(
    a: &mut CodeAssembler,
    info: &mut InstructionInfoFactory,
    instr: Instruction,
    options: &RelocateOptions,
) -> Result<(), RelocateError> {
    let address = instr.ip_rel_memory_address();
    // The rewrites below rebuild the memory operand and would drop an
    // `fs:`/`gs:` override; the scratch register path keeps it.
    let plain = instr.segment_prefix() == Register::None;

    match instr.code() {
        // `lea reg, [rip+x]` only computes the address, so load it directly:
        //     mov reg, address
        // Operand 0 is the destination register.
        Code::Lea_r64_m => {
            let reg = instr.op0_register();
            a.add_instruction(Instruction::with2(Code::Mov_r64_imm64, reg, address)?)?;
        }

        // `mov reg, [rip+x]` overwrites reg anyway, so use it to hold the address:
        //     mov reg, address
        //     mov reg, [reg]
        // Operand 0 is the destination register.
        Code::Mov_r64_rm64 if plain => {
            let reg = instr.op0_register();
            a.add_instruction(Instruction::with2(Code::Mov_r64_imm64, reg, address)?)?;
            let load = MemoryOperand::with_base(reg);
            a.add_instruction(Instruction::with2(Code::Mov_r64_rm64, reg, load)?)?;
        }

        // `jmp [rip+x]`: jump to the pointer stored at address.
        Code::Jmp_rm64 if plain => emit::jmp_to_pointer_at::<A>(a, address)?,

        // `call [rip+x]`: call the pointer stored at address. `relocate`
        // always emits more after it, as `call_pointer_at` needs.
        Code::Call_rm64 if plain => emit::call_pointer_at::<A>(a, address)?,

        // With a segment override, neither can borrow a register: control
        // leaves before it could be restored.
        Code::Jmp_rm64 | Code::Call_rm64 => return Err(RelocateError::Unsupported(instr.code())),

        // Anything else: borrow a register the instruction doesn't use to
        // hold the address.
        _ => with_scratch_register(a, info, instr, address, options.red_zone)?,
    }

    Ok(())
}

/// Run `instr` with its RIP relative operand replaced by a scratch register
/// holding `address`:
/// ```text
/// lea rsp, [rsp-red_zone]   ; if there is a red zone: step over it
/// push scratch
/// mov scratch, address
/// (instr, using [scratch])
/// pop scratch
/// lea rsp, [rsp+red_zone]
/// ```
/// `lea` is used to move `rsp` as it leaves the flags alone.
fn with_scratch_register(
    a: &mut CodeAssembler,
    info: &mut InstructionInfoFactory,
    mut instr: Instruction,
    address: u64,
    red_zone: u64,
) -> Result<(), RelocateError> {
    let used = info.info(&instr).used_registers();
    let uses = |reg: Register| {
        used.iter()
            .any(|used| used.register().full_register() == reg)
    };

    // Saving the scratch register moves rsp, which would change what an
    // instruction using the stack sees.
    let unsupported = RelocateError::Unsupported(instr.code());
    if uses(Register::RSP) {
        return Err(unsupported);
    }
    let scratch = *SCRATCH_REGISTERS
        .iter()
        .find(|&&reg| !uses(reg))
        .ok_or(unsupported)?;

    instr.set_memory_base(scratch);
    instr.set_memory_displacement64(0);
    instr.set_memory_displ_size(0);

    let red_zone = red_zone as i64;
    if red_zone != 0 {
        a.lea(rsp, qword_ptr(rsp - red_zone))?;
    }
    a.add_instruction(Instruction::with1(Code::Push_r64, scratch)?)?;
    a.add_instruction(Instruction::with2(Code::Mov_r64_imm64, scratch, address)?)?;
    a.add_instruction(instr)?;
    a.add_instruction(Instruction::with1(Code::Pop_r64, scratch)?)?;
    if red_zone != 0 {
        a.lea(rsp, qword_ptr(rsp + red_zone))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests;
