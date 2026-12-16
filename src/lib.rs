#![cfg_attr(docsrs, feature(doc_cfg))]
// facet's derive brings in an identifier `ʄ`, which (on nightly) makes every
// variable named `f` a "confusable" warning.
#![cfg_attr(feature = "reflect", allow(confusable_idents))]
#![warn(missing_docs)]
//! Put generated machine code into memory.
//!
//! `stubbing` is the layer under function hooking and native-call tooling:
//! it gets executable memory without ever making running code writable,
//! assembles multi-part code (code plus the data it reads) for the address
//! it will live at, overwrites live code safely, finds symbols in loaded
//! modules, and moves x86 instructions to a new address. It is shared by
//! the `hooking` and `native` crates, and usable on its own.
//!
//! # Layers
//!
//! From the bottom up:
//!
//! - [`os`]: the host's memory and module primitives behind the [`os::Os`]
//!   trait, implemented for Linux and Windows; [`os::Host`] is the current one.
//! - [`mem`]: page [`Protection`](mem::Protection), and
//!   [`ProtectGuard`](mem::ProtectGuard) to change it for a scope.
//! - [`arch`]: the instruction sets code can be generated for ([`arch::X86`],
//!   [`arch::X86_64`]) and [`arch::HostArch`], the host's own.
//! - [`arena`]: [`CodeArena`](arena::CodeArena)s place code in executable
//!   memory, never changing the protection of code that may be running
//!   ([`DualMappedArena`](arena::DualMappedArena),
//!   [`SealedArena`](arena::SealedArena)).
//! - [`patch`]: [`PatchWriter`](patch::PatchWriter)s overwrite live code
//!   without making it non-executable; [`Patch`](patch::Patch) applies and
//!   removes the same bytes any number of times.
//! - [`module`]: [`Module`](module::Module) loads modules and looks up their
//!   symbols.
//! - [`stub`]: [`Stub`](stub::Stub) assembles code parts and data slots
//!   together, for any supported instruction set, and places them in an arena.
//! - [`x86`]: the re-exported x86 assembler and decoder, plus helpers that
//!   emit common sequences, encode the shortest jump, and relocate
//!   instructions.
//!
//! # Target instruction set vs. host
//!
//! The instruction set code is *generated for* is a cargo feature and a type
//! parameter, not the host. With the `x86` feature (the default),
//! [`arch::X86`] and [`arch::X86_64`] exist on every host, so
//! `Stub::<X86_64>::assemble` and the [`x86`] helpers produce x86_64 code
//! even on an aarch64 machine: assembling never touches executable memory.
//!
//! Only code that runs *in this process* is tied to the host:
//! [`arch::HostArch`] names the host's instruction set (on x86 and x86_64
//! hosts), [`os::Host`] its operating system, and [`os`], [`arena`] and
//! [`module`] exist on Linux and Windows. [`patch`] and
//! [`Stub::place`](stub::Stub::place) also need an x86 host.
//!
//! # Features
//!
//! - `x86` (default): the [`arch::X86`] / [`arch::X86_64`] instruction sets,
//!   their [`stub`] backend, and the [`x86`] module. Builds on any host.
//! - `x86-format`: the Intel syntax formatter
//!   (`stubbing::x86::iced::IntelFormatter`), for disassembling x86 code.
//! - `reflect`: derive `facet::Facet` on the plain data types, for
//!   reflection-based consumers such as scripting runtimes; start from
//!   `reflect::roots()`.
//!
//! # Limitations
//!
//! - **`fork`:** on Linux, [`DualMappedArena`](arena::DualMappedArena)
//!   chunks and pages swapped by [`AliasPatcher`](patch::AliasPatcher) are
//!   shared memory (memfd). A forked child shares them with its parent: code
//!   either places, and patches either makes through an `AliasPatcher`, are
//!   seen by both.
//! - **Shadow stacks (CET):** on x86_64,
//!   [`x86::emit::jmp_to_pointer_at`] and
//!   [`x86::emit::call_pointer_at`] (used by [`x86::relocate`] for indirect
//!   jumps and calls whose pointer is out of reach) jump with `ret`, which a
//!   hardware shadow stack rejects.
//! - **Unwinding:** placed code has no unwind information. Exceptions (SEH
//!   or C++), `longjmp` and backtraces that walk through it may not get
//!   past it, mostly on Windows x64.
//!
//! # Example: raw bytes into an arena
//!
//! [`arena::place`] hands `assemble` the address the code will run at (for
//! position dependent code) and returns where it ended up.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use stubbing::arena::{self, DefaultArena};
//!
//! static ARENA: DefaultArena = DefaultArena::new();
//!
//! let code = arena::place(&ARENA, None, |_at| -> stubbing::Result<Vec<u8>> {
//!     Ok(vec![0xB8, 42, 0, 0, 0, 0xC3]) // mov eax, 42; ret
//! })?;
//! let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(code.as_ptr()) };
//! assert_eq!(f(), 42);
//! # Ok(())
//! # }
//! ```
//!
//! # Example: a multi-part stub with a data slot
//!
//! Parts are reserved first so they can refer to each other, then defined
//! with closures that drive the assembler. A placed stub's data slots can
//! be rewritten while it is live.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use stubbing::arch::HostArch;
//! use stubbing::arena::DualMappedArena;
//! use stubbing::stub::Stub;
//! use stubbing::x86::asm::*;
//!
//! static ARENA: DualMappedArena = DualMappedArena::new();
//!
//! let mut stub = Stub::<HostArch>::new();
//! let entry = stub.code_part();
//! let tail = stub.code_part();
//! let answer = stub.data(42_u32); // a 4 byte data slot
//!
//! stub.define(entry, move |a, l| {
//!     a.jmp(l[tail])?; // branch to another part
//!     Ok(())
//! });
//! stub.define(tail, move |a, l| {
//!     a.mov(eax, dword_ptr(l.mem(answer)))?; // read the slot
//!     a.ret()?;
//!     Ok(())
//! });
//!
//! let placed = stub.place(&ARENA)?;
//! let f: extern "C" fn() -> u32 = unsafe { placed.entry_fn() };
//! assert_eq!(f(), 42);
//!
//! unsafe { placed.write(answer, 7)? };
//! assert_eq!(f(), 7);
//! # Ok(())
//! # }
//! ```
//!
//! # Example: x86_64 code on any host
//!
//! [`Stub::assemble`](stub::Stub::assemble) needs no executable memory, so
//! this runs the same on an x86, x86_64 or aarch64 host.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use stubbing::arch::X86_64;
//! use stubbing::stub::Stub;
//! use stubbing::x86::asm::*;
//!
//! let out = Stub::<X86_64>::new()
//!     .code(|a, _| {
//!         a.mov(eax, 42)?;
//!         a.ret()?;
//!         Ok(())
//!     })
//!     .assemble(0x1_4000_2000)?;
//! assert_eq!(out.bytes(), [0xB8, 42, 0, 0, 0, 0xC3]);
//! # Ok(())
//! # }
//! ```
//!
//! # Example: patching live code
//!
//! A [`Patch`](patch::Patch) remembers the bytes it overwrites, so it can be
//! applied and removed. Here a function of our own is redirected to another
//! with a jump from [`x86::jump`].
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::hint::black_box;
//! use std::ptr::NonNull;
//!
//! use stubbing::arch::HostArch;
//! use stubbing::patch::{DefaultPatcher, Patch};
//! use stubbing::x86::jump::jump;
//!
//! #[inline(never)]
//! extern "C" fn original() -> u32 {
//!     black_box(1)
//! }
//! extern "C" fn replacement() -> u32 {
//!     2
//! }
//!
//! static PATCHER: DefaultPatcher = DefaultPatcher::new();
//!
//! let target = NonNull::new(original as *mut u8).unwrap();
//! let detour = replacement as *const () as u64;
//! let jmp = jump::<HostArch>(target.as_ptr() as u64, detour)?;
//! let mut patch = unsafe { Patch::new(&PATCHER, target, jmp) };
//!
//! let call = black_box(original as extern "C" fn() -> u32);
//! unsafe { patch.apply()? };
//! assert_eq!(call(), 2); // `original` now jumps to `replacement`
//! unsafe { patch.remove()? };
//! assert_eq!(call(), 1);
//! # Ok(())
//! # }
//! ```
//!
//! # Example: looking up a symbol
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use stubbing::module::Module;
//!
//! # #[cfg(target_os = "linux")]
//! let libm = unsafe { Module::open("libm.so.6")? };
//! # #[cfg(windows)]
//! # let libm = unsafe { Module::open("msvcrt.dll")? };
//! let cos = libm.symbol(c"cos")?;
//! let cos: extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(cos.as_ptr()) };
//! assert_eq!(cos(0.0), 1.0);
//! # Ok(())
//! # }
//! ```
//!
//! # Example: relocating code into a trampoline
//!
//! [`x86::relocate::relocate`] copies the first instructions of a function
//! somewhere else, followed by a jump back to the rest. With the start of
//! the function patched (as above), calling the copy still runs the
//! original: this is how a hook calls the function it hooked.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::hint::black_box;
//! use std::ptr::NonNull;
//!
//! use stubbing::arch::HostArch;
//! use stubbing::arena::DefaultArena;
//! use stubbing::patch::{DefaultPatcher, Patch};
//! use stubbing::stub::Stub;
//! use stubbing::x86::jump::jump;
//! use stubbing::x86::relocate::{RelocateOptions, code_window, relocate};
//!
//! #[inline(never)]
//! extern "C" fn original(x: u32) -> u32 {
//!     black_box(x) * 2
//! }
//! extern "C" fn replacement(_: u32) -> u32 {
//!     0
//! }
//!
//! static ARENA: DefaultArena = DefaultArena::new();
//! static PATCHER: DefaultPatcher = DefaultPatcher::new();
//!
//! let target = NonNull::new(original as *mut u8).unwrap();
//! let from = target.as_ptr() as u64;
//! let jmp = jump::<HostArch>(from, replacement as *const () as u64)?;
//! let overwritten = jmp.len();
//!
//! // The code the jump overwrites, moved into a trampoline.
//! let code = unsafe { code_window::<HostArch>(target, overwritten) };
//! let trampoline = Stub::<HostArch>::new()
//!     .near(from) // keep the jump back (and any relative operand) in reach
//!     .code(move |a, l| {
//!         let options = unsafe { RelocateOptions::host() };
//!         relocate::<HostArch>(a, code, from, l.base(), overwritten, &options)?;
//!         Ok(())
//!     })
//!     .place(&ARENA)?;
//! let call_original: extern "C" fn(u32) -> u32 = unsafe { trampoline.entry_fn() };
//!
//! let mut patch = unsafe { Patch::new(&PATCHER, target, jmp) };
//! unsafe { patch.apply()? };
//! let hooked = black_box(original as extern "C" fn(u32) -> u32);
//! assert_eq!(hooked(21), 0); // runs `replacement`
//! assert_eq!(call_original(21), 42); // runs the original's code
//! unsafe { patch.remove()? };
//! # Ok(())
//! # }
//! ```

pub mod arch;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod arena;
pub mod error;
pub mod mem;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod module;
// Only code that runs in this process needs an OS implementation;
// assembling code for any `arch` works on every host.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod os;
// Patching spins entering threads on an x86 `jmp $`, so it needs an x86 host.
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86", target_arch = "x86_64")
))]
pub mod patch;
#[cfg(feature = "reflect")]
pub mod reflect;
pub mod stub;
#[cfg(feature = "x86")]
pub mod x86;

pub use error::{Error, Result};
