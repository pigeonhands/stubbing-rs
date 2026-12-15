#![warn(missing_docs)]
//! Put generated machine code into memory.
//!
//! - [`os`]: the host's memory and module primitives, behind the [`os::Os`] trait.
//! - [`mem`]: page protection and an RAII guard for changing it.
//! - [`arch`]: instruction sets code can be generated for (by feature, on any host).
//! - [`arena`]: places code in executable memory, never making running code writable.
//! - [`patch`]: overwrites live code in this process without making it non-executable.
//! - [`module`]: loads modules and looks up their symbols.
//! - [`stub`]: assembles multi-part code with data slots at its final address.
//! - [`x86`]: the re-exported x86 assembler and decoder.
//!
//! # Features
//! - `x86` (default): the x86 / x86_64 instruction sets and their assembler.
//! - `x86-format`: the Intel syntax formatter, for disassembly.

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
pub mod stub;
#[cfg(feature = "x86")]
pub mod x86;

pub use error::{Error, Result};
