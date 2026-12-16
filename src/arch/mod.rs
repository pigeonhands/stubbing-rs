//! Instruction sets that code can be generated for.
//!
//! The instruction set being *generated* is picked by cargo feature and type
//! parameter, not by the host: with the `x86` feature, [`X86`] and [`X86_64`]
//! exist on every host, so an aarch64 tool can assemble x86_64 code too.
//! [`HostArch`] names the host's own instruction set, for code that runs in
//! this process, when its feature is enabled.
//!
//! ```
//! # #[cfg(feature = "x86")] {
//! use stubbing::arch::{Arch, X86, X86_64};
//! assert_eq!(X86_64::BITNESS, 64);
//! assert!(X86::in_near_range(0x1000, 0xFFFF_0000)); // rel32 wraps on x86
//! assert!(!X86_64::in_near_range(0, 0x1_0000_0000));
//! # }
//! ```

use std::fmt::Debug;

/// How far a rel32 operand reaches, less 1MB of slack so that code placed
/// right after an in-range address is also in range.
#[allow(dead_code)] // unused without an x86 feature or host
pub(crate) const REL32_REACH: usize = 0x7FF0_0000;

#[cfg(feature = "x86")]
mod x86;
#[cfg(feature = "x86")]
pub use x86::{X86, X86_64};

/// The host's instruction set: for code that runs in this process, such as
/// stubs placed with [`Stub::place`](crate::stub::Stub::place).
///
/// ```
/// use stubbing::arch::{Arch, HostArch};
///
/// assert_eq!(HostArch::POINTER_SIZE, size_of::<usize>());
/// # #[cfg(target_arch = "x86_64")]
/// assert_eq!(HostArch::NAME, "x86_64");
/// # #[cfg(target_arch = "x86")]
/// # assert_eq!(HostArch::NAME, "x86");
/// ```
#[cfg(all(feature = "x86", target_arch = "x86_64"))]
pub type HostArch = X86_64;
/// The host's instruction set: for code that runs in this process, such as
/// stubs placed with [`Stub::place`](crate::stub::Stub::place).
///
/// ```
/// use stubbing::arch::{Arch, HostArch};
///
/// assert_eq!(HostArch::POINTER_SIZE, size_of::<usize>());
/// # #[cfg(target_arch = "x86_64")]
/// assert_eq!(HostArch::NAME, "x86_64");
/// # #[cfg(target_arch = "x86")]
/// # assert_eq!(HostArch::NAME, "x86");
/// ```
#[cfg(all(feature = "x86", target_arch = "x86"))]
pub type HostArch = X86;

/// An instruction set code can be generated for.
///
/// Implemented by zero-sized marker types; code generic over it adapts to
/// the instruction set's pointer size and branch reach:
///
/// ```
/// use stubbing::arch::{Arch, X86, X86_64};
///
/// /// Whether `to` can be reached from `from`, or the gap in bytes.
/// fn reach<A: Arch>(from: u64, to: u64) -> Result<(), u64> {
///     if A::in_near_range(from, to) { Ok(()) } else { Err(from.abs_diff(to)) }
/// }
///
/// assert_eq!(reach::<X86_64>(0x1000, 0x7FFF_0000_0000), Err(0x7FFE_FFFF_F000));
/// assert_eq!(reach::<X86>(0x1000, 0xFFFF_0000), Ok(()));
/// assert_eq!((X86::POINTER_SIZE, X86_64::POINTER_SIZE), (4, 8));
/// ```
pub trait Arch: Copy + Debug + Default + Send + Sync + 'static {
    /// A short name, e.g. `"x86_64"`.
    const NAME: &'static str;
    /// Bits in an address: 32 or 64.
    const BITNESS: u32;
    /// Bytes in a pointer.
    const POINTER_SIZE: usize = (Self::BITNESS / 8) as usize;

    /// Whether code at `from` can reach `to` with the instruction set's
    /// short (relative) branches and data references.
    fn in_near_range(from: u64, to: u64) -> bool;
}
