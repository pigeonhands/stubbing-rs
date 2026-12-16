//! Compile-time reflection via [`facet`], for registering stubbing's types
//! with an external consumer such as a scripting runtime or inspector.
//! Enabled by the `reflect` feature.
//!
//! The plain data types derive [`facet::Facet`]:
//! [`Protection`], the stub's
//! [`Part`], [`Ptr`] and
//! [`Assembled`] code, the
//! [`ModuleHandle`](crate::os::ModuleHandle) of a loaded module (on Linux
//! and Windows), and the [`X86`](crate::arch::X86) /
//! [`X86_64`](crate::arch::X86_64) instruction sets (with the `x86`
//! feature). A consumer starts from the shapes in [`roots`] and walks each
//! shape's fields and variants from there.
//!
//! Under this feature [`Protection`] is
//! `#[repr(u8)]`, as facet requires an explicit enum representation, and a
//! [`ModuleHandle`](crate::os::ModuleHandle)'s pointer is
//! [opaque](facet::Opaque).
//!
//! Not reflected: what owns or points at live memory (arenas, patchers,
//! [`Patch`](crate::patch::Patch), [`Module`](crate::module::Module),
//! placed stubs), [`Slot`](crate::stub::Slot) (a typed
//! [`Part`]), and the error types.
//!
//! ```
//! let names: Vec<&str> = stubbing::reflect::roots()
//!     .iter()
//!     .map(|shape| shape.type_identifier)
//!     .collect();
//! assert!(names.contains(&"Protection"));
//! assert!(names.contains(&"Assembled"));
//! ```

use facet::{Facet, Shape};

use crate::mem::Protection;
use crate::stub::{Assembled, Part, Ptr};

/// The shapes of stubbing's entry-point types. Walk each shape's fields and
/// variants to reach every reflected type in the crate.
pub fn roots() -> &'static [&'static Shape] {
    &[
        <Protection as Facet>::SHAPE,
        <Assembled as Facet>::SHAPE,
        <Part as Facet>::SHAPE,
        <Ptr as Facet>::SHAPE,
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        <crate::os::ModuleHandle as Facet>::SHAPE,
        #[cfg(feature = "x86")]
        <crate::arch::X86 as Facet>::SHAPE,
        #[cfg(feature = "x86")]
        <crate::arch::X86_64 as Facet>::SHAPE,
    ]
}
