//! Assemble multi-part code with data slots at its final address.
//!
//! A [`Stub`] is a sequence of *parts*: code parts, filled in by closures
//! that drive the instruction set's assembler, and data slots. Parts can
//! refer to each other through [`Labels`], and the whole stub is assembled
//! for the address it will live at — by [`Stub::assemble`] for any address,
//! or [`Stub::place`] into an executable [`CodeArena`](crate::arena::CodeArena),
//! which re-assembles if the arena offers a different address.
//!
//! The instruction set is a type parameter: anything implementing
//! [`Backend`]. With the `x86` feature, [`X86`](crate::arch::X86) and
//! [`X86_64`](crate::arch::X86_64) are backends on every host.
//!
//! ```
//! use stubbing::arch::X86_64;
//! use stubbing::stub::Stub;
//! use stubbing::x86::asm::*;
//!
//! let mut stub = Stub::<X86_64>::new();
//! let entry = stub.code_part();
//! let target = stub.data(0x1234_5678_u64);
//! stub.define(entry, move |a, l| {
//!     a.jmp(qword_ptr(l.mem(target)))?; // jmp [rip + target]
//!     Ok(())
//! });
//!
//! // Assembling needs no executable memory, and works on any host.
//! let out = stub.assemble(0x7000_0000).unwrap();
//! assert_eq!(out.addr(entry), 0x7000_0000);
//! assert_eq!(out.part(target), 0x1234_5678_u64.to_le_bytes());
//! ```

use std::cell::Cell;
use std::marker::PhantomData;
use std::ops::Index;

use crate::arch::Arch;
use crate::error::Error;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod placed;
#[cfg(feature = "x86")]
mod x86;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use placed::Placed;

/// Most assembly passes before a stub's layout is declared unstable.
const MAX_PASSES: usize = 8;

/// An instruction set's assembler, as [`Stub`] drives it.
///
/// [`X86`](crate::arch::X86) and [`X86_64`](crate::arch::X86_64) implement
/// it with the iced-x86 `CodeAssembler`. Code generic over the backend can
/// build stubs for any instruction set, such as a table of pointers:
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::{X86, X86_64};
/// use stubbing::stub::{Backend, Ptr, Stub};
///
/// fn pointer_table<A: Backend>(entries: &[u64], at: u64) -> stubbing::Result<Vec<u8>> {
///     let mut stub = Stub::<A>::new();
///     for &entry in entries {
///         stub.data(Ptr(entry));
///     }
///     Ok(stub.assemble(at)?.into_bytes())
/// }
///
/// assert_eq!(pointer_table::<X86>(&[1, 2], 0x1000)?, [1, 0, 0, 0, 2, 0, 0, 0]);
/// assert_eq!(pointer_table::<X86_64>(&[1, 2], 0x1000)?.len(), 16);
///
/// // The backend can also be driven by hand.
/// let mut a = X86_64::new_assembler()?;
/// X86_64::emit_bytes(&mut a, &[0xC3])?;
/// let (code, _labels) = X86_64::assemble(&mut a, 0x1000, &[])?;
/// assert_eq!(code, [0xC3]);
/// # Ok(())
/// # }
/// ```
pub trait Backend: Arch {
    /// The assembler part closures are given.
    type Assembler;
    /// A position in the assembler's code.
    type Label: Copy;

    /// A new, empty assembler.
    fn new_assembler() -> Result<Self::Assembler, Error>;
    /// A label that is not yet at any position.
    fn create_label(a: &mut Self::Assembler) -> Self::Label;
    /// Put `label` at the current position. Nothing need follow it (a part
    /// can be empty), and what follows may be labelled too.
    fn set_label(a: &mut Self::Assembler, label: &mut Self::Label) -> Result<(), Error>;
    /// Emit raw bytes.
    fn emit_bytes(a: &mut Self::Assembler, bytes: &[u8]) -> Result<(), Error>;
    /// Encode everything emitted to run at `ip`, returning the code and the
    /// address of each of `labels`.
    fn assemble(
        a: &mut Self::Assembler,
        ip: u64,
        labels: &[Self::Label],
    ) -> Result<(Vec<u8>, Vec<u64>), Error>;
}

/// A part of a stub: code or a data slot.
///
/// Returned by [`Stub::code_part`]; reserve parts before defining them, so
/// each can refer to the others through [`Labels`]. Use one to look up where
/// the part ended up in the [`Assembled`] (or [`Placed`]) stub.
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::X86_64;
/// use stubbing::stub::{Part, Stub};
/// use stubbing::x86::asm::*;
///
/// let mut stub = Stub::<X86_64>::new();
/// let entry: Part = stub.code_part();
/// let helper: Part = stub.code_part();
/// stub.define(entry, move |a, l| {
///     a.call(l[helper])?; // refers to a part defined later
///     a.ret()?;
///     Ok(())
/// });
/// stub.define(helper, |a, _| {
///     a.mov(eax, 1)?;
///     a.ret()?;
///     Ok(())
/// });
///
/// let out = stub.assemble(0x1000)?;
/// assert_eq!(out.offset(entry), 0);
/// assert_eq!(out.addr(helper), 0x1006); // call rel32 (5) + ret (1)
/// # Ok(())
/// # }
/// ```
#[cfg_attr(feature = "reflect", derive(facet::Facet))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Part(usize);

/// A data slot holding a `T`. Usable anywhere a [`Part`] is.
///
/// Returned by [`Stub::data`] and [`Stub::pointer_to`]. The type keeps
/// later writes ([`Placed::write`]) the same width as the slot.
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::X86_64;
/// use stubbing::stub::{Slot, Stub};
/// use stubbing::x86::asm::*;
///
/// let mut stub = Stub::<X86_64>::new();
/// let entry = stub.code_part();
/// let calls: Slot<u64> = stub.data(0_u64);
/// stub.define(entry, move |a, l| {
///     a.inc(qword_ptr(l.mem(calls)))?; // count calls in the slot
///     a.ret()?;
///     Ok(())
/// });
/// assert_eq!(stub.data_len(calls), 8);
///
/// let out = stub.assemble(0x1000)?;
/// assert_eq!(out.part(calls), [0; 8]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Slot<T>(Part, PhantomData<fn() -> T>);

impl<T> Clone for Slot<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Slot<T> {}

/// Anything that names a part: a [`Part`] or a [`Slot`].
///
/// Take `impl AsPart` to accept either:
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::X86_64;
/// use stubbing::stub::{AsPart, Assembled, Stub};
///
/// fn describe(out: &Assembled, part: impl AsPart) -> String {
///     format!("{:#x}: {} bytes", out.addr(part.part()), out.part(part).len())
/// }
///
/// let mut stub = Stub::<X86_64>::new();
/// let code = stub.code_part();
/// stub.define(code, |a, _| Ok(a.ret()?));
/// let slot = stub.data(7_u32);
///
/// let out = stub.assemble(0x1000)?;
/// assert_eq!(describe(&out, code), "0x1000: 1 bytes");
/// assert_eq!(describe(&out, slot), "0x1001: 4 bytes");
/// # Ok(())
/// # }
/// ```
pub trait AsPart {
    /// The part named.
    fn part(&self) -> Part;
}

impl AsPart for Part {
    fn part(&self) -> Part {
        *self
    }
}

impl<T> AsPart for Slot<T> {
    fn part(&self) -> Part {
        self.0
    }
}

/// A pointer-sized value: 4 bytes on 32-bit instruction sets, 8 on 64-bit.
///
/// Use it for slots holding addresses, so the same code builds stubs for
/// either width.
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::{X86, X86_64};
/// use stubbing::stub::{Ptr, Stub};
///
/// let mut stub = Stub::<X86>::new();
/// let slot = stub.data(Ptr(0x1234_5678));
/// assert_eq!(stub.assemble(0)?.part(slot), [0x78, 0x56, 0x34, 0x12]);
///
/// let mut stub = Stub::<X86_64>::new();
/// let slot = stub.data(Ptr(0x1234_5678));
/// assert_eq!(stub.assemble(0)?.part(slot).len(), 8);
/// # Ok(())
/// # }
/// ```
#[cfg_attr(feature = "reflect", derive(facet::Facet))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ptr(pub u64);

/// A value a data slot can hold.
///
/// Implemented for the fixed-width integers and [`Ptr`]. Implement it to
/// put your own values in slots:
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::X86_64;
/// use stubbing::stub::{SlotValue, Stub};
///
/// /// A pair of 16-bit values, packed into 4 bytes.
/// #[derive(Clone, Copy)]
/// struct Pair(u16, u16);
///
/// impl SlotValue for Pair {
///     fn to_bytes(self, _pointer_size: usize) -> stubbing::Result<Vec<u8>> {
///         Ok([self.0.to_le_bytes(), self.1.to_le_bytes()].concat())
///     }
/// }
///
/// let mut stub = Stub::<X86_64>::new();
/// let pair = stub.data(Pair(1, 2));
/// assert_eq!(stub.assemble(0)?.part(pair), [1, 0, 2, 0]);
/// # Ok(())
/// # }
/// ```
pub trait SlotValue: Copy {
    /// The value as little-endian bytes, for an instruction set whose
    /// pointers are `pointer_size` bytes.
    fn to_bytes(self, pointer_size: usize) -> Result<Vec<u8>, Error>;
}

macro_rules! slot_value {
    ($($ty:ty),*) => {$(
        impl SlotValue for $ty {
            fn to_bytes(self, _pointer_size: usize) -> Result<Vec<u8>, Error> {
                Ok(self.to_le_bytes().to_vec())
            }
        }
    )*};
}
slot_value!(u8, u16, u32, u64, i8, i16, i32, i64);

impl SlotValue for Ptr {
    fn to_bytes(self, pointer_size: usize) -> Result<Vec<u8>, Error> {
        let bytes = self.0.to_le_bytes();
        if bytes[pointer_size..].iter().any(|&byte| byte != 0) {
            return Err(Error::SlotOverflow {
                value: self.0,
                width: pointer_size,
            });
        }
        Ok(bytes[..pointer_size].to_vec())
    }
}

/// Emits a code part.
type Emit<'f, A, E> = Box<dyn Fn(&mut <A as Backend>::Assembler, &Labels<A>) -> Result<(), E> + 'f>;

enum Item<'f, A: Backend, E> {
    Code(Option<Emit<'f, A, E>>),
    Data(Vec<u8>),
    /// A data value too wide for its slot, reported when assembling.
    Overflow {
        value: u64,
        width: usize,
    },
    PointerTo(Part),
}

/// Where every part of a stub is, for part closures to refer to.
///
/// Index it with a part for its label (`l[part]`, for branches), use
/// [`mem`](Labels::mem) for a memory operand reading a data slot, or
/// [`addr`](Labels::addr) for a part's absolute address.
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::X86;
/// use stubbing::stub::Stub;
/// use stubbing::x86::asm::*;
///
/// let mut stub = Stub::<X86>::new();
/// let entry = stub.code_part();
/// let done = stub.code_part();
/// let value = stub.data(5_u32);
/// stub.define(entry, move |a, l| {
///     a.mov(eax, dword_ptr(l.mem(value)))?; // memory operand for a slot
///     a.test(eax, eax)?;
///     a.jz(l[done])?; // label of a part, for branches
///     a.mov(ecx, l.addr(value) as u32)?; // absolute address of a part
///     Ok(())
/// });
/// stub.define(done, |a, _| Ok(a.ret()?));
///
/// let out = stub.assemble(0x40_0000)?;
/// let addr = (out.addr(value) as u32).to_le_bytes();
/// assert!(out.part(entry).ends_with(&addr)); // the `mov ecx` immediate
/// # Ok(())
/// # }
/// ```
pub struct Labels<A: Backend> {
    labels: Vec<A::Label>,
    addrs: Vec<u64>,
    base: u64,
    used_addr: Cell<bool>,
}

impl<A: Backend> Labels<A> {
    /// The absolute address of `part`.
    ///
    /// Using it makes the stub assemble again once the address is known, so
    /// it must not change the length of what is emitted by much: in
    /// practice, use it for immediates and absolute memory operands.
    pub fn addr(&self, part: impl AsPart) -> u64 {
        self.used_addr.set(true);
        self.addrs[part.part().0]
    }

    /// The address the stub is being assembled at.
    pub fn base(&self) -> u64 {
        self.base
    }
}

impl<A: Backend, P: AsPart> Index<P> for Labels<A> {
    type Output = A::Label;

    fn index(&self, part: P) -> &A::Label {
        &self.labels[part.part().0]
    }
}

/// A stub assembled at an address: its bytes and where each part is.
///
/// Returned by [`Stub::assemble`]. Copy the bytes anywhere (another
/// process, a file) to run at [`ip`](Assembled::ip).
///
/// ```
/// # fn main() -> stubbing::Result<()> {
/// use stubbing::arch::X86_64;
/// use stubbing::stub::Stub;
/// use stubbing::x86::asm::*;
///
/// let mut stub = Stub::<X86_64>::new();
/// let entry = stub.code_part();
/// let answer = stub.data(42_u32);
/// stub.define(entry, move |a, l| {
///     a.mov(eax, dword_ptr(l.mem(answer)))?;
///     a.ret()?;
///     Ok(())
/// });
///
/// let out = stub.assemble(0x7000_0000)?;
/// assert_eq!(out.ip(), 0x7000_0000);
/// assert_eq!(out.offset(answer), 7); // mov eax, [rip+1] (6) + ret (1)
/// assert_eq!(out.addr(answer), 0x7000_0007);
/// assert_eq!(out.part(answer), 42_u32.to_le_bytes());
/// assert_eq!(out.bytes().len(), 11);
/// let bytes: Vec<u8> = out.into_bytes();
/// # let _ = bytes;
/// # Ok(())
/// # }
/// ```
#[cfg_attr(feature = "reflect", derive(facet::Facet))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assembled {
    ip: u64,
    bytes: Vec<u8>,
    offsets: Vec<usize>,
}

impl Assembled {
    /// The address the stub was assembled to run at.
    pub fn ip(&self) -> u64 {
        self.ip
    }

    /// The whole stub's bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The stub's bytes, owned.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// The address of `part`.
    pub fn addr(&self, part: impl AsPart) -> u64 {
        self.ip + self.offset(part) as u64
    }

    /// The offset of `part` from the start of the stub.
    pub fn offset(&self, part: impl AsPart) -> usize {
        self.offsets[part.part().0]
    }

    /// The bytes of `part`.
    pub fn part(&self, part: impl AsPart) -> &[u8] {
        &self.bytes[self.range(part)]
    }

    fn range(&self, part: impl AsPart) -> std::ops::Range<usize> {
        let index = part.part().0;
        let end = self
            .offsets
            .get(index + 1)
            .copied()
            .unwrap_or(self.bytes.len());
        self.offsets[index]..end
    }
}

/// Code and data, assembled together for the address they will live at.
/// See the [module docs](self).
///
/// `E` is the error part closures return; it must be able to hold this
/// crate's [`Error`], and is what [`assemble`](Stub::assemble) and
/// [`place`](Stub::place) return.
///
/// ```
/// use stubbing::arch::X86_64;
/// use stubbing::stub::Stub;
/// use stubbing::x86::asm::*;
///
/// #[derive(Debug)]
/// enum MyError {
///     NoTarget,
///     Stubbing(stubbing::Error),
/// }
/// impl From<stubbing::Error> for MyError {
///     fn from(err: stubbing::Error) -> Self {
///         MyError::Stubbing(err)
///     }
/// }
/// impl From<IcedError> for MyError {
///     fn from(err: IcedError) -> Self {
///         MyError::Stubbing(err.into())
///     }
/// }
///
/// let target: Option<u64> = None;
/// let stub = Stub::<X86_64, MyError>::new()
///     .near(0x7000_0000) // place within rel32 reach of this, if possible
///     .code(move |a, _| {
///         a.jmp(target.ok_or(MyError::NoTarget)?)?;
///         Ok(())
///     });
/// assert!(matches!(stub.assemble(0x7000_0000), Err(MyError::NoTarget)));
/// ```
pub struct Stub<'f, A: Backend, E = Error> {
    items: Vec<Item<'f, A, E>>,
    near: Option<u64>,
}

impl<'f, A: Backend, E: From<Error>> Default for Stub<'f, A, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'f, A: Backend, E: From<Error>> Stub<'f, A, E> {
    /// An empty stub.
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            near: None,
        }
    }

    /// Prefer placing the stub within near-branch range of `addr`.
    pub fn near(mut self, addr: u64) -> Self {
        self.near = Some(addr);
        self
    }

    /// Add a code part emitted by `emit`, builder style. The first part is
    /// the stub's entry.
    pub fn code(
        mut self,
        emit: impl Fn(&mut A::Assembler, &Labels<A>) -> Result<(), E> + 'f,
    ) -> Self {
        let part = self.code_part();
        self.define(part, emit);
        self
    }

    /// Reserve a code part, to be filled in by [`define`](Stub::define).
    /// Reserving parts first lets them refer to each other.
    pub fn code_part(&mut self) -> Part {
        self.push(Item::Code(None))
    }

    /// Set the code of `part`. It must emit something, and may be run more
    /// than once (once per assembly pass and address tried).
    pub fn define(
        &mut self,
        part: Part,
        emit: impl Fn(&mut A::Assembler, &Labels<A>) -> Result<(), E> + 'f,
    ) {
        self.items[part.0] = Item::Code(Some(Box::new(emit)));
    }

    /// Add a data slot holding `value`.
    ///
    /// A [`Ptr`] too wide for the instruction set is reported by
    /// [`assemble`](Stub::assemble).
    pub fn data<T: SlotValue>(&mut self, value: T) -> Slot<T> {
        let item = match value.to_bytes(A::POINTER_SIZE) {
            Ok(bytes) => Item::Data(bytes),
            Err(Error::SlotOverflow { value, width }) => Item::Overflow { value, width },
            Err(_) => unreachable!("slot values only fail by overflowing"),
        };
        Slot(self.push(item), PhantomData)
    }

    /// Add a pointer-sized data slot holding the address of `part`.
    pub fn pointer_to(&mut self, part: impl AsPart) -> Slot<Ptr> {
        Slot(self.push(Item::PointerTo(part.part())), PhantomData)
    }

    /// The width in bytes of a data slot.
    pub fn data_len<T>(&self, slot: Slot<T>) -> usize {
        match &self.items[slot.0.0] {
            Item::Data(bytes) => bytes.len(),
            Item::PointerTo(_) | Item::Overflow { .. } => A::POINTER_SIZE,
            Item::Code(_) => 0,
        }
    }

    fn push(&mut self, item: Item<'f, A, E>) -> Part {
        self.items.push(item);
        Part(self.items.len() - 1)
    }

    /// Assemble the stub to run at `ip`. Works for any instruction set on
    /// any host: no executable memory is involved.
    pub fn assemble(&self, ip: u64) -> Result<Assembled, E> {
        let mut addrs = vec![ip; self.items.len()];
        let needs_addrs = self
            .items
            .iter()
            .any(|item| matches!(item, Item::PointerTo(_)));

        for _ in 0..MAX_PASSES {
            let (bytes, new_addrs, used_addr) = self.assemble_pass(ip, &addrs)?;
            let settled = new_addrs == addrs || !(needs_addrs || used_addr);
            if settled {
                let offsets = new_addrs.iter().map(|&addr| (addr - ip) as usize).collect();
                return Ok(Assembled { ip, bytes, offsets });
            }
            addrs = new_addrs;
        }
        Err(Error::UnstableLayout(MAX_PASSES).into())
    }

    /// One pass, with parts assumed to be at `addrs`. Returns the code, where
    /// the parts actually ended up, and whether any code used an address.
    fn assemble_pass(&self, ip: u64, addrs: &[u64]) -> Result<(Vec<u8>, Vec<u64>, bool), E> {
        let mut a = A::new_assembler()?;
        let labels = Labels::<A> {
            labels: (0..self.items.len())
                .map(|_| A::create_label(&mut a))
                .collect(),
            addrs: addrs.to_vec(),
            base: ip,
            used_addr: Cell::new(false),
        };

        let mut placed = labels.labels.clone();
        for (index, item) in self.items.iter().enumerate() {
            A::set_label(&mut a, &mut placed[index])?;
            match item {
                Item::Code(Some(emit)) => emit(&mut a, &labels)?,
                Item::Code(None) => return Err(Error::UndefinedPart(index).into()),
                Item::Data(bytes) => A::emit_bytes(&mut a, bytes)?,
                &Item::Overflow { value, width } => {
                    return Err(Error::SlotOverflow { value, width }.into());
                }
                Item::PointerTo(part) => {
                    let bytes = Ptr(addrs[part.0]).to_bytes(A::POINTER_SIZE)?;
                    A::emit_bytes(&mut a, &bytes)?;
                }
            }
        }

        let (bytes, new_addrs) = A::assemble(&mut a, ip, &placed)?;
        Ok((bytes, new_addrs, labels.used_addr.get()))
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests;
