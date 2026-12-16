stubbing
========

[![github-badge]][github-link]
[![crates-badge]][crates]
[![docs-badge]][docs]
![License][license-badge]

[github-badge]: https://img.shields.io/badge/github-pigeonhands/stubbing-rs-8da0cb?style=for-the-badge&labelColor=555555&logo=github
[github-link]: https://github.com/pigeonhands/stubbing-rs
[crates-badge]: https://img.shields.io/crates/v/stubbing.svg?style=for-the-badge&color=fc8d62&logo=rust
[crates]: https://crates.io/crates/stubbing
[docs-badge]: https://img.shields.io/badge/docs.rs-stubbing-66c2a5?style=for-the-badge&labelColor=555555&logo=docs.rs
[docs]: https://docs.rs/stubbing
[license-badge]: https://img.shields.io/crates/l/stubbing.svg?style=for-the-badge

Put generated machine code into memory.

- **`os`**: the host's memory and module primitives behind an `Os` trait (Linux, Windows).
- **`arena`**: executable code arenas that never make running code writable (`DualMappedArena`, `SealedArena`).
- **`patch`**: overwrite live code in this process without making it non-executable.
- **`module`**: load modules and look up their symbols.
- **`stub`**: assemble multi-part code with data slots at its final address, for any supported instruction set on any host.
- **`x86`**: the re-exported x86 assembler and decoder, so you don't depend on `iced-x86` yourself.

## Instruction sets and hosts

The instruction set code is *generated* for is a cargo feature and a type parameter, not the
host: with the `x86` feature (default), `X86` and `X86_64` assemble on every host, so a tool on
aarch64 can produce x86_64 code. `HostArch` names the host's own instruction set for code that
runs in this process.

## Examples

A stub with two code parts and a data slot, placed in an executable arena:

```rust
use stubbing::arch::HostArch;
use stubbing::arena::DualMappedArena;
use stubbing::stub::Stub;
use stubbing::x86::asm::*;

static ARENA: DualMappedArena = DualMappedArena::new();

let mut stub = Stub::<HostArch>::new();
let entry = stub.code_part();
let answer = stub.code_part();
let slot = stub.pointer_to(answer); // data: the address of `answer`

stub.define(entry, move |a, l| {
    a.mov(rax, qword_ptr(l.mem(slot)))?; // load the pointer...
    a.jmp(rax)?;                         // ...and jump to it
    Ok(())
});
stub.define(answer, |a, _| {
    a.mov(eax, 42)?;
    a.ret()?;
    Ok(())
});

let placed = stub.place(&ARENA)?;
let f: extern "C" fn() -> u32 = unsafe { placed.entry_fn() };
assert_eq!(f(), 42);
```

Assemble x86_64 code without executable memory, on any host:

```rust
use stubbing::{arch::X86_64, stub::Stub, x86::asm::*};

let out = Stub::<X86_64>::new()
    .code(|a, _| {
        a.mov(eax, 42)?;
        a.ret()?;
        Ok(())
    })
    .assemble(0x1_4000_2000)?;
assert_eq!(out.bytes(), [0xB8, 42, 0, 0, 0, 0xC3]);
```

Look up a symbol, and redirect it with a reversible patch:

```rust
use stubbing::arch::HostArch;
use stubbing::module::Module;
use stubbing::patch::{DefaultPatcher, Patch};
use stubbing::x86::jump::jump;

extern "C" fn my_cos(_: f64) -> f64 { 42.0 }

static PATCHER: DefaultPatcher = DefaultPatcher::new();

let libm = unsafe { Module::open("libm.so.6")? };
let cos = libm.symbol(c"cos")?.cast::<u8>();
let bytes = jump::<HostArch>(cos.as_ptr() as u64, my_cos as u64)?; // shortest jump that reaches
let mut patch = unsafe { Patch::new(&PATCHER, cos, bytes) };      // remembers the original bytes
unsafe { patch.apply()? };  // calls to cos now run my_cos
unsafe { patch.remove()? }; // and are back to normal
```
