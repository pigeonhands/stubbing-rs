//! Loaded modules (shared objects / DLLs) and their symbols.
//!
//! ```
//! use stubbing::module::Module;
//!
//! # #[cfg(target_os = "linux")] let name = "libc.so.6";
//! # #[cfg(windows)] let name = "kernel32.dll";
//! # #[cfg(target_os = "linux")] let symbol = c"getpid";
//! # #[cfg(windows)] let symbol = c"GetCurrentProcessId";
//! let module = Module::loaded(name).unwrap(); // already loaded: not loaded again
//! let getpid = module.symbol(symbol).unwrap();
//! let getpid: extern "system" fn() -> u32 = unsafe { std::mem::transmute(getpid.as_ptr()) };
//! assert_eq!(getpid(), std::process::id());
//! ```

use std::ffi::{CStr, OsStr, c_void};
use std::ptr::NonNull;

use crate::mem::Result;
use crate::os::{Host, ModuleHandle, Os};

/// A loaded module. Dropping it releases the reference it holds, if any:
/// once a module's last reference is gone it may be unloaded, so pointers
/// into it must not outlive the `Module` they came from.
///
/// [`open`](Module::open) loads a module (or takes another reference to a
/// loaded one); [`loaded`](Module::loaded) only finds one that already is;
/// [`leak`](Module::leak) keeps it loaded for good, so its symbols can be
/// used for the rest of the process.
///
/// ```
/// # fn main() -> Result<(), stubbing::mem::MemoryError> {
/// use stubbing::module::Module;
///
/// # #[cfg(target_os = "linux")]
/// let math = unsafe { Module::open("libm.so.6")? };
/// # #[cfg(windows)]
/// # let math = unsafe { Module::open("msvcrt.dll")? };
/// let sqrt: extern "C" fn(f64) -> f64 =
///     unsafe { std::mem::transmute(math.symbol(c"sqrt")?.as_ptr()) };
/// math.leak(); // `sqrt` stays valid forever
/// assert_eq!(sqrt(9.0), 3.0);
///
/// // A symbol found without keeping a `Module` around.
/// # #[cfg(target_os = "linux")]
/// let (module, symbol) = (c"libc.so.6", c"strlen");
/// # #[cfg(windows)]
/// # let (module, symbol) = (c"msvcrt.dll", c"strlen");
/// let strlen = unsafe { Module::find_symbol(Some(module), symbol)? };
/// let strlen: extern "C" fn(*const std::ffi::c_char) -> usize =
///     unsafe { std::mem::transmute(strlen.as_ptr()) };
/// assert_eq!(strlen(c"hello".as_ptr()), 5);
///
/// // Missing symbols are an error, not a null pointer.
/// assert!(Module::current()?.symbol(c"no_such_symbol_1234").is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Module {
    handle: ModuleHandle,
    /// Whether `handle` holds a reference to release on drop.
    owned: bool,
}

impl Module {
    /// Load `name`: a path, or a name the OS searches for (`libm.so.6`,
    /// `user32.dll`).
    ///
    /// # Safety
    /// Loading a module runs its initialisers, which can do anything.
    pub unsafe fn open(name: impl AsRef<OsStr>) -> Result<Self> {
        let handle = unsafe { Host::open_module(name.as_ref())? };
        Ok(Self {
            handle,
            owned: true,
        })
    }

    /// A module that is already loaded, without loading it.
    pub fn loaded(name: impl AsRef<OsStr>) -> Result<Self> {
        let (handle, owned) = Host::loaded_module(name.as_ref())?;
        Ok(Self { handle, owned })
    }

    /// The main program. On Linux its symbol lookups also search every
    /// globally loaded library.
    pub fn current() -> Result<Self> {
        let (handle, owned) = Host::current_module()?;
        Ok(Self { handle, owned })
    }

    /// The OS handle of the module.
    pub fn handle(&self) -> ModuleHandle {
        self.handle
    }

    /// The address of `symbol` in this module.
    pub fn symbol(&self, symbol: &CStr) -> Result<NonNull<c_void>> {
        Host::module_symbol(self.handle, symbol)
    }

    /// The address of `symbol` in the loaded module named `module`, or in
    /// any loaded module when `module` is `None`, without keeping a `Module`.
    ///
    /// # Safety
    /// On Linux a named module that isn't loaded yet is loaded (and kept),
    /// running its initialisers.
    pub unsafe fn find_symbol(module: Option<&CStr>, symbol: &CStr) -> Result<NonNull<c_void>> {
        unsafe { Host::find_symbol(module, symbol) }
    }

    /// Keep the module loaded for the rest of the process, returning its
    /// handle.
    pub fn leak(self) -> ModuleHandle {
        let handle = self.handle;
        std::mem::forget(self);
        handle
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if self.owned {
            unsafe { Host::close_module(self.handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::MemoryError;

    #[cfg(target_os = "linux")]
    const MATH: &str = "libm.so.6";
    #[cfg(windows)]
    const MATH: &str = "msvcrt.dll";

    #[test]
    fn open_and_call() {
        let math = unsafe { Module::open(MATH).unwrap() };
        let cos = math.symbol(c"cos").unwrap();
        let cos: extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(cos.as_ptr()) };
        assert_eq!(cos(0.0), 1.0);
    }

    #[test]
    fn missing_module_and_symbol() {
        assert!(matches!(
            unsafe { Module::open("definitely-not-a-module-6b1f") },
            Err(MemoryError::CantFindModule(_))
        ));
        assert!(matches!(
            Module::loaded("definitely-not-a-module-6b1f"),
            Err(MemoryError::CantFindModule(_))
        ));
        let math = unsafe { Module::open(MATH).unwrap() };
        assert!(matches!(
            math.symbol(c"definitely_not_a_symbol_6b1f"),
            Err(MemoryError::CantFindSymbol(_))
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn current_finds_global_symbols() {
        assert!(Module::current().unwrap().symbol(c"puts").is_ok());
    }

    #[test]
    fn find_symbol_in_any_module() {
        #[cfg(target_os = "linux")]
        let (module, symbol) = (c"libc.so.6", c"puts");
        #[cfg(windows)]
        let (module, symbol) = (c"kernel32.dll", c"GetTickCount");
        let named = unsafe { Module::find_symbol(Some(module), symbol).unwrap() };
        let loaded = Module::loaded(module.to_str().unwrap()).unwrap();
        assert_eq!(named, loaded.symbol(symbol).unwrap());
        #[cfg(target_os = "linux")]
        assert_eq!(named, unsafe { Module::find_symbol(None, symbol).unwrap() });
    }
}
