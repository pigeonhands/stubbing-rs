use std::ffi::{CStr, OsStr, c_void};
use std::mem::MaybeUninit;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::NonNull;

use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleHandleA, GetModuleHandleW, GetProcAddress, LoadLibraryW,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP, FILE_MAP_EXECUTE, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE,
    MEM_RESERVE, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFileEx,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    UnmapViewOfFile, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::ProcessStatus::K32EnumProcessModules;
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::{DualMapping, ModuleHandle, Os, near_candidates};
use crate::mem::{MemoryError, Protection, Result};

// A multiple of the 64KB allocation granularity.
const NEAR_STEP: usize = 1 << 20;

const PROTECTIONS: [(Protection, u32); 5] = [
    (Protection::NoAccess, PAGE_NOACCESS),
    (Protection::Read, PAGE_READONLY),
    (Protection::ReadWrite, PAGE_READWRITE),
    (Protection::ReadExecute, PAGE_EXECUTE_READ),
    (Protection::ReadWriteExecute, PAGE_EXECUTE_READWRITE),
];

/// Windows: VirtualAlloc / file mappings for memory, LoadLibrary for modules.
///
/// [`Host`](super::Host) on Windows.
///
/// ```
/// use stubbing::module::Module;
/// use stubbing::os::{Host, Os, Windows};
///
/// assert_eq!(Windows::page_size(), Host::page_size());
/// let tick = unsafe { Windows::find_symbol(Some(c"kernel32.dll"), c"GetTickCount").unwrap() };
/// let kernel32 = Module::loaded("kernel32.dll").unwrap();
/// assert_eq!(tick, kernel32.symbol(c"GetTickCount").unwrap());
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Windows;

fn to_native(protection: Protection) -> u32 {
    match protection {
        Protection::Native(native) => native as u32,
        protection => PROTECTIONS
            .iter()
            .find(|(p, _)| *p == protection)
            .map(|&(_, native)| native)
            .expect("every protection has a native value"),
    }
}

fn from_native(native: u32) -> Protection {
    PROTECTIONS
        .iter()
        .find(|(_, n)| *n == native)
        .map(|&(protection, _)| protection)
        .unwrap_or(Protection::Native(native as usize))
}

/// Try `map` at addresses moving outwards from `near`, then anywhere.
fn map_near(
    near: Option<usize>,
    mut map: impl FnMut(*const c_void) -> *mut c_void,
) -> Option<NonNull<u8>> {
    // Null lets the system choose an address.
    let mut candidates = near
        .into_iter()
        .flat_map(|near| near_candidates(near, NEAR_STEP))
        .chain([0]);
    candidates.find_map(|candidate| NonNull::new(map(candidate as *const c_void).cast()))
}

unsafe fn map_view(
    mapping: &OwnedHandle,
    access: FILE_MAP,
    len: usize,
    addr: *const c_void,
) -> *mut c_void {
    let mapping = mapping.as_raw_handle();
    unsafe { MapViewOfFileEx(mapping, access, 0, 0, len, addr).Value }
}

fn to_wide(name: &OsStr) -> Vec<u16> {
    name.encode_wide().chain([0]).collect()
}

fn module_error(name: &OsStr) -> MemoryError {
    MemoryError::CantFindModule(name.to_string_lossy().into_owned())
}

fn symbol_error(symbol: &CStr) -> MemoryError {
    MemoryError::CantFindSymbol(symbol.to_str().unwrap_or("<invalid-symbol-name>").into())
}

/// Every module loaded in this process, the main program first.
fn loaded_modules() -> Vec<HMODULE> {
    let process = unsafe { GetCurrentProcess() };
    let mut modules: Vec<HMODULE> = vec![std::ptr::null_mut(); 256];
    loop {
        let size = (modules.len() * size_of::<HMODULE>()) as u32;
        let mut needed = 0u32;
        let ok = unsafe { K32EnumProcessModules(process, modules.as_mut_ptr(), size, &mut needed) };
        if ok == 0 {
            return Vec::new();
        }
        let count = needed as usize / size_of::<HMODULE>();
        if count <= modules.len() {
            modules.truncate(count);
            return modules;
        }
        // More modules than room (some may have loaded meanwhile): retry.
        modules.resize(count + 16, std::ptr::null_mut());
    }
}

fn proc_address(module: *mut c_void, symbol: &CStr) -> Result<NonNull<c_void>> {
    let address = unsafe { GetProcAddress(module, symbol.as_ptr().cast()) };
    address
        .and_then(|address| NonNull::new(address as *mut c_void))
        .ok_or_else(|| symbol_error(symbol))
}

impl Os for Windows {
    fn page_size() -> usize {
        let mut system_info = MaybeUninit::<SYSTEM_INFO>::uninit();
        unsafe {
            GetSystemInfo(system_info.as_mut_ptr());
            system_info.assume_init().dwPageSize as usize
        }
    }

    unsafe fn alloc(
        len: usize,
        protection: Protection,
        near: Option<usize>,
    ) -> Result<NonNull<u8>> {
        let allocation = MEM_COMMIT | MEM_RESERVE;
        map_near(near, |addr| unsafe {
            VirtualAlloc(addr, len, allocation, to_native(protection))
        })
        .ok_or(MemoryError::CantAllocate)
    }

    unsafe fn free(ptr: NonNull<u8>, _len: usize) {
        unsafe { VirtualFree(ptr.as_ptr().cast(), 0, MEM_RELEASE) };
    }

    unsafe fn protect(ptr: NonNull<u8>, len: usize, protection: Protection) -> Result<()> {
        let mut old_protection = 0u32;
        let success = unsafe {
            VirtualProtect(
                ptr.as_ptr().cast(),
                len,
                to_native(protection),
                &mut old_protection,
            )
        };
        if success == 0 {
            return Err(MemoryError::CantSetMemoryProtection(ptr.as_ptr() as usize));
        }
        Ok(())
    }

    fn query_protection(ptr: NonNull<u8>) -> Result<Protection> {
        let mut info = MaybeUninit::<MEMORY_BASIC_INFORMATION>::uninit();
        let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
        if unsafe { VirtualQuery(ptr.as_ptr().cast(), info.as_mut_ptr(), size) } == 0 {
            return Err(MemoryError::CantQueryProtection(ptr.as_ptr() as usize));
        }
        Ok(from_native(unsafe { info.assume_init() }.Protect))
    }

    unsafe fn dual_map(len: usize, near: Option<usize>) -> Result<DualMapping> {
        let (size_high, size_low) = ((len as u64 >> 32) as u32, len as u32);
        let mapping = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_EXECUTE_READWRITE,
                size_high,
                size_low,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(MemoryError::CantMapMemory);
        }
        let mapping = unsafe { OwnedHandle::from_raw_handle(mapping) };

        let rw = unsafe { map_view(&mapping, FILE_MAP_WRITE, len, std::ptr::null()) };
        let rw = NonNull::new(rw.cast::<u8>()).ok_or(MemoryError::CantMapMemory)?;

        // The executable view is mapped with write access too, then protected
        // down to read/execute: code never runs from a writable page, but a
        // `ProtectPatcher` may still raise it while patching. (A view mapped
        // without write access can never be made writable.)
        let rx = map_near(near, |addr| unsafe {
            map_view(&mapping, FILE_MAP_WRITE | FILE_MAP_EXECUTE, len, addr)
        });
        let unmap = |view: NonNull<u8>| unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: view.as_ptr().cast(),
            })
        };
        let Some(rx) = rx else {
            unmap(rw);
            return Err(MemoryError::CantMapMemory);
        };
        if let Err(error) = unsafe { Self::protect(rx, len, Protection::ReadExecute) } {
            unmap(rx);
            unmap(rw);
            return Err(error);
        }

        // The views keep the memory alive after `mapping` is closed.
        Ok(DualMapping { rw, rx, len })
    }

    unsafe fn flush_icache(ptr: NonNull<u8>, len: usize) {
        unsafe { FlushInstructionCache(GetCurrentProcess(), ptr.as_ptr().cast(), len) };
    }

    unsafe fn open_module(name: &OsStr) -> Result<ModuleHandle> {
        let wide = to_wide(name);
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        NonNull::new(handle)
            .map(ModuleHandle)
            .ok_or_else(|| module_error(name))
    }

    fn loaded_module(name: &OsStr) -> Result<(ModuleHandle, bool)> {
        // GetModuleHandle takes no reference, so there is nothing to close.
        let wide = to_wide(name);
        let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
        NonNull::new(handle)
            .map(|handle| (ModuleHandle(handle), false))
            .ok_or_else(|| module_error(name))
    }

    fn current_module() -> Result<(ModuleHandle, bool)> {
        let handle = unsafe { GetModuleHandleW(std::ptr::null()) };
        NonNull::new(handle)
            .map(|handle| (ModuleHandle(handle), false))
            .ok_or_else(|| MemoryError::CantFindModule("<main program>".into()))
    }

    unsafe fn close_module(module: ModuleHandle) {
        unsafe { FreeLibrary(module.0.as_ptr()) };
    }

    fn module_symbol(module: ModuleHandle, symbol: &CStr) -> Result<NonNull<c_void>> {
        proc_address(module.0.as_ptr(), symbol)
    }

    unsafe fn find_symbol(module: Option<&CStr>, symbol: &CStr) -> Result<NonNull<c_void>> {
        let Some(module) = module else {
            // GetProcAddress(NULL, ..) only searches the main program; look
            // through every loaded module instead.
            return loaded_modules()
                .into_iter()
                .find_map(|module| proc_address(module, symbol).ok())
                .ok_or_else(|| symbol_error(symbol));
        };
        let handle = unsafe { GetModuleHandleA(module.as_ptr().cast()) };
        if handle.is_null() {
            return Err(MemoryError::CantFindModule(
                module.to_str().unwrap_or("<invalid-module-name>").into(),
            ));
        }
        proc_address(handle, symbol)
    }
}
