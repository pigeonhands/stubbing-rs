#![cfg(feature = "reflect")]
//! The `reflect` feature derives `facet::Facet` on stubbing's data types, and
//! `reflect::roots()` covers them.

use facet::Facet;
use stubbing::mem::Protection;
use stubbing::stub::{Assembled, Part, Ptr};

fn assert_facet<'a, T: Facet<'a>>() {}

#[test]
fn data_types_are_reflected() {
    assert_facet::<Protection>();
    assert_facet::<Part>();
    assert_facet::<Ptr>();
    assert_facet::<Assembled>();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    assert_facet::<stubbing::os::ModuleHandle>();
    #[cfg(feature = "x86")]
    {
        assert_facet::<stubbing::arch::X86>();
        assert_facet::<stubbing::arch::X86_64>();
    }
}

#[test]
fn roots_are_exposed() {
    let names: Vec<&str> = stubbing::reflect::roots()
        .iter()
        .map(|shape| shape.type_identifier)
        .collect();
    for expected in ["Protection", "Assembled", "Part", "Ptr"] {
        assert!(names.contains(&expected), "{expected} not in roots");
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    assert!(names.contains(&"ModuleHandle"));
    #[cfg(feature = "x86")]
    assert!(names.contains(&"X86") && names.contains(&"X86_64"));
}
