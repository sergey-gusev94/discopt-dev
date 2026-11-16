fn main() {
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .file("lowdim/lowdim.cpp")
        .flag_if_supported("-fno-fast-math")
        .flag_if_supported("-ffp-contract=off");
    if let Some(path) = std::env::var_os("BOOST_INCLUDEDIR") {
        build.include(path);
    }
    build.compile("discopt_lowdim");
    println!("cargo:rerun-if-env-changed=BOOST_INCLUDEDIR");
    for source in [
        "lowdim/lowdim.cpp",
        "lowdim/lowdim.h",
        "lowdim/interval.hpp",
    ] {
        println!("cargo:rerun-if-changed={source}");
    }
}
