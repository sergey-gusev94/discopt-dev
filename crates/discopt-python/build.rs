use std::ffi::OsString;
use std::path::{Path, PathBuf};

fn boost_include(
    override_dir: Option<OsString>,
    compiler: &Path,
    conda_prefix: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(path) = override_dir {
        return Some(path.into());
    }
    // The benchmark selects an absolute conda compiler without activation.
    // Its prefix takes precedence over an unrelated ambient CONDA_PREFIX.
    let compiler_include = compiler
        .parent()
        .and_then(Path::parent)
        .map(|p| p.join("include"));
    compiler_include
        .into_iter()
        .chain(conda_prefix.map(|p| PathBuf::from(p).join("include")))
        .find(|p| p.join("boost/multiprecision/cpp_int.hpp").is_file())
}

#[cfg(not(test))]
fn main() {
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .file("lowdim/lowdim.cpp")
        .flag_if_supported("-fno-fast-math")
        .flag_if_supported("-ffp-contract=off");
    if let Some(path) = boost_include(
        std::env::var_os("BOOST_INCLUDEDIR"),
        build.get_compiler().path(),
        std::env::var_os("CONDA_PREFIX"),
    ) {
        println!(
            "cargo:rerun-if-changed={}",
            path.join("boost/version.hpp").display()
        );
        build.include(path);
    }
    build.compile("discopt_lowdim");
    println!("cargo:rerun-if-env-changed=BOOST_INCLUDEDIR");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    for source in [
        "lowdim/lowdim.cpp",
        "lowdim/lowdim.h",
        "lowdim/interval.hpp",
    ] {
        println!("cargo:rerun-if-changed={source}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefix(name: &str, headers: bool) -> PathBuf {
        let root = PathBuf::from(std::env::var_os("LOWDIM_BUILD_TEST_DIR").expect(
            "set LOWDIM_BUILD_TEST_DIR to a scratch directory before rustc --test build.rs",
        ))
        .join(name);
        if headers {
            let header = root.join("include/boost/multiprecision/cpp_int.hpp");
            std::fs::create_dir_all(header.parent().unwrap()).unwrap();
            std::fs::write(header, "").unwrap();
        }
        root
    }

    #[test]
    fn explicit_override_is_not_silently_replaced() {
        let compiler = prefix("override-compiler", true).join("bin/c++");
        let requested = prefix("explicit", false).join("custom-headers");
        assert_eq!(
            boost_include(Some(requested.clone().into()), &compiler, None),
            Some(requested)
        );
    }

    #[test]
    fn selected_compiler_prefix_wins_without_activation() {
        let selected = prefix("selected", true);
        let ambient = prefix("ambient", true);
        assert_eq!(
            boost_include(None, &selected.join("bin/target-c++"), Some(ambient.into())),
            Some(selected.join("include"))
        );
    }

    #[test]
    fn active_environment_is_a_fallback() {
        let selected = prefix("no-compiler-headers", false);
        let active = prefix("active", true);
        assert_eq!(
            boost_include(None, &selected.join("bin/c++"), Some(active.clone().into())),
            Some(active.join("include"))
        );
        assert_eq!(
            boost_include(None, Path::new("c++"), Some(active.clone().into())),
            Some(active.join("include"))
        );
    }

    #[test]
    fn missing_prefix_headers_leave_normal_compiler_search() {
        let selected = prefix("missing-selected", false);
        let ambient = prefix("missing-ambient", false);
        assert_eq!(
            boost_include(None, &selected.join("bin/c++"), Some(ambient.into())),
            None
        );
    }
}
