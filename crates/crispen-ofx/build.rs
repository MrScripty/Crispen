fn main() {
    println!("cargo:rerun-if-changed=csrc/variadic.c");
    cc::Build::new()
        .file("csrc/variadic.c")
        .std("c99")
        .warnings_into_errors(false)
        .compile("crispen_ofx_variadic");
}
