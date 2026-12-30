#[global_allocator]
static ALLOC: ker::alloc_meter::Counting = ker::alloc_meter::Counting;

/// Stack for the command-line pipeline. Parsing, checking and lowering
/// recurse over the program's nesting; the parser caps nesting depth, and a
/// generous stack keeps every capped program (and long `let` chains) well
/// clear of the limit in debug and release builds alike (review F5/F6).
const CLI_STACK_BYTES: usize = 32 * 1024 * 1024;

fn main() {
    let code = std::thread::Builder::new()
        .name("ker".into())
        .stack_size(CLI_STACK_BYTES)
        .spawn(ker::cli::main)
        .expect("spawn the ker CLI thread")
        .join()
        .unwrap_or(101);
    std::process::exit(code);
}
