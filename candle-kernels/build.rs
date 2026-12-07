//! Compiles the CUDA kernels for the GPU architectures `CMAKE_CUDA_ARCHITECTURES`
//! names, never only the building machine's own card.
//!
//! Each kernel module becomes a fatbin holding machine code for every `-real`
//! entry and PTX for every `-virtual` one, which the driver loads as a whole
//! and picks from: the machine code of the device's architecture where there
//! is one, otherwise the newest PTX the device can compile. The MoE kernels are
//! compiled into `libmoe.a`: the GGUF one for the same list, and the two that
//! multiply with tensor cores (`moe_wmma*.cu`) for the entries of compute
//! capability 8.0 and newer, the oldest they compile for
//! ([`architectures::moe_wmma`]).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "build/architectures.rs"]
mod architectures;

/// The kernel modules, by the name of their source in `src/` and of their
/// constant in `ptx.rs`. Kept in the order of `Id` in `src/lib.rs`.
const MODULES: [&str; 11] = [
    "affine",
    "binary",
    "cast",
    "conv",
    "fill",
    "indexing",
    "quantized",
    "reduce",
    "sort",
    "ternary",
    "unary",
];

/// The MoE kernels, each with whether it multiplies with tensor cores (and so
/// is compiled only for the architectures that have them).
const MOE: [(&str, bool); 3] = [
    ("src/moe/moe_gguf.cu", false),
    ("src/moe/moe_wmma.cu", true),
    ("src/moe/moe_wmma_gguf.cu", true),
];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=build/architectures.rs");
    println!("cargo::rerun-if-env-changed=CMAKE_CUDA_ARCHITECTURES");
    println!("cargo::rerun-if-env-changed=NVCC_CCBIN");
    for dir in ["src", "src/moe"] {
        for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("cannot read {dir}: {e}")) {
            let path = entry.expect("a directory entry").path();
            if matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("cu" | "cuh")
            ) {
                println!("cargo::rerun-if-changed={}", path.display());
            }
        }
    }

    let declared = env::var("CMAKE_CUDA_ARCHITECTURES").unwrap_or_else(|_| {
        panic!(
            "CMAKE_CUDA_ARCHITECTURES is not set: candle-kernels compiles its kernels for exactly the GPU \
             architectures it names, in CMake's syntax (for example `75-real;80-real;86-real;89-real;90`)"
        )
    });
    let architectures = architectures::parse(&declared).unwrap_or_else(|e| panic!("{e}"));
    let gencodes: Vec<String> = architectures.iter().map(|a| a.gencode()).collect();
    let wmma_gencodes: Vec<String> = architectures::moe_wmma(&architectures)
        .unwrap_or_else(|e| panic!("{e}"))
        .iter()
        .map(|a| a.gencode())
        .collect();

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let msvc = env::var("TARGET").expect("TARGET").contains("msvc");
    let jobs: usize = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);

    let common = |command: &mut Command, gencodes: &[String]| {
        command
            .args(gencodes)
            .args(["--default-stream", "per-thread"])
            .arg("--expt-relaxed-constexpr")
            .arg("-std=c++17")
            .arg("-O3");
        if let Ok(ccbin) = env::var("NVCC_CCBIN") {
            command
                .arg("-allow-unsupported-compiler")
                .args(["-ccbin", &ccbin]);
        }
    };

    // The kernel modules, as fatbins the crate embeds.
    let fatbins: Vec<(String, PathBuf)> = MODULES
        .iter()
        .map(|name| (name.to_string(), out_dir.join(format!("{name}.fatbin"))))
        .collect();
    let jobs_list: Vec<(PathBuf, Command)> = fatbins
        .iter()
        .map(|(name, fatbin)| {
            let mut command = Command::new("nvcc");
            command.arg("--fatbin");
            common(&mut command, &gencodes);
            command.arg("-o").arg(fatbin).arg(format!("src/{name}.cu"));
            (PathBuf::from(format!("src/{name}.cu")), command)
        })
        .collect();
    run_all(jobs_list, jobs);

    let mut ptx_rs = String::new();
    for (name, fatbin) in &fatbins {
        ptx_rs.push_str(&format!(
            "pub const {}: &[u8] = include_bytes!({:?});\n",
            name.to_uppercase(),
            fatbin.display().to_string()
        ));
    }
    fs::write(out_dir.join("ptx.rs"), ptx_rs).expect("write ptx.rs");

    // The MoE kernels, as a static library called through FFI.
    let objects: Vec<PathBuf> = MOE
        .iter()
        .map(|(source, _)| {
            let stem = Path::new(source)
                .file_stem()
                .expect("a file name")
                .to_string_lossy();
            out_dir.join(format!("{stem}.o"))
        })
        .collect();
    let jobs_list: Vec<(PathBuf, Command)> = MOE
        .iter()
        .zip(&objects)
        .map(|((source, wmma), object)| {
            let mut command = Command::new("nvcc");
            command.arg("-c");
            common(&mut command, if *wmma { &wmma_gencodes } else { &gencodes });
            if msvc {
                command.arg("-D_USE_MATH_DEFINES");
            } else {
                command.args(["-Xcompiler", "-fPIC"]);
            }
            command.arg("-o").arg(object).arg(source);
            (PathBuf::from(source), command)
        })
        .collect();
    run_all(jobs_list, jobs);
    let mut lib = Command::new("nvcc");
    lib.arg("--lib")
        .arg("-o")
        .arg(out_dir.join("libmoe.a"))
        .args(&objects);
    run(PathBuf::from("libmoe.a"), lib);

    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rustc-link-lib=moe");
    // The MoE library calls the CUDA runtime, so the program links it. Its
    // folder is the toolkit's own: cudarc names no library folder when it
    // loads the CUDA libraries at run time.
    for dir in cuda_library_dirs() {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !msvc {
        println!("cargo:rustc-link-lib=stdc++");
    }
}

/// The CUDA toolkit's library folders: under the root a `CUDA_HOME`, `CUDA_PATH`,
/// `CUDA_ROOT` or `CUDA_TOOLKIT_ROOT_DIR` names, or else the folder above the
/// `nvcc` on `PATH`, those of `lib64`, `lib` and `lib/x64` that exist.
fn cuda_library_dirs() -> Vec<PathBuf> {
    const ROOTS: [&str; 4] = [
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_ROOT",
        "CUDA_TOOLKIT_ROOT_DIR",
    ];
    for variable in ROOTS {
        println!("cargo::rerun-if-env-changed={variable}");
    }
    let mut roots: Vec<PathBuf> = ROOTS
        .iter()
        .filter_map(|v| env::var_os(v))
        .map(PathBuf::from)
        .collect();
    if roots.is_empty() {
        let nvcc = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
        if let Some(bin) = env::var_os("PATH")
            .iter()
            .flat_map(env::split_paths)
            .find(|dir| dir.join(nvcc).is_file())
        {
            roots.extend(bin.parent().map(Path::to_path_buf));
        }
    }
    roots
        .iter()
        .flat_map(|root| ["lib64", "lib", "lib/x64"].map(|sub| root.join(sub)))
        .filter(|dir| dir.is_dir())
        .collect()
}

/// Run the nvcc invocations, at most `jobs` at a time, failing on the first
/// that does not succeed with what it printed.
fn run_all(commands: Vec<(PathBuf, Command)>, jobs: usize) {
    let mut pending = commands.into_iter();
    loop {
        let batch: Vec<(PathBuf, Command)> = pending.by_ref().take(jobs).collect();
        if batch.is_empty() {
            return;
        }
        std::thread::scope(|scope| {
            for (source, command) in batch {
                scope.spawn(move || run(source, command));
            }
        });
    }
}

fn run(what: PathBuf, mut command: Command) {
    let output = command.output().unwrap_or_else(|e| {
        panic!(
            "nvcc could not be started for {}: {e}; the CUDA toolkit's nvcc must be on PATH",
            what.display()
        )
    });
    if !output.status.success() {
        panic!(
            "nvcc failed on {}:\n{command:?}\n\n# stdout\n{}\n\n# stderr\n{}",
            what.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
