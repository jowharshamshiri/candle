//! The GPU architectures the kernels are compiled for, read from
//! `CMAKE_CUDA_ARCHITECTURES` in CMake's own syntax, so one declaration serves
//! these kernels and every CMake-built CUDA library linked beside them.
//!
//! Shared by the build script and the crate's tests (`#[path]`).

/// One entry of the list: `86-real` is machine code for compute capability
/// 8.6, `61-virtual` is PTX for 6.1 (compiled by the driver on first use on any
/// GPU of 6.1 or newer), and a bare `90` is both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Architecture {
    pub number: u32,
    pub real: bool,
    pub virtual_: bool,
}

impl Architecture {
    /// The `-gencode` argument that has nvcc emit this entry.
    pub fn gencode(&self) -> String {
        let n = self.number;
        match (self.real, self.virtual_) {
            (true, true) => format!("-gencode=arch=compute_{n},code=[sm_{n},compute_{n}]"),
            (true, false) => format!("-gencode=arch=compute_{n},code=sm_{n}"),
            (false, true) => format!("-gencode=arch=compute_{n},code=compute_{n}"),
            (false, false) => unreachable!("an architecture is real, virtual or both"),
        }
    }
}

/// Parse a `CMAKE_CUDA_ARCHITECTURES` value. Only explicit entries are taken:
/// `native`, `all` and `all-major` name whatever the building machine or
/// toolkit has, which is exactly what a declared list is for avoiding.
pub fn parse(value: &str) -> Result<Vec<Architecture>, String> {
    let mut architectures: Vec<Architecture> = Vec::new();
    for entry in value.split(';').map(str::trim) {
        if entry.is_empty() {
            return Err(format!(
                "CMAKE_CUDA_ARCHITECTURES={value:?} has an empty entry"
            ));
        }
        let (digits, real, virtual_) = match entry.split_once('-') {
            None => (entry, true, true),
            Some((digits, "real")) => (digits, true, false),
            Some((digits, "virtual")) => (digits, false, true),
            Some(_) => {
                return Err(format!(
                    "CMAKE_CUDA_ARCHITECTURES entry {entry:?} is not <number>, <number>-real or <number>-virtual"
                ))
            }
        };
        if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!(
                "CMAKE_CUDA_ARCHITECTURES entry {entry:?} does not name a compute capability \
                 (such as 75 or 86-real); native, all and all-major are not taken"
            ));
        }
        let number: u32 = digits
            .parse()
            .map_err(|e| format!("CMAKE_CUDA_ARCHITECTURES entry {entry:?}: {e}"))?;
        if architectures.iter().any(|a| a.number == number) {
            return Err(format!("CMAKE_CUDA_ARCHITECTURES names {number} twice"));
        }
        architectures.push(Architecture {
            number,
            real,
            virtual_,
        });
    }
    Ok(architectures)
}
