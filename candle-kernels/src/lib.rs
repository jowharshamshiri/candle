/// Each kernel module as a fatbin: machine code and PTX for the architectures
/// `CMAKE_CUDA_ARCHITECTURES` named when the crate was built (see `build.rs`).
mod fatbin {
    include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Id {
    Affine,
    Binary,
    Cast,
    Conv,
    Fill,
    Indexing,
    Quantized,
    Reduce,
    Sort,
    Ternary,
    Unary,
}

pub const ALL_IDS: [Id; 11] = [
    Id::Affine,
    Id::Binary,
    Id::Cast,
    Id::Conv,
    Id::Fill,
    Id::Indexing,
    Id::Quantized,
    Id::Reduce,
    Id::Sort,
    Id::Ternary,
    Id::Unary,
];

pub struct Module {
    index: usize,
    image: &'static [u8],
}

impl Module {
    pub fn index(&self) -> usize {
        self.index
    }

    /// The module's fatbin, as `cuModuleLoadData` takes it.
    pub fn image(&self) -> &'static [u8] {
        self.image
    }
}

const fn module_index(id: Id) -> usize {
    let mut i = 0;
    while i < ALL_IDS.len() {
        if ALL_IDS[i] as u32 == id as u32 {
            return i;
        }
        i += 1;
    }
    panic!("id not found")
}

macro_rules! mdl {
    ($cst:ident, $id:ident) => {
        pub const $cst: Module = Module {
            index: module_index(Id::$id),
            image: fatbin::$cst,
        };
    };
}

mdl!(AFFINE, Affine);
mdl!(BINARY, Binary);
mdl!(CAST, Cast);
mdl!(CONV, Conv);
mdl!(FILL, Fill);
mdl!(INDEXING, Indexing);
mdl!(QUANTIZED, Quantized);
mdl!(REDUCE, Reduce);
mdl!(SORT, Sort);
mdl!(TERNARY, Ternary);
mdl!(UNARY, Unary);

pub mod ffi;

#[cfg(test)]
#[path = "../build/architectures.rs"]
mod architectures;

#[cfg(test)]
mod tests {
    use super::architectures::{parse, Architecture};

    #[test]
    fn each_entry_kind_becomes_its_gencode() {
        let parsed = parse("61-virtual;86-real;90").unwrap();
        assert_eq!(
            parsed,
            vec![
                Architecture {
                    number: 61,
                    real: false,
                    virtual_: true
                },
                Architecture {
                    number: 86,
                    real: true,
                    virtual_: false
                },
                Architecture {
                    number: 90,
                    real: true,
                    virtual_: true
                },
            ]
        );
        let gencodes: Vec<String> = parsed.iter().map(|a| a.gencode()).collect();
        assert_eq!(
            gencodes,
            vec![
                "-gencode=arch=compute_61,code=compute_61",
                "-gencode=arch=compute_86,code=sm_86",
                "-gencode=arch=compute_90,code=[sm_90,compute_90]",
            ]
        );
    }

    #[test]
    fn a_list_that_names_no_explicit_architecture_is_refused() {
        for value in [
            "",
            "native",
            "all",
            "all-major",
            "86;",
            "86-sass",
            "sm_86",
            "86;86-real",
        ] {
            assert!(parse(value).is_err(), "{value:?} was taken");
        }
    }
}
