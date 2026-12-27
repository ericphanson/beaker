//! Runs one of beaker's models in tract, an inference engine in Rust. `tract.html` calls these functions.
//!
//! The page writes the ONNX file and the input into buffers from `allocate`, and reads the outputs, one after another, at `output`.
#![allow(clippy::missing_safety_doc, static_mut_refs)]
use std::io::Cursor;
use std::slice::from_raw_parts;
use std::sync::Arc;
use tract_onnx::prelude::*;

type Model = Arc<TypedRunnableModel>;

static mut MODEL: Option<Model> = None;
static mut SIDE: usize = 0;
static mut OUTPUT: Vec<f32> = Vec::new();
static mut ERROR: String = String::new();

#[no_mangle]
pub extern "C" fn allocate(bytes: usize) -> *mut u32 {
    Vec::leak(vec![0; bytes.div_ceil(4)]).as_mut_ptr()
}

fn read(file: &[u8], side: usize) -> TractResult<Model> {
    let model = tract_onnx::onnx()
        .with_ignore_output_shapes(true)
        .model_for_read(&mut Cursor::new(file))?
        .with_input_fact(0, f32::fact([1, 3, side, side]).into())?;
    // The species model also takes the place and the day
    let model = match model.input_outlets()?.len() {
        1 => model,
        _ => model.with_input_fact(1, f32::fact([1, 3]).into())?,
    };
    model.into_optimized()?.into_runnable()
}

fn infer(model: &Model, image: &[f32], side: usize) -> TractResult<Vec<f32>> {
    let mut inputs = tvec!(Tensor::from_shape(&[1, 3, side, side], image)?.into_tvalue());
    if model.model().input_outlets()?.len() > 1 {
        inputs.push(Tensor::from_shape(&[1, 3], &[f32::NAN; 3])?.into_tvalue());
    }
    let mut values = Vec::new();
    for output in model.run(inputs)?.iter() {
        let output = output.cast_to::<f32>()?;
        values.extend(output.try_as_plain_ram()?.as_slice::<f32>()?);
    }
    Ok(values)
}

/// Returns 0 if it fails; the message is then at `error`.
#[no_mangle]
pub unsafe extern "C" fn load(file: *const u8, bytes: usize, side: usize) -> usize {
    SIDE = side;
    match read(from_raw_parts(file, bytes), side) {
        Ok(model) => MODEL = Some(model),
        Err(error) => {
            ERROR = format!("{error:#}");
            return 0;
        }
    }
    1
}

/// Returns the number of values in all outputs together, or 0 if it fails.
#[no_mangle]
pub unsafe extern "C" fn run(image: *const f32) -> usize {
    let image = from_raw_parts(image, 3 * SIDE * SIDE);
    match infer(MODEL.as_ref().unwrap(), image, SIDE) {
        Ok(values) => OUTPUT = values,
        Err(error) => {
            ERROR = format!("{error:#}");
            return 0;
        }
    }
    OUTPUT.len()
}

#[no_mangle]
pub unsafe extern "C" fn output() -> *const f32 {
    OUTPUT.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn error() -> *const u8 {
    ERROR.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn error_length() -> usize {
    ERROR.len()
}
