#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{bail, ensure, Result};

/// The metadata of an ONNX file. ONNX Runtime would read all of the model for it.
pub fn metadata(path: &Path) -> Result<HashMap<String, String>> {
    /// A field of a message, with its bytes unless `wanted` is another.
    fn field(file: &mut (impl Read + Seek), wanted: u64) -> Result<Option<(u64, Vec<u8>)>> {
        let mut first = [0];
        if file.read(&mut first)? == 0 {
            return Ok(None);
        }
        file.seek(SeekFrom::Current(-1))?;
        let tag = number(file)?;
        let size = match tag & 7 {
            0 => {
                number(file)?;
                return Ok(Some((tag >> 3, vec![])));
            }
            1 => 8,
            2 => number(file)?,
            5 => 4,
            _ => bail!("it is no ONNX file"),
        };
        let mut bytes = Vec::new();
        if tag >> 3 == wanted {
            let read = file.take(size).read_to_end(&mut bytes)?;
            ensure!(read as u64 == size, "it ends too early");
        } else {
            file.seek(SeekFrom::Current(size.try_into()?))?;
        }
        Ok(Some((tag >> 3, bytes)))
    }

    fn number(file: &mut impl Read) -> Result<u64> {
        let (mut value, mut byte) = (0, [0]);
        for shift in (0..64).step_by(7) {
            file.read_exact(&mut byte)?;
            value |= u64::from(byte[0] & 127) << shift;
            if byte[0] < 128 {
                return Ok(value);
            }
        }
        bail!("it is no ONNX file")
    }

    const METADATA: u64 = 14;
    let mut file = BufReader::new(File::open(path)?);
    let mut metadata = HashMap::new();
    while let Some((id, entry)) = field(&mut file, METADATA)? {
        if id == METADATA {
            let mut entry = std::io::Cursor::new(entry);
            let mut text = [String::new(), String::new()];
            for (wanted, text) in (1..).zip(&mut text) {
                if let Some((_, bytes)) = field(&mut entry, wanted)? {
                    *text = String::from_utf8(bytes)?;
                }
            }
            let [key, value] = text;
            metadata.insert(key, value);
        }
    }
    Ok(metadata)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::tests::{node, onnx, tensor, FLOAT};
    use std::fs;

    #[test]
    fn metadata_is_read_without_onnx_runtime() {
        let shape = [Some(1); 4];
        let file = onnx(
            &[node("Relu", "photo", "map", &[])],
            &[tensor("photo", FLOAT, &shape)],
            &[tensor("map", FLOAT, &shape)],
            &[("beaker.classes", "bird,tête"), ("empty", "")],
        );
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.onnx");
        fs::write(&path, &file).unwrap();
        let read = metadata(&path).unwrap();
        assert_eq!(read["beaker.classes"], "bird,tête");
        assert_eq!((read["empty"].as_str(), read.len()), ("", 2));
        fs::write(&path, &file[..file.len() - 3]).unwrap();
        assert!(metadata(&path).is_err());
    }
}
