//! Reads the constants of an ONNX file: just enough of protobuf, and the ways that the released detector
//! stores numbers. The MD5 of the file is known, so odd files need no care here.

use std::collections::HashMap;
use std::ops::Range;

use anyhow::{bail, ensure, Context, Result};
use half::f16;

pub struct Onnx {
    file: Vec<u8>,
    tensors: HashMap<String, Tensor>,
    /// By the name of their first output.
    nodes: HashMap<String, Node>,
}

#[derive(Default)]
struct Tensor {
    kind: u64,
    shape: Vec<usize>,
    raw: Range<usize>,
}

#[derive(Default)]
struct Node {
    operation: String,
    inputs: Vec<String>,
}

/// A field of a message: its number, and its value or where in the file its bytes are.
enum Value {
    Number(u64),
    Bytes(Range<usize>),
}

/// The fields of the message at `at`.
fn fields(file: &[u8], mut at: Range<usize>) -> Result<Vec<(u64, Value)>> {
    let mut fields = Vec::new();
    while !at.is_empty() {
        let tag = number(file, &mut at)?;
        let size = match tag & 7 {
            0 => {
                fields.push((tag >> 3, Value::Number(number(file, &mut at)?)));
                continue;
            }
            1 => 8,
            2 => number(file, &mut at)?,
            5 => 4,
            _ => bail!("it is no ONNX file"),
        };
        ensure!(size <= at.len() as u64, "it ends too early");
        let end = at.start + size as usize;
        fields.push((tag >> 3, Value::Bytes(at.start..end)));
        at.start = end;
    }
    Ok(fields)
}

fn number(file: &[u8], at: &mut Range<usize>) -> Result<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let byte = file[at.next().context("it ends too early")?];
        value |= u64::from(byte & 127) << shift;
        if byte < 128 {
            return Ok(value);
        }
    }
    bail!("it is no ONNX file")
}

impl Onnx {
    pub fn read(file: Vec<u8>) -> Result<Self> {
        let mut onnx = Self {
            tensors: HashMap::new(),
            nodes: HashMap::new(),
            file,
        };
        for (field, graph) in fields(&onnx.file, 0..onnx.file.len())? {
            let (7, Value::Bytes(graph)) = (field, graph) else {
                continue;
            };
            for part in fields(&onnx.file, graph)? {
                match part {
                    (1, Value::Bytes(node)) => onnx.add_node(node)?,
                    (5, Value::Bytes(tensor)) => {
                        let (name, tensor) = onnx.tensor(tensor)?;
                        onnx.tensors.insert(name, tensor);
                    }
                    _ => {}
                }
            }
        }
        Ok(onnx)
    }

    fn text(&self, at: Range<usize>) -> String {
        String::from_utf8_lossy(&self.file[at]).into_owned()
    }

    fn add_node(&mut self, at: Range<usize>) -> Result<()> {
        let (mut node, mut output, mut constant) = (Node::default(), None, None);
        for field in fields(&self.file, at)? {
            match field {
                (1, Value::Bytes(name)) => node.inputs.push(self.text(name)),
                (2, Value::Bytes(name)) if output.is_none() => output = Some(self.text(name)),
                (4, Value::Bytes(name)) => node.operation = self.text(name),
                (5, Value::Bytes(attribute)) => {
                    for field in fields(&self.file, attribute)? {
                        if let (5, Value::Bytes(tensor)) = field {
                            constant = Some(tensor);
                        }
                    }
                }
                _ => {}
            }
        }
        let output = output.unwrap_or_default();
        match constant {
            Some(tensor) if node.operation == "Constant" => {
                let (_, tensor) = self.tensor(tensor)?;
                self.tensors.insert(output, tensor);
            }
            _ => {
                self.nodes.insert(output, node);
            }
        }
        Ok(())
    }

    fn tensor(&self, at: Range<usize>) -> Result<(String, Tensor)> {
        let (mut name, mut tensor) = (String::new(), Tensor::default());
        for field in fields(&self.file, at)? {
            match field {
                (1, Value::Number(size)) => tensor.shape.push(size as usize),
                (1, Value::Bytes(mut sizes)) => {
                    while !sizes.is_empty() {
                        let size = number(&self.file, &mut sizes)?;
                        tensor.shape.push(size as usize);
                    }
                }
                (2, Value::Number(kind)) => tensor.kind = kind,
                (8, Value::Bytes(at)) => name = self.text(at),
                (9, Value::Bytes(raw)) => tensor.raw = raw,
                _ => {}
            }
        }
        Ok((name, tensor))
    }

    /// A constant as 32-bit floats. The file keeps most of them as 8 bits times a scale.
    pub fn values(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.constant(name)?.0)
    }

    fn constant(&self, name: &str) -> Result<(Vec<f32>, &[usize])> {
        const FLOAT: u64 = 1;
        const INT8: u64 = 3;
        const FLOAT16: u64 = 10;
        if let Some(tensor) = self.tensors.get(name) {
            let raw = &self.file[tensor.raw.clone()];
            let values: Vec<f32> = match tensor.kind {
                FLOAT => raw
                    .as_chunks()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect(),
                INT8 => raw.iter().map(|&byte| f32::from(byte as i8)).collect(),
                FLOAT16 => {
                    let halves = raw.as_chunks().0.iter().map(|&b| f16::from_le_bytes(b));
                    halves.map(f16::to_f32).collect()
                }
                kind => bail!("{name} has numbers of type {kind}"),
            };
            ensure!(
                values.len() == tensor.shape.iter().product::<usize>(),
                "{name} has the wrong size"
            );
            return Ok((values, &tensor.shape));
        }
        let node = self.nodes.get(name).with_context(|| format!("no {name}"))?;
        match (node.operation.as_str(), &node.inputs[..]) {
            ("Cast", [from]) => self.constant(from),
            ("Mul", [values, scales]) => {
                let (mut values, shape) = self.constant(values)?;
                let (scales, scales_shape) = self.constant(scales)?;
                // One scale for each step along one axis
                let axis = scales_shape.iter().position(|&size| size > 1).unwrap_or(0);
                ensure!(
                    scales_shape.len() == shape.len()
                        && scales.len() == scales_shape[axis]
                        && (scales.len() == 1 || scales.len() == shape[axis]),
                    "{name} has scales of an unexpected shape"
                );
                let run: usize = shape[axis + 1..].iter().product();
                for (k, run) in values.chunks_exact_mut(run).enumerate() {
                    let scale = scales[k % scales.len()];
                    run.iter_mut().for_each(|value| *value *= scale);
                }
                Ok((values, shape))
            }
            _ => bail!("{name} is not constant"),
        }
    }

    /// The constant that goes into the node with this output.
    pub fn of(&self, output: &str) -> Result<Vec<f32>> {
        let node = self
            .nodes
            .get(output)
            .with_context(|| format!("no {output}"))?;
        let is_constant = |name: &&String| {
            self.tensors.contains_key(*name)
                || self.nodes.get(*name).is_some_and(|node| {
                    let known =
                        |k: usize| node.inputs.get(k).filter(|&n| self.tensors.contains_key(n));
                    match node.operation.as_str() {
                        "Cast" => known(0).is_some(),
                        "Mul" => known(1).is_some_and(|name| name.ends_with(".scale")),
                        _ => false,
                    }
                })
        };
        let name = node.inputs.iter().find(is_constant);
        self.values(name.with_context(|| format!("nothing constant goes into {output}"))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut value: u64) -> Vec<u8> {
        let mut bytes = vec![];
        while value >= 128 {
            bytes.push(value as u8 | 128);
            value >>= 7;
        }
        bytes.push(value as u8);
        bytes
    }

    fn part(field: u64, content: &[u8]) -> Vec<u8> {
        [
            &varint(field << 3 | 2),
            &varint(content.len() as u64),
            content,
        ]
        .concat()
    }

    fn tensor(name: &str, kind: u8, shape: &[u8], raw: &[u8]) -> Vec<u8> {
        [
            part(1, shape),
            vec![2 << 3, kind],
            part(8, name.as_bytes()),
            part(9, raw),
        ]
        .concat()
    }

    fn node(operation: &str, inputs: &[&str], output: &str) -> Vec<u8> {
        let mut node: Vec<u8> = inputs
            .iter()
            .flat_map(|name| part(1, name.as_bytes()))
            .collect();
        node.extend([part(2, output.as_bytes()), part(4, operation.as_bytes())].concat());
        node
    }

    fn file() -> Vec<u8> {
        let floats = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let half = f16::from_f32(1.5).to_le_bytes();
        let constant = tensor("", 1, &[1], &floats(&[7.0]));
        let constant = [node("Constant", &[], "seven"), part(5, &part(5, &constant))].concat();
        let graph = [
            part(1, &constant),
            part(1, &node("Mul", &["small", "small.scale"], "matrix")),
            part(1, &node("Mul", &["small", "column.scale"], "by column")),
            part(1, &node("Cast", &["half"], "wide")),
            part(1, &node("MatMul", &["photo", "matrix"], "product")),
            part(1, &node("Add", &["product", "wide"], "sum")),
            part(5, &tensor("small", 3, &[2, 2], &[1, 254, 3, 4])),
            part(5, &tensor("small.scale", 1, &[2, 1], &floats(&[0.5, 10.0]))),
            part(
                5,
                &tensor("column.scale", 1, &[1, 2], &floats(&[0.5, 10.0])),
            ),
            part(5, &tensor("half", 10, &[1], &half)),
            part(5, &tensor("short", 1, &[2], &half)),
        ];
        // Something before the graph that is skipped
        [vec![1 << 3, 8], part(7, &graph.concat())].concat()
    }

    #[test]
    fn constants_are_read_in_all_their_forms() {
        let onnx = Onnx::read(file()).unwrap();
        assert_eq!(onnx.values("small").unwrap(), [1.0, -2.0, 3.0, 4.0]);
        assert_eq!(onnx.values("matrix").unwrap(), [0.5, -1.0, 30.0, 40.0]);
        assert_eq!(onnx.values("by column").unwrap(), [0.5, -20.0, 1.5, 40.0]);
        assert_eq!(onnx.values("seven").unwrap(), [7.0]);
        assert_eq!(onnx.of("product").unwrap(), [0.5, -1.0, 30.0, 40.0]);
        assert_eq!(onnx.of("sum").unwrap(), [1.5]);
    }

    #[test]
    fn a_broken_file_is_an_error() {
        let onnx = Onnx::read(file()).unwrap();
        for name in ["short", "product", "nothing"] {
            assert!(onnx.values(name).is_err(), "{name}");
        }
        let file = file();
        assert!(Onnx::read(file[..file.len() - 1].to_vec()).is_err());
        assert!(Onnx::read(b"<html>".to_vec()).is_err());
    }
}
