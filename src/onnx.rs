//! Minimal ONNX protobuf reader (just the fields this engine needs), pure Rust via prost.
use anyhow::{bail, Context, Result};
use prost::Message;
use std::collections::HashMap;

#[derive(Clone, PartialEq, Message)]
pub struct ModelProto {
    #[prost(message, optional, tag = "7")]
    pub graph: Option<GraphProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct GraphProto {
    #[prost(message, repeated, tag = "1")]
    pub node: Vec<NodeProto>,
    #[prost(message, repeated, tag = "5")]
    pub initializer: Vec<TensorProto>,
    #[prost(message, repeated, tag = "11")]
    pub input: Vec<ValueInfo>,
    #[prost(message, repeated, tag = "12")]
    pub output: Vec<ValueInfo>,
}

#[derive(Clone, PartialEq, Message)]
pub struct NodeProto {
    #[prost(string, repeated, tag = "1")]
    pub input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    pub output: Vec<String>,
    #[prost(string, tag = "3")]
    pub name: String,
    #[prost(string, tag = "4")]
    pub op_type: String,
    #[prost(message, repeated, tag = "5")]
    pub attribute: Vec<AttributeProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct AttributeProto {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(float, tag = "2")]
    pub f: f32,
    #[prost(int64, tag = "3")]
    pub i: i64,
    #[prost(bytes = "vec", tag = "4")]
    pub s: Vec<u8>,
    #[prost(message, optional, tag = "5")]
    pub t: Option<TensorProto>,
    #[prost(float, repeated, tag = "7")]
    pub floats: Vec<f32>,
    #[prost(int64, repeated, tag = "8")]
    pub ints: Vec<i64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TensorProto {
    #[prost(int64, repeated, tag = "1")]
    pub dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    pub data_type: i32,
    #[prost(float, repeated, tag = "4")]
    pub float_data: Vec<f32>,
    #[prost(int32, repeated, tag = "5")]
    pub int32_data: Vec<i32>,
    #[prost(int64, repeated, tag = "7")]
    pub int64_data: Vec<i64>,
    #[prost(string, tag = "8")]
    pub name: String,
    #[prost(bytes = "vec", tag = "9")]
    pub raw_data: Vec<u8>,
    #[prost(double, repeated, tag = "10")]
    pub double_data: Vec<f64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct ValueInfo {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "2")]
    pub r#type: Option<TypeProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TypeProto {
    #[prost(message, optional, tag = "1")]
    pub tensor_type: Option<TensorTypeProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TensorTypeProto {
    #[prost(int32, tag = "1")]
    pub elem_type: i32,
    #[prost(message, optional, tag = "2")]
    pub shape: Option<ShapeProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct ShapeProto {
    #[prost(message, repeated, tag = "1")]
    pub dim: Vec<DimProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct DimProto {
    #[prost(int64, optional, tag = "1")]
    pub dim_value: Option<i64>,
    #[prost(string, optional, tag = "2")]
    pub dim_param: Option<String>,
}

/// A constant tensor: shape plus values as f32 and (for integer tensors) i64.
#[derive(Clone, Debug)]
pub struct Const {
    pub shape: Vec<usize>,
    pub f: Vec<f32>,
    pub i: Vec<i64>,
}

pub fn decode_tensor(t: &TensorProto) -> Result<Const> {
    let shape: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    let raw = &t.raw_data;
    let (f, i): (Vec<f32>, Vec<i64>) = match t.data_type {
        1 => {
            let f = if !raw.is_empty() {
                raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            } else { t.float_data.clone() };
            (f, vec![])
        }
        7 => {
            let i: Vec<i64> = if !raw.is_empty() {
                raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
            } else { t.int64_data.clone() };
            (i.iter().map(|&v| v as f32).collect(), i)
        }
        6 => {
            let i: Vec<i64> = if !raw.is_empty() {
                raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()
            } else { t.int32_data.iter().map(|&v| v as i64).collect() };
            (i.iter().map(|&v| v as f32).collect(), i)
        }
        11 => {
            let d: Vec<f64> = if !raw.is_empty() {
                raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
            } else { t.double_data.clone() };
            (d.iter().map(|&v| v as f32).collect(), vec![])
        }
        dt => bail!("tensor {}: unsupported data type {dt}", t.name),
    };
    Ok(Const { shape, f, i })
}

pub struct Model {
    pub nodes: Vec<NodeProto>,
    pub consts: HashMap<String, Const>,
    pub inputs: Vec<(String, Vec<usize>)>,
    pub outputs: Vec<String>,
}

pub fn load(path: &str) -> Result<Model> {
    let bytes = std::fs::read(path).with_context(|| format!("read {path}"))?;
    let m = ModelProto::decode(&bytes[..]).context("parse ONNX protobuf")?;
    let g = m.graph.context("ONNX file has no graph")?;
    let mut consts = HashMap::new();
    for t in &g.initializer { consts.insert(t.name.clone(), decode_tensor(t)?); }
    let mut nodes = Vec::new();
    for n in g.node {
        if n.op_type == "Constant" {
            let t = n.attribute.iter().find_map(|a| a.t.clone()).context("Constant node without tensor")?;
            consts.insert(n.output[0].clone(), decode_tensor(&t)?);
        } else {
            nodes.push(n);
        }
    }
    let inputs = g.input.iter().filter(|v| !consts.contains_key(&v.name)).map(|v| {
        let dims = v.r#type.as_ref().and_then(|t| t.tensor_type.as_ref()).and_then(|t| t.shape.as_ref())
            .map(|s| s.dim.iter().map(|d| d.dim_value.unwrap_or(1).max(1) as usize).collect()).unwrap_or_default();
        (v.name.clone(), dims)
    }).collect();
    let outputs = g.output.iter().map(|v| v.name.clone()).collect();
    Ok(Model { nodes, consts, inputs, outputs })
}

impl NodeProto {
    pub fn attr(&self, name: &str) -> Option<&AttributeProto> { self.attribute.iter().find(|a| a.name == name) }
    pub fn ai(&self, name: &str, default: i64) -> i64 { self.attr(name).map(|a| a.i).unwrap_or(default) }
    pub fn ints(&self, name: &str) -> Vec<i64> { self.attr(name).map(|a| a.ints.clone()).unwrap_or_default() }
    pub fn astr(&self, name: &str) -> String { self.attr(name).map(|a| String::from_utf8_lossy(&a.s).into_owned()).unwrap_or_default() }
}
