use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use candle_onnx::onnx::{self, GraphProto, ModelProto, TensorProto};
use candle_onnx::onnx::attribute_proto::AttributeType;
use candle_onnx::onnx::tensor_proto::DataType;

pub type Value = Tensor;

pub fn dtype(dt: DataType) -> Option<DType> {
    match dt {
        DataType::Uint8 => Some(DType::U8),
        DataType::Uint32 => Some(DType::U32),
        DataType::Int64 => Some(DType::I64),
        DataType::Float16 => Some(DType::F16),
        DataType::Float => Some(DType::F32),
        DataType::Double => Some(DType::F64),
        DataType::Bool => Some(DType::U8),
        _ => None,
    }
}

trait Attr {
    const TYPE: AttributeType;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self>;
}

trait AttrOwned: Sized {
    const TYPE: AttributeType;
    fn get(attr: &onnx::AttributeProto) -> Result<Self>;
}

impl Attr for i64 {
    const TYPE: AttributeType = AttributeType::Int;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> { Ok(&attr.i) }
}

impl Attr for f32 {
    const TYPE: AttributeType = AttributeType::Float;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> { Ok(&attr.f) }
}

impl Attr for [i64] {
    const TYPE: AttributeType = AttributeType::Ints;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> { Ok(attr.ints.as_slice()) }
}

impl Attr for str {
    const TYPE: AttributeType = AttributeType::String;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> {
        std::str::from_utf8(&attr.s).map_err(|e| anyhow::anyhow!(e))
    }
}

impl Attr for GraphProto {
    const TYPE: AttributeType = AttributeType::Graph;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> {
        attr.g.as_ref().ok_or_else(|| anyhow::anyhow!("attribute missing graph"))
    }
}

impl AttrOwned for Vec<String> {
    const TYPE: AttributeType = AttributeType::Strings;
    fn get(attr: &onnx::AttributeProto) -> Result<Self> {
        attr.strings.iter().map(|bytes| String::from_utf8(bytes.clone()).map_err(|e| anyhow::anyhow!(e))).collect()
    }
}

impl AttrOwned for Tensor {
    const TYPE: AttributeType = AttributeType::Tensor;
    fn get(attr: &onnx::AttributeProto) -> Result<Self> {
        let t = attr.t.as_ref().ok_or_else(|| anyhow::anyhow!("attribute {} missing tensor", attr.name))?;
        load_tensor(t, None) 
    }
}

fn get_attr_<'a>(node: &'a onnx::NodeProto, name: &str) -> Result<&'a onnx::AttributeProto> {
    node.attribute.iter().find(|attr| attr.name == name)
        .ok_or_else(|| anyhow::anyhow!("cannot find attribute {}", name))
}

fn get_attr<'a, T: Attr + ?Sized>(node: &'a onnx::NodeProto, name: &str) -> Result<&'a T> {
    let attr = get_attr_(node, name)?;
    if attr.r#type() != T::TYPE { anyhow::bail!("type mismatch"); }
    T::get(attr)
}

fn get_attr_opt<'a, T: Attr + ?Sized>(node: &'a onnx::NodeProto, name: &str) -> Result<Option<&'a T>> {
    match node.attribute.iter().find(|attr| attr.name == name) {
        None => Ok(None),
        Some(attr) => {
            if attr.r#type() != T::TYPE { anyhow::bail!("type mismatch"); }
            Ok(Some(T::get(attr)?))
        }
    }
}

fn get_attr_opt_owned<T: AttrOwned>(node: &onnx::NodeProto, name: &str) -> Result<Option<T>> {
    match node.attribute.iter().find(|attr| attr.name == name) {
        None => Ok(None),
        Some(attr) => {
            if attr.r#type() != T::TYPE { anyhow::bail!("type mismatch"); }
            Ok(Some(T::get(attr)?))
        }
    }
}

fn create_tensor_from_bytes(data: &[u8], onnx_type: i32, dims: &[usize]) -> Result<Tensor> {
    let dt = DataType::try_from(onnx_type).unwrap();
    match dt {
        DataType::Float => {
            let data: Vec<f32> = data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            Ok(Tensor::from_vec(data, dims, &Device::Cpu)?)
        },
        DataType::Int32 => {
             let data: Vec<i32> = data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
             let data: Vec<i64> = data.iter().map(|&x| x as i64).collect();
             Ok(Tensor::from_vec(data, dims, &Device::Cpu)?)
        }
        DataType::Int64 => {
            let data: Vec<i64> = data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
            Ok(Tensor::from_vec(data, dims, &Device::Cpu)?)
        },
        DataType::Double => {
            let data: Vec<f64> = data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
            Ok(Tensor::from_vec(data, dims, &Device::Cpu)?)
        },
        DataType::Uint8 | DataType::Bool => {
            Ok(Tensor::from_vec(data.to_vec(), dims, &Device::Cpu)?)
        },
        _ => anyhow::bail!("Unsupported tensor creation from bytes for type {:?}", dt),
    }
}

pub fn load_tensor(t: &TensorProto, base_path: Option<&Path>) -> Result<Tensor> {
    let dims: Vec<usize> = t.dims.iter().map(|&x| x as usize).collect();
    let external_data_location = t.external_data.iter().find(|kv| kv.key == "location");
    
    if let Some(loc_entry) = external_data_location {
        let location = &loc_entry.value;
        let offset: u64 = t.external_data.iter().find(|kv| kv.key == "offset")
            .map(|kv| kv.value.parse().unwrap_or(0)).unwrap_or(0);
        let length_opt: Option<u64> = t.external_data.iter().find(|kv| kv.key == "length")
            .map(|kv| kv.value.parse().unwrap_or(0));

        let data_path = if let Some(base) = base_path {
            if base.is_file() { base.parent().unwrap().join(location) } else { base.join(location) }
        } else {
            std::env::current_dir()?.join(location)
        };

        let mut file = File::open(&data_path).context(format!("Failed to open external data file: {:?}", data_path))?;
        file.seek(SeekFrom::Start(offset))?;
        
        let mut data = Vec::new();
        if let Some(len) = length_opt {
            data.resize(len as usize, 0);
            file.read_exact(&mut data)?;
        } else {
            file.read_to_end(&mut data)?;
        }
        return create_tensor_from_bytes(&data, t.data_type, &dims);
    }

    match DataType::try_from(t.data_type) {
        Ok(DataType::Int32) => {
            if t.int32_data.is_empty() {
                create_tensor_from_bytes(&t.raw_data, t.data_type, &dims)
            } else {
                let data = t.int32_data.iter().map(|v| *v as i64).collect::<Vec<_>>();
                Ok(Tensor::from_vec(data, t.int32_data.len(), &Device::Cpu)?)
            }
        }
        Ok(dt) => match dtype(dt) {
            Some(dt) => {
                if dt == DType::F32 && !t.float_data.is_empty() {
                    Ok(Tensor::from_slice(&t.float_data, dims.as_slice(), &Device::Cpu)?)
                } else if dt == DType::F64 && !t.double_data.is_empty() {
                    Ok(Tensor::from_slice(&t.double_data, dims.as_slice(), &Device::Cpu)?)
                } else if dt == DType::I64 && !t.int64_data.is_empty() {
                    Ok(Tensor::from_slice(&t.int64_data, dims.as_slice(), &Device::Cpu)?)
                } else {
                    create_tensor_from_bytes(&t.raw_data, t.data_type, &dims)
                }
            }
            None => anyhow::bail!("unsupported data-type for {}", t.name)
        },
        Err(_) => anyhow::bail!("unsupported data-type for {}", t.name)
    }
}

fn broadcast_shape(shape_a: &[usize], shape_b: &[usize]) -> Result<Vec<usize>> {
    let (longest, shortest) = if shape_a.len() > shape_b.len() { (shape_a, shape_b) } else { (shape_b, shape_a) };
    let diff = longest.len() - shortest.len();
    let mut target = longest[0..diff].to_vec();
    for (d1, d2) in longest[diff..].iter().zip(shortest.iter()) {
        if *d1 == *d2 || *d2 == 1 || *d1 == 1 {
            target.push(usize::max(*d1, *d2));
        } else {
            anyhow::bail!("Incompatible shapes for broadcast");
        }
    }
    Ok(target)
}

fn broadcast_shape_from_many(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    if shapes.is_empty() { return Ok(Vec::new()); }
    let mut shape = shapes[0].to_vec();
    for s in shapes.iter().skip(1) {
        shape = broadcast_shape(&shape, s)?;
    }
    Ok(shape)
}

fn simple_eval_(graph: &GraphProto, values: &mut HashMap<String, Value>, base_path: Option<&Path>) -> Result<()> {
    for t in graph.initializer.iter() {
        if !values.contains_key(&t.name) {
            let tensor = load_tensor(t, base_path)?;
            values.insert(t.name.to_string(), tensor);
        }
    }
    
    for node in &graph.node {
        let get = |name: &str| -> Result<Value> {
            values.get(name).cloned().ok_or_else(|| anyhow::anyhow!("Missing input {}", name))
        };

        match node.op_type.as_str() {
            "Add" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_add(&b)?);
            }
            "Sub" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_sub(&b)?);
            }
            "Mul" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_mul(&b)?);
            }
            "Div" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_div(&b)?);
            }
            "MatMul" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_matmul(&b)?);
            }
            "Equal" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_eq(&b)?);
            }
            "Not" => {
                let a = get(&node.input[0])?;
                let z = a.zeros_like()?;
                values.insert(node.output[0].clone(), a.eq(&z)?);
            }
            "And" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_mul(&b)?);
            }
            "Reshape" => {
                let data = get(&node.input[0])?;
                let shape = get(&node.input[1])?.to_vec1::<i64>()?;
                // Handle -1 and 0
                let mut new_shape = Vec::new();
                let mut unknown_idx = None;
                let mut known_elems = 1;
                for (i, &s) in shape.iter().enumerate() {
                    if s == -1 {
                        unknown_idx = Some(i);
                    } else if s == 0 {
                        let dim = data.dim(i)?;
                        new_shape.push(dim);
                        known_elems *= dim;
                    } else {
                        new_shape.push(s as usize);
                        known_elems *= s as usize;
                    }
                }
                if let Some(idx) = unknown_idx {
                    let missing = data.elem_count() / known_elems;
                    new_shape.insert(idx, missing);
                }
                values.insert(node.output[0].clone(), data.reshape(new_shape)?);
            }
            "Softmax" => {
                let x = get(&node.input[0])?;
                let axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(-1);
                let axis = x.normalize_axis(axis)?;
                values.insert(node.output[0].clone(), candle_nn::ops::softmax(&x, axis)?);
            }
            "Transpose" => {
                let x = get(&node.input[0])?;
                let perm = get_attr_opt::<[i64]>(node, "perm")?;
                let out = match perm {
                    Some(p) => x.permute(p.iter().map(|&v| v as usize).collect::<Vec<_>>())?,
                    None => x.t()?,
                };
                values.insert(node.output[0].clone(), out);
            }
            "Squeeze" => {
                let x = get(&node.input[0])?;
                let axes = if node.input.len() > 1 { get(&node.input[1])?.to_vec1::<i64>()? }
                else { get_attr_opt::<[i64]>(node, "axes")?.map(|v| v.to_vec()).unwrap_or_default() };
                let mut out = x.clone();
                if !axes.is_empty() {
                    let mut axes = axes.iter().map(|&a| x.normalize_axis(a)).collect::<std::result::Result<Vec<_>, candle_core::Error>>()?;
                    axes.sort(); 
                    for &axis in axes.iter().rev() { out = out.squeeze(axis)?; }
                }
                values.insert(node.output[0].clone(), out);
            }
            "Unsqueeze" => {
                let x = get(&node.input[0])?;
                let axes = if node.input.len() > 1 { get(&node.input[1])?.to_vec1::<i64>()? }
                else { get_attr_opt::<[i64]>(node, "axes")?.map(|v| v.to_vec()).unwrap_or_default() };
                let mut out = x.clone();
                let mut axes = axes.iter().map(|&a| if a < 0 { (out.rank() + 1) as i64 + a } else { a } as usize).collect::<Vec<_>>();
                axes.sort();
                for &axis in axes.iter() { out = out.unsqueeze(axis)?; }
                values.insert(node.output[0].clone(), out);
            }
            "ConstantOfShape" => {
                let input = get(&node.input[0])?;
                let dims = input.to_vec1::<i64>()?.iter().map(|&x| x as usize).collect::<Vec<_>>();
                let value = get_attr_opt_owned::<Tensor>(node, "value")?.unwrap_or(Tensor::zeros((1,), DType::F32, &Device::Cpu)?);
                let out = Tensor::ones(dims.as_slice(), value.dtype(), &Device::Cpu)?.broadcast_mul(&value)?;
                values.insert(node.output[0].clone(), out);
            }
            "Gather" => {
                let data = get(&node.input[0])?;
                let indices = get(&node.input[1])?;
                let axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(0);
                let axis = data.normalize_axis(axis)?;

                let flat_indices = indices.flatten_all()?;
                let selected = data.index_select(&flat_indices, axis)?;

                let mut new_shape = Vec::new();
                let data_dims = data.dims();
                for i in 0..axis {
                    new_shape.push(data_dims[i]);
                }
                new_shape.extend_from_slice(indices.dims());
                for i in axis + 1..data_dims.len() {
                    new_shape.push(data_dims[i]);
                }

                values.insert(node.output[0].clone(), selected.reshape(new_shape)?);
            }
            "Shape" => {
                let data = get(&node.input[0])?;
                let dims: Vec<i64> = data.dims().iter().map(|&d| d as i64).collect();
                let out = Tensor::from_vec(dims.clone(), dims.len(), &Device::Cpu)?;
                values.insert(node.output[0].clone(), out);
            }
            "Range" => {
                let start = get(&node.input[0])?;
                let limit = get(&node.input[1])?;
                let delta = get(&node.input[2])?;
                let out = match start.dtype() {
                    DType::F32 => {
                        let s = start.to_scalar::<f32>()?;
                        let l = limit.to_scalar::<f32>()?;
                        let d = delta.to_scalar::<f32>()?;
                        Tensor::arange_step(s, l, d, &Device::Cpu)?
                    },
                    DType::I64 => {
                        let s = start.to_scalar::<i64>()?;
                        let l = limit.to_scalar::<i64>()?;
                        let d = delta.to_scalar::<i64>()?;
                        Tensor::arange_step(s, l, d, &Device::Cpu)?
                    },
                    dt => anyhow::bail!("Unsupported Range dtype {:?}", dt),
                };
                values.insert(node.output[0].clone(), out);
            }
            "Greater" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_gt(&b)?);
            }
            "Less" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                values.insert(node.output[0].clone(), a.broadcast_lt(&b)?);
            }
            "Min" => {
                let mut out = get(&node.input[0])?;
                for i in 1..node.input.len() { out = out.broadcast_minimum(&get(&node.input[i])?)?; }
                values.insert(node.output[0].clone(), out);
            }
            "Where" => {
                let cond = get(&node.input[0])?;
                let x = get(&node.input[1])?;
                let y = get(&node.input[2])?;
                let shape = broadcast_shape_from_many(&[cond.dims(), x.dims(), y.dims()])?;
                let cond = cond.broadcast_as(shape.as_slice())?;
                let x = x.broadcast_as(shape.as_slice())?;
                let y = y.broadcast_as(shape.as_slice())?;
                values.insert(node.output[0].clone(), cond.where_cond(&x, &y)?);
            }
            "Conv" => {
                let x = get(&node.input[0])?;
                let w = get(&node.input[1])?;
                let pads = get_attr_opt::<[i64]>(node, "pads")?;
                let strides = get_attr_opt::<[i64]>(node, "strides")?;
                let dilations = get_attr_opt::<[i64]>(node, "dilations")?;
                let groups = get_attr_opt::<i64>(node, "group")?.copied().unwrap_or(1) as usize;
                let p = if let Some(pad) = pads { pad[0] as usize } else { 0 };
                let s = if let Some(st) = strides { st[0] as usize } else { 1 };
                let d = if let Some(di) = dilations { di[0] as usize } else { 1 };
                let out = match w.rank() {
                    3 => x.conv1d(&w, p, s, d, groups)?,
                    4 => x.conv2d(&w, p, s, d, groups)?,
                    rank => anyhow::bail!("Conv rank {}", rank),
                };
                let out = if node.input.len() > 2 {
                    let b = get(&node.input[2])?;
                    let mut shape = vec![1; out.rank()];
                    shape[1] = b.elem_count();
                    out.broadcast_add(&b.reshape(shape)?)?
                } else { out };
                values.insert(node.output[0].clone(), out);
            }
            "Concat" => {
                let axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(0);
                let t0 = get(&node.input[0])?;
                let axis = t0.normalize_axis(axis)?;
                let mut tensors = vec![t0];
                for i in 1..node.input.len() { tensors.push(get(&node.input[i])?); }
                values.insert(node.output[0].clone(), Tensor::cat(&tensors, axis)?);
            }
            "Sigmoid" => {
                let x = get(&node.input[0])?;
                values.insert(node.output[0].clone(), candle_nn::ops::sigmoid(&x)?);
            }
            "Relu" => {
                let x = get(&node.input[0])?;
                values.insert(node.output[0].clone(), x.relu()?);
            }
            "Cast" => {
                let x = get(&node.input[0])?;
                let to = *get_attr::<i64>(node, "to")?;
                let dt = match DataType::try_from(to as i32).unwrap() {
                    DataType::Float => DType::F32, DataType::Int64 => DType::I64, DataType::Bool => DType::U8,
                    _ => DType::F32,
                };
                values.insert(node.output[0].clone(), x.to_dtype(dt)?);
            }
            "Split" => {
                let x = get(&node.input[0])?;
                let axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(0);
                let axis = x.normalize_axis(axis)?;
                let splits = if node.input.len() > 1 { get(&node.input[1])?.to_vec1::<i64>()?.iter().map(|&v| v as usize).collect() }
                else { let num = node.output.len(); let dim = x.dim(axis)?; vec![dim / num; num] };
                let mut start = 0;
                for (i, size) in splits.iter().enumerate() {
                    if i < node.output.len() { values.insert(node.output[i].clone(), x.narrow(axis, start, *size)?); }
                    start += size;
                }
            }
            "Expand" => {
                let x = get(&node.input[0])?;
                let shape = get(&node.input[1])?.to_vec1::<i64>()?.iter().map(|&v| v as usize).collect::<Vec<_>>();
                let final_shape = broadcast_shape(x.dims(), &shape)?;
                values.insert(node.output[0].clone(), x.broadcast_as(final_shape)?);
            }
            "Pad" => {
                let x = get(&node.input[0])?;
                let pads = get(&node.input[1])?.to_vec1::<i64>()?;
                let rank = x.rank();
                
                let k = pads.len() / 2;
                let offset = if rank >= k { rank - k } else { 0 };
                
                let mut out = x.clone();
                for i in 0..k {
                    let dim = i + offset;
                    if dim >= rank { break; }
                    
                    let p_pre = pads[i];
                    let p_post = pads[i + k];
                    if p_pre > 0 || p_post > 0 {
                        out = out.pad_with_zeros(dim, p_pre as usize, p_post as usize)?;
                    }
                }
                values.insert(node.output[0].clone(), out);
            }
            "Slice" => {
                let x = get(&node.input[0])?;
                let starts = get(&node.input[1])?.to_vec1::<i64>()?;
                let ends = get(&node.input[2])?.to_vec1::<i64>()?;
                let axes = get(&node.input[3])?.to_vec1::<i64>()?; 
                let steps = if node.input.len() > 4 { get(&node.input[4])?.to_vec1::<i64>()? } else { vec![1; starts.len()] };
                
                let mut out = x.clone();
                for (idx, &axis_val) in axes.iter().enumerate() {
                    let axis = out.normalize_axis(axis_val)?;
                    let dim = out.dim(axis)? as i64;
                    let start = starts[idx];
                    let end = ends[idx];
                    let step = steps[idx];
                    
                    let s = if start < 0 { start + dim } else { start };
                    let e = if end < 0 { end + dim } else { end };
                    
                    let (s, e) = if step > 0 {
                        (s.clamp(0, dim), e.clamp(0, dim))
                    } else {
                        (s.clamp(0, dim - 1), e.clamp(-1, dim - 1))
                    };

                    let mut indices = Vec::new();
                    let mut idx = s;
                    if step > 0 {
                        while idx < e {
                            indices.push(idx);
                            idx += step;
                        }
                    } else {
                        while idx > e {
                            indices.push(idx);
                            idx += step;
                        }
                    }
                    let indices_tensor = Tensor::from_vec(indices.clone(), (indices.len(),), &Device::Cpu)?;
                    out = out.index_select(&indices_tensor, axis)?;
                }
                values.insert(node.output[0].clone(), out);
            }
            "Floor" => { values.insert(node.output[0].clone(), get(&node.input[0])?.floor()?); }
            "Tile" => {
                let x = get(&node.input[0])?;
                let repeats = get(&node.input[1])?.to_vec1::<i64>()?.iter().map(|&v| v as usize).collect::<Vec<_>>();
                values.insert(node.output[0].clone(), x.repeat(repeats.as_slice())?);
            }
            "LayerNormalization" => {
                let x = get(&node.input[0])?;
                let scale = get(&node.input[1])?;
                let bias_opt = if node.input.len() > 2 { Some(get(&node.input[2])?) } else { None };
                let axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(-1);
                let eps = get_attr_opt::<f32>(node, "epsilon")?.copied().unwrap_or(1e-5);
                let axis = x.normalize_axis(axis)?;
                let mean = x.mean_keepdim(axis)?;
                let diff = x.broadcast_sub(&mean)?;
                let var = diff.sqr()?.mean_keepdim(axis)?;
                let denom = (var + (eps as f64))?.sqrt()?;
                let x_norm = diff.broadcast_div(&denom)?;
                let out = x_norm.broadcast_mul(&scale)?;
                let out = if let Some(bias) = bias_opt { out.broadcast_add(&bias)? } else { out };
                values.insert(node.output[0].clone(), out);
            }
            "LSTM" => {
                let x = get(&node.input[0])?; // [seq_len, batch_size, input_size]
                let w = get(&node.input[1])?; // [num_directions, 4*hidden_size, input_size]
                let r = get(&node.input[2])?; // [num_directions, 4*hidden_size, hidden_size]
                let b = if node.input.len() > 3 { Some(get(&node.input[3])?) } else { None }; // [num_directions, 8*hidden_size]
                // sequence_lens input[4] skipped
                let initial_h = if node.input.len() > 5 { Some(get(&node.input[5])?) } else { None }; // [num_directions, batch_size, hidden_size]
                let initial_c = if node.input.len() > 6 { Some(get(&node.input[6])?) } else { None }; // [num_directions, batch_size, hidden_size]

                let direction = get_attr_opt::<str>(node, "direction")?.map(|s| s.to_string()).unwrap_or("forward".to_string());
                if direction != "forward" {
                    anyhow::bail!("Only forward LSTM is supported for now");
                }
                
                let seq_len = x.dim(0)?;
                let batch_size = x.dim(1)?;
                let _input_size = x.dim(2)?;
                
                let hidden_size = w.dim(2)?; // R is [1, 4*H, H] -> dim(2) is H. 
                // Wait, R is [num_directions, 4*hidden_size, hidden_size].
                // So hidden_size is dim(2).
                
                // Squeeze num_directions=1
                let w = w.squeeze(0)?; // [4*H, I]
                let r = r.squeeze(0)?; // [4*H, H]
                let b = b.map(|t| t.squeeze(0).unwrap()); // [8*H]

                let mut h = if let Some(h_init) = initial_h {
                    h_init.squeeze(0)?
                } else {
                    Tensor::zeros((batch_size, hidden_size), x.dtype(), &Device::Cpu)?
                };
                
                let mut c = if let Some(c_init) = initial_c {
                    c_init.squeeze(0)?
                } else {
                    Tensor::zeros((batch_size, hidden_size), x.dtype(), &Device::Cpu)?
                };

                // w: [4*H, I] -> [i, o, f, c] along dim 0
                // We can pre-compute X * W^T for all steps if we want, or step by step.
                // X: [S, B, I]. Flatten to [S*B, I].
                let x_flat = x.flatten(0, 1)?; // [S*B, I]
                let x_w = x_flat.matmul(&w.t()?)?; // [S*B, 4*H]
                let x_w = x_w.reshape((seq_len, batch_size, 4 * hidden_size))?; // [S, B, 4*H]

                // Bias
                let (wb, rb) = if let Some(bias) = b {
                    let split = bias.chunk(2, 0)?;
                    (Some(split[0].clone()), Some(split[1].clone()))
                } else {
                    (None, None)
                };

                let mut outputs = Vec::new();

                for t in 0..seq_len {
                    let xt_w = x_w.narrow(0, t, 1)?.squeeze(0)?; // [B, 4*H]
                    
                    // Gates: Xt*(Wi^T) + Ht-1*(Ri^T) + Wbi + Rbi
                    // We already have Xt*(W^T).
                    // Need Ht-1 * R^T
                    let ht_r = h.matmul(&r.t()?)?; // [B, 4*H]
                    
                    let mut gates = (xt_w + ht_r)?;
                    if let Some(ref wb_t) = wb {
                        gates = gates.broadcast_add(wb_t)?;
                    }
                    if let Some(ref rb_t) = rb {
                        gates = gates.broadcast_add(rb_t)?;
                    }

                    // Split gates: [i, o, f, c]
                    let chunks = gates.chunk(4, 1)?;
                    let i_gate = candle_nn::ops::sigmoid(&chunks[0])?;
                    let o_gate = candle_nn::ops::sigmoid(&chunks[1])?;
                    let f_gate = candle_nn::ops::sigmoid(&chunks[2])?;
                    let c_val = chunks[3].tanh()?;

                    // c_t = f_t * c_{t-1} + i_t * c_val
                    c = ((f_gate * c.clone())? + (i_gate * c_val)?)?;
                    
                    // h_t = o_t * tanh(c_t)
                    h = (o_gate * c.tanh()?)?;
                    
                    outputs.push(h.clone());
                }

                // Y: [seq_len, num_directions, batch_size, hidden_size]
                let y = Tensor::stack(&outputs, 0)?.unsqueeze(1)?;
                values.insert(node.output[0].clone(), y);
                
                if node.output.len() > 1 {
                    // Y_h: [num_directions, batch_size, hidden_size]
                    values.insert(node.output[1].clone(), h.unsqueeze(0)?);
                }
                if node.output.len() > 2 {
                    // Y_c: [num_directions, batch_size, hidden_size]
                    values.insert(node.output[2].clone(), c.unsqueeze(0)?);
                }
            }
            "Identity" => {
                values.insert(node.output[0].clone(), get(&node.input[0])?);
            }
            "Constant" => {
                let value = get_attr_opt_owned::<Tensor>(node, "value")?.unwrap(); 
                values.insert(node.output[0].clone(), value);
            }
            _ => anyhow::bail!("Unsupported op {}", node.op_type),
        }
    }
    Ok(())
}

pub fn simple_eval(model: &ModelProto, mut inputs: HashMap<String, Value>, base_path: Option<&Path>) -> Result<HashMap<String, Value>> {
    let graph = model.graph.as_ref().ok_or_else(|| anyhow::anyhow!("no graph"))?;
    simple_eval_(graph, &mut inputs, base_path)?;
    Ok(inputs)
}
