use anyhow::{Context, Result};
use candle_onnx::onnx::GraphProto;
use std::collections::HashMap;
use std::env;
use std::path::PathBuf;

fn inspect_graph(graph: &GraphProto) {
    let mut ops = HashMap::new();

    for node in &graph.node {
        *ops.entry(node.op_type.clone()).or_insert(0) += 1;
    }

    println!("Operators found in graph:");
    let mut sorted_ops: Vec<_> = ops.into_iter().collect();
    sorted_ops.sort_by(|a, b| b.1.cmp(&a.1)); // Sort by count desc

    for (op, count) in sorted_ops {
        println!("  {}: {}", op, count);
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <path_to_onnx_file>", args[0]);
        std::process::exit(1);
    }

    let path = PathBuf::from(&args[1]);
    println!("Inspecting {:?}...", path);

    // Use candle_onnx::read_file which is available and handles decoding
    let model = candle_onnx::read_file(&path).context("Failed to load ONNX model")?;

    if let Some(graph) = &model.graph {
        inspect_graph(graph);
    } else {
        println!("No graph found in model!");
    }

    Ok(())
}
