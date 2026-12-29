"""ONNX export (offline + explicit-state streaming) and FP16 / INT8 quantization."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from vocal_cues.model import StreamingVocalCuesWrapper, VocalCuesNet


def _export_torch_onnx(
    module: torch.nn.Module,
    args: tuple[torch.Tensor, ...],
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset_version: int = 17,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, object] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(module, args, str(output_path), **kwargs)
    return output_path


def export_offline_onnx(model: VocalCuesNet, output_path: str | Path, opset_version: int = 17) -> Path:
    model.eval()
    device = next(model.parameters()).device
    dummy_mel = torch.randn(1, 20, model.config.n_mels, device=device, dtype=torch.float32)
    return _export_torch_onnx(
        module=model,
        args=(dummy_mel,),
        output_path=Path(output_path),
        input_names=["mel"],
        output_names=["cue_logits", "aux_logits"],
        dynamic_axes={
            "mel": {0: "batch", 1: "t_10ms"},
            "cue_logits": {0: "batch", 1: "t_50hz"},
            "aux_logits": {0: "batch", 1: "t_50hz"},
        },
        opset_version=opset_version,
    )


def export_streaming_onnx(model: VocalCuesNet, output_path: str | Path, opset_version: int = 17) -> Path:
    model.eval()
    device = next(model.parameters()).device
    dummy_mel = torch.randn(1, 2, model.config.n_mels, device=device, dtype=torch.float32)
    h_in, conv_cache_in = model.init_state(batch_size=1, device=device, dtype=torch.float32)
    wrapper = StreamingVocalCuesWrapper(model).eval()
    return _export_torch_onnx(
        module=wrapper,
        args=(dummy_mel, h_in, conv_cache_in),
        output_path=Path(output_path),
        input_names=["mel_chunk", "h_in", "conv_cache_in"],
        output_names=["cue_logits", "aux_logits", "h_out", "conv_cache_out"],
        dynamic_axes={
            "mel_chunk": {0: "batch", 1: "t_10ms"},
            "h_in": {1: "batch"},
            "conv_cache_in": {0: "batch"},
            "cue_logits": {0: "batch", 1: "t_50hz"},
            "aux_logits": {0: "batch", 1: "t_50hz"},
            "h_out": {1: "batch"},
            "conv_cache_out": {0: "batch"},
        },
        opset_version=opset_version,
    )


def quantize_onnx_fp16(src_path: str | Path, dst_path: str | Path) -> Path:
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(src))
    graph = model.graph

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
    for vi in list(graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
    for node in graph.node:
        if node.op_type in ("Constant", "ConstantOfShape"):
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr))
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16

    pre_nodes, post_nodes = [], []
    input_remap, output_remap = {}, {}
    for idx, inp in enumerate(graph.input):
        if inp.type.HasField("tensor_type") and inp.type.tensor_type.elem_type == TensorProto.FLOAT:
            name = f"{inp.name}__fp16_{idx}"
            input_remap[inp.name] = name
            pre_nodes.append(helper.make_node("Cast", inputs=[inp.name], outputs=[name], to=TensorProto.FLOAT16))
    for idx, out in enumerate(graph.output):
        if out.type.HasField("tensor_type") and out.type.tensor_type.elem_type == TensorProto.FLOAT:
            name = f"{out.name}__fp16_out_{idx}"
            output_remap[out.name] = name
            post_nodes.append(helper.make_node("Cast", inputs=[name], outputs=[out.name], to=TensorProto.FLOAT))
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name in input_remap:
                node.input[i] = input_remap[name]
        for i, name in enumerate(node.output):
            if name in output_remap:
                node.output[i] = output_remap[name]

    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(pre_nodes + existing + post_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    return dst


def quantize_onnx_int8(src_path: str | Path, dst_path: str | Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    # Compress remaining large FP32 weights (e.g. GRU W/R, Conv weights) as FP16+Cast
    # so the streaming INT8 package stays cleanly under 4 MiB with full FP32 GRU math.
    model = onnx.load(str(dst))
    graph = model.graph
    remap: dict[str, str] = {}
    cast_nodes: list[onnx.NodeProto] = []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 4096:
                orig_name = init.name
                fp16_name = f"{orig_name}__w16"
                init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                remap[orig_name] = fp16_name
                cast_nodes.append(
                    helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=TensorProto.FLOAT)
                )
    if cast_nodes:
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes + existing)
        onnx.checker.check_model(model)
        onnx.save(model, str(dst))
    return dst


def export_all_variants(model: VocalCuesNet, output_dir: str | Path, prefix: str = "vocal_cues") -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    off32 = export_offline_onnx(model, out / f"{prefix}_offline_fp32.onnx")
    str32 = export_streaming_onnx(model, out / f"{prefix}_streaming_fp32.onnx")
    off16 = quantize_onnx_fp16(off32, out / f"{prefix}_offline_fp16.onnx")
    str16 = quantize_onnx_fp16(str32, out / f"{prefix}_streaming_fp16.onnx")
    off8 = quantize_onnx_int8(off32, out / f"{prefix}_offline_int8.onnx")
    str8 = quantize_onnx_int8(str32, out / f"{prefix}_streaming_int8.onnx")
    return {
        "offline_fp32": off32,
        "streaming_fp32": str32,
        "offline_fp16": off16,
        "streaming_fp16": str16,
        "offline_int8": off8,
        "streaming_int8": str8,
    }
