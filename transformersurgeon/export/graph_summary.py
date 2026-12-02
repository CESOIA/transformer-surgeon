"""What an export lowered: partitions, CPU fallbacks, conversions, quantise/dequantise operations, the kernel family
of every weight-carrying linear layer in execution order, and the operations between a KV cache and the attention
that reads it.

``summarize_executorch`` reads an ExecuTorch program after partitioning and lowering (XNNPACK, QNN);
``summarize_onnx`` reads an ONNX graph (ONNX Runtime, and the graph a TensorRT engine is built from: TensorRT's own
fusions are not visible there). Every exporter attaches its summary to ``BackendExportResult.graph_summary``.
``execution_features`` reduces a summary to the execution-event vector ``e`` of the hardware cost predictor
(scripts/cost_predictor): fusion breaks are not visible in either representation and are not part of it.
"""

import collections
import math
import re
import warnings
from typing import Any

import torch

# Cache tensors: ExecuTorch buffers "..._key_cache" / I/O "key_caches_<i>", ONNX inputs "past_key_<i>".
_KV_CACHE = re.compile(r"(key|value)_?caches?|past_(key|value)")
_EXECUTORCH_MATMUL = {"aten.matmul", "aten.bmm", "aten.mm", "aten.addmm", "aten.baddbmm", "aten.linear",
                      "aten.convolution", "aten.scaled_dot_product_attention", "llama.custom_sdpa",
                      "llama.sdpa_with_kv_cache", "tsurgeon.paged_attention"}
_EXECUTORCH_LINEAR = {"aten.linear", "aten.convolution", "aten.mm", "aten.addmm"}
# Operations that only move, select or write elements (the KV walk crosses them without counting them).
_EXECUTORCH_SHAPE = {"aten.view_copy", "aten.view", "aten.reshape", "aten._unsafe_view", "aten.permute_copy",
                     "aten.permute", "aten.transpose_copy", "aten.t_copy", "aten.unsqueeze_copy",
                     "aten.squeeze_copy", "aten.expand_copy", "aten.slice_copy", "aten.select_copy", "aten.cat",
                     "aten.split_with_sizes_copy", "aten.split_copy", "aten.unbind_copy", "aten.index_put",
                     "aten.index_put_", "aten.index_copy", "aten.index_copy_", "aten.index", "aten.index_select",
                     "aten.clone", "dim_order_ops._clone_dim_order", "aten.alias_copy", "aten.alias", "getitem",
                     "aten.repeat", "aten.repeat_interleave", "tsurgeon.kv_cache_update"}
_EXECUTORCH_CONVERT = {"aten.permute_copy", "aten.transpose_copy", "aten.t_copy", "aten._to_copy",
                       "dim_order_ops._to_dim_order_copy"}
_SEAMS = {"tsurgeon.qnn_to_fixed", "tsurgeon.qnn_to_float"}

_ONNX_MATMUL = {"MatMul", "Gemm", "MatMulNBits", "Attention", "MultiHeadAttention", "GroupQueryAttention", "Einsum"}
_ONNX_LINEAR = {"MatMul", "Gemm"}
_ONNX_SHAPE = {"Reshape", "Transpose", "Unsqueeze", "Squeeze", "Slice", "Gather", "GatherND", "GatherElements",
               "Concat", "Split", "Expand", "Identity", "TensorScatter", "ScatterND", "ScatterElements", "Shape",
               "Flatten", "Tile"}
_ONNX_QDQ = {"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"}
_ONNX_CONVERT = {"Transpose", "Cast"}


# ---------------------------------------------------------------------------------------------------------------
# ExecuTorch
# ---------------------------------------------------------------------------------------------------------------

def _op_name(target) -> str:
    """``"aten.add.Tensor"``-style name of a graph target (edge operator, ATen operator or Python function)."""
    op = getattr(target, "_op", target)          # EdgeOpOverload wraps an OpOverload
    if isinstance(op, torch._ops.OpOverload):
        return str(op)
    return getattr(op, "__name__", str(op))


def _base(name: str) -> str:
    """Name without its overload: ``"aten.add"``."""
    return name.rsplit(".", 1)[0] if name.count(".") >= 2 else name


def _arg(node: torch.fx.Node, name: str):
    """Value of the schema argument ``name`` of ``node`` (positional or keyword), or None."""
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return None
    for i, argument in enumerate(schema.arguments):
        if argument.name == name:
            if i < len(node.args):
                return node.args[i]
            return node.kwargs.get(name)
    return None


def _is_qdq(name: str) -> bool:
    namespace = name.split(".", 1)[0]
    return _base(name) in _SEAMS or (namespace in ("quantized_decomposed", "torchao")
                                     and ("quantize" in name or "choose_qparams" in name))


class _Graph:
    """One graph of the program (the top level or a delegate's) with what its placeholders are."""

    def __init__(self, program, backend=None):
        self.program = program
        self.graph = program.graph_module.graph
        self.backend = backend
        signature = program.graph_signature
        mutated = set(getattr(signature, "buffers_to_mutate", {}).values())
        kinds = {spec.arg.name: spec for spec in signature.input_specs if hasattr(spec.arg, "name")}
        self.constants, self.state, self.user_inputs = set(), set(), []
        for node in self.graph.nodes:
            if node.op == "get_attr":
                self.constants.add(node)
            elif node.op == "placeholder":
                spec = kinds.get(node.name)
                kind = str(getattr(spec, "kind", "")).rsplit(".", 1)[-1]
                if kind == "USER_INPUT":
                    self.user_inputs.append(node)
                elif kind == "BUFFER" and getattr(spec, "target", None) in mutated:
                    self.state.add(node)
                else:
                    self.constants.add(node)
        self.outputs = next(node for node in self.graph.nodes if node.op == "output").args[0]

    def is_constant(self, node) -> bool:
        """A weight, a constant, or computed from constants only (folded into a weight by the backend)."""
        seen = set()
        stack = [node]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in self.constants:
                continue
            if current.op != "call_function" or not current.all_input_nodes:
                return False
            stack.extend(current.all_input_nodes)
        return True


def _weight_kernel(node, graph: _Graph) -> str | None:
    """Kernel family of a weight-carrying linear: ``"float"`` or ``<layout><bits>`` (``"channel8"``, ``"group4"``,
    ``"tensor16"``) from the dequantisation its weight goes through. None if the weight is an activation."""
    index = 2 if _base(_op_name(node.target)) == "aten.addmm" else 1    # addmm(bias, input, weight)
    weight = node.args[index] if len(node.args) > index else None
    while isinstance(weight, torch.fx.Node) and weight.op == "call_function" \
            and _base(_op_name(weight.target)) in _EXECUTORCH_SHAPE:
        weight = weight.all_input_nodes[0]
    if not isinstance(weight, torch.fx.Node) or not graph.is_constant(weight):
        return None
    name = _op_name(weight.target) if weight.op == "call_function" else ""
    if not _is_qdq(name):
        return "float"
    source = weight.all_input_nodes[0]
    lo, hi = _arg(weight, "quant_min"), _arg(weight, "quant_max")
    if lo is None or hi is None:
        dtype = _arg(weight, "input_dtype") or _arg(weight, "dtype")
        info = torch.iinfo(dtype) if isinstance(dtype, torch.dtype) and not dtype.is_floating_point else None
        lo, hi = (info.min, info.max) if info else (0, 0)
    bits = round(math.log2(hi - lo + 1)) if hi > lo else 0
    if "affine" in name or "group" in name:
        # Per channel when a block spans whole rows (every dimension but the output channels), else groups.
        block = _arg(weight, "block_size") or _arg(weight, "group_size")
        shape = list(getattr(source.meta.get("val"), "shape", []))
        if isinstance(block, (list, tuple)):
            per_row = all(b == d for b, d in zip(list(block)[1:], shape[1:]))
        else:
            per_row = block is not None and shape[1:] and block == math.prod(shape[1:])
        layout = "channel" if per_row else "group"
    else:
        layout = "channel" if "per_channel" in name else "tensor"
    return f"{layout}{bits}"


def summarize_executorch(edge_manager) -> dict[str, Any]:
    """Summary of an ExecuTorch ``EdgeProgramManager`` after ``to_edge_transform_and_lower``: the top-level graph
    holds the delegate calls and the operations left to ExecuTorch's CPU kernels; each delegate's
    ``original_module`` holds what it lowered."""
    top = _Graph(edge_manager.exported_program())
    delegates = {}
    for node in top.graph.nodes:
        if node.op == "call_function" and _op_name(node.target) == "executorch_call_delegate":
            lowered = getattr(top.program.graph_module, node.args[0].target)
            delegates[node] = _Graph(lowered.original_module, lowered.backend_id)

    partitions, cpu_ops, delegated_ops = collections.Counter(), collections.Counter(), collections.Counter()
    linear_kernels, qdq, convert = [], 0, 0

    def visit(graph: _Graph, counter):
        nonlocal qdq, convert
        for node in graph.graph.nodes:
            if node.op != "call_function":
                continue
            name = _op_name(node.target)
            if name in ("executorch_call_delegate", "getitem"):
                if node in delegates:
                    partitions[delegates[node].backend] += 1
                    visit(delegates[node], delegated_ops)
                continue
            counter[name] += 1
            base = _base(name)
            constant_input = bool(node.all_input_nodes) and graph.is_constant(node.all_input_nodes[0])
            if _is_qdq(name) and not constant_input:
                qdq += 1
            elif base in _EXECUTORCH_CONVERT and not constant_input:
                convert += 1
            if base in _EXECUTORCH_LINEAR:
                kernel = _weight_kernel(node, graph)
                if kernel is not None:
                    linear_kernels.append(kernel)
            convert += len(node.meta.get("requantize") or {})   # QNN: a Convert per requantised consumer

    visit(top, cpu_ops)
    for graph in delegates.values():
        if graph.backend == "QnnBackend":
            # The QNN preprocess quantises every fixed-point input and dequantises every fixed-point output.
            boundary = list(graph.user_inputs) + list(graph.state) + [
                arg for arg in graph.outputs if isinstance(arg, torch.fx.Node)]
            qdq += sum(1 for node in boundary if node.meta.get("quant_attrs"))

    return {"format": "executorch", "partitions": dict(partitions), "cpu_ops": dict(cpu_ops),
            "delegated_ops": dict(delegated_ops), "linear_kernels": linear_kernels, "qdq_ops": qdq,
            "convert_ops": convert, "kv_cache_read_ops": _executorch_kv_read_ops(top, delegates)}


_FLOAT_STORAGE = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


def _executorch_kv_read_ops(top: _Graph, delegates: dict) -> int:
    """Operations other than moves, selections and the cache write between each KV cache stored in a quantised type
    (integer codes, FP8 rows) and the attention that reads it, across delegate boundaries: how much decoding the
    attention needs. A cache stored in float (QNN's fixed-point cache is float in the graph) counts 0, so a backend's
    own upcast before attention is not decoding."""
    by_owner = {graph.graph: graph for graph in [top, *delegates.values()]}
    starts = [(graph, node) for graph in by_owner.values() for node in graph.graph.nodes
              if node.op == "placeholder" and _KV_CACHE.search(node.name)
              and getattr(node.meta.get("val"), "dtype", torch.float32) not in _FLOAT_STORAGE]
    seen, count = set(), 0
    stack = list(starts)
    while stack:
        graph, node = stack.pop()
        if (graph.graph, node) in seen:
            continue
        seen.add((graph.graph, node))
        for user in node.users:
            if user.op == "output":
                continue
            name = _op_name(user.target)
            if name == "executorch_call_delegate" and user in delegates:
                inner = delegates[user]
                position = user.args.index(node) - 1
                if 0 <= position < len(inner.user_inputs):
                    stack.append((inner, inner.user_inputs[position]))
                continue
            base = _base(name)
            if base in _EXECUTORCH_MATMUL:
                continue
            if base not in _EXECUTORCH_SHAPE:
                count += 1
            stack.append((graph, user))
    return count


# ---------------------------------------------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------------------------------------------

def summarize_onnx(model) -> dict[str, Any]:
    """Summary of an ONNX ``ModelProto`` (weights may be external: only initializer names and types are read)."""
    import onnx

    graph = model.graph
    initializers = {init.name: init.data_type for init in graph.initializer}
    producer = {output: node for node in graph.node for output in node.output}
    ops = collections.Counter((f"{node.domain}." if node.domain else "") + node.op_type for node in graph.node)
    bits = {onnx.TensorProto.INT8: 8, onnx.TensorProto.UINT8: 8, onnx.TensorProto.INT16: 16,
            onnx.TensorProto.UINT16: 16, onnx.TensorProto.FLOAT8E4M3FN: 8}
    for name in ("INT4", "UINT4", "FLOAT4E2M1"):
        if hasattr(onnx.TensorProto, name):
            bits[getattr(onnx.TensorProto, name)] = 4

    def source(name):
        node = producer.get(name)
        while node is not None and node.op_type in ("Transpose", "Reshape", "Cast", "Identity", "Unsqueeze"):
            name = node.input[0]
            node = producer.get(name)
        return name, node

    linear_kernels, qdq, convert = [], 0, 0
    for node in graph.node:
        first = node.input[0] if node.input else ""
        if node.op_type in _ONNX_QDQ and first not in initializers:
            qdq += 1
        elif node.op_type in _ONNX_CONVERT and first not in initializers:
            convert += 1
        if node.op_type in _ONNX_LINEAR and len(node.input) > 1:
            name, weight = source(node.input[1])
            if name in initializers:
                linear_kernels.append("float")
            elif weight is not None and weight.op_type == "DequantizeLinear" and weight.input[0] in initializers:
                attributes = {a.name: onnx.helper.get_attribute_value(a) for a in weight.attribute}
                layout = "group" if attributes.get("block_size") else "channel" if "axis" in attributes else "tensor"
                if layout == "channel" and len(weight.input) > 1 and weight.input[1] in initializers:
                    scale = next(i for i in graph.initializer if i.name == weight.input[1])
                    layout = "channel" if list(scale.dims) not in ([], [1]) else "tensor"
                linear_kernels.append(f"{layout}{bits.get(initializers[weight.input[0]], 0)}")

    consumers = collections.defaultdict(list)
    for node in graph.node:
        for name in node.input:
            consumers[name].append(node)
    floats = {onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16, onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE}
    stack = [inp.name for inp in graph.input   # caches stored in a quantised type (see _executorch_kv_read_ops)
             if _KV_CACHE.search(inp.name) and inp.type.tensor_type.elem_type not in floats]
    seen, kv_ops = set(), 0
    while stack:
        name = stack.pop()
        for node in consumers.get(name, []):
            if id(node) in seen or node.op_type in _ONNX_MATMUL:
                continue
            seen.add(id(node))
            if node.op_type not in _ONNX_SHAPE:
                kv_ops += 1
            stack.extend(node.output)

    return {"format": "onnx", "partitions": {}, "cpu_ops": {}, "delegated_ops": dict(ops),
            "linear_kernels": linear_kernels, "qdq_ops": qdq, "convert_ops": convert, "kv_cache_read_ops": kv_ops}


# ---------------------------------------------------------------------------------------------------------------
# Execution-event vector
# ---------------------------------------------------------------------------------------------------------------

EXECUTION_FEATURES = ("partitions", "cpu_fallback_ops", "convert_ops", "qdq_ops", "kernel_switches",
                      "kv_cache_read_ops")


def execution_features(summary: dict[str, Any]) -> dict[str, int]:
    """The execution-event vector ``e`` of one artifact: delegate partitions (an ONNX graph is one), operations left
    to the CPU, layout/type conversions, quantise/dequantise operations, kernel-family switches between consecutive
    weight-carrying linears, and the operations that decode a KV cache before its attention reads it (0: read
    natively)."""
    kernels = summary["linear_kernels"]
    return {
        "partitions": sum(summary["partitions"].values()) if summary["format"] == "executorch" else 1,
        "cpu_fallback_ops": sum(summary["cpu_ops"].values()),
        "convert_ops": summary["convert_ops"],
        "qdq_ops": summary["qdq_ops"],
        "kernel_switches": sum(1 for a, b in zip(kernels, kernels[1:]) if a != b),
        "kv_cache_read_ops": summary["kv_cache_read_ops"],
    }


def summarize_or_warn(summarize, *args) -> dict[str, Any] | None:
    """``summarize(*args)``, or None with a warning: a graph the summary does not understand never fails an export."""
    try:
        return summarize(*args)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"Graph summary skipped: {type(exc).__name__}: {exc}", stacklevel=2)
        return None


__all__ = ["EXECUTION_FEATURES", "execution_features", "summarize_executorch", "summarize_onnx",
           "summarize_or_warn"]
