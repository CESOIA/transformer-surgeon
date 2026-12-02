"""Graph rewrites applied by the Qualcomm QNN exporter.

Each function works on a ``torch.fx`` graph (or an ExecuTorch edge pass) and
fixes a pattern the Qualcomm lowering does not handle, or prepares the graph for
a quantisation choice. None of them decides what is quantised: that comes from
the compression step.
"""

import _operator
import functools
import importlib
import re
from typing import Any

import torch
import torch.fx
import torch.nn as nn


# Block index in the module path of a converted stack ("blocks.<i>.attn...").
_BLOCK_INDEX = re.compile(r"blocks\.(\d+)")


def _is_wrap_with_set_grad_enabled(target: Any) -> bool:
    target_name = getattr(target, "__name__", "")
    if target_name == "wrap_with_set_grad_enabled":
        return True
    if "WrapWithSetGradEnabled" in str(type(target)):
        return True
    return str(target) == "wrap_with_set_grad_enabled"


def _decompose_wrap_with_set_grad_enabled(graph_module: torch.fx.GraphModule) -> int:
    from executorch.backends.qualcomm._passes.utils import merge_decomposed_graph

    graph = graph_module.graph
    rewritten = 0

    for node in list(graph.nodes):
        if node.op != "call_function" or not _is_wrap_with_set_grad_enabled(node.target):
            continue

        submod_arg = None
        submod_node = None
        for arg in node.args:
            if isinstance(arg, torch.fx.Node) and arg.op == "get_attr":
                target_attr = str(getattr(arg, "target", ""))
                if "submod" in target_attr:
                    submod_node = arg
                    submod_arg = getattr(graph_module, arg.target)
                    break

        if submod_node is None or submod_arg is None:
            continue

        with graph.inserting_before(node):
            # Skip bool(set_grad_enabled) and submodule arg; remaining args map to placeholders.
            remap = {
                f_arg.name: f_arg for f_arg in node.args[2:] if isinstance(f_arg, torch.fx.Node)
            }

            def _replace_output(
                wwsg_node: torch.fx.Node,
                output_node: torch.fx.Node,
                remap_map: dict,
            ) -> None:
                for user in wwsg_node.users.copy():
                    output_idx = 0
                    is_getitem = False
                    if user.target == _operator.getitem:
                        output_idx = user.args[1]
                        is_getitem = True

                    user.replace_input_with(
                        wwsg_node,
                        remap_map[output_node.args[0][output_idx]],
                    )

                    if is_getitem:
                        for user_user in user.users.copy():
                            user_user.replace_input_with(user, user.args[0])

            merge_decomposed_graph(
                remap=remap,
                target_node=node,
                target_graph=graph,
                decomposed_graph_module=submod_arg,
                output_processor=_replace_output,
            )

        graph.erase_node(node)
        if len(submod_node.users) == 0:
            graph.erase_node(submod_node)
        rewritten += 1

    if rewritten > 0:
        graph.eliminate_dead_code()
        graph_module.recompile()

    return rewritten


class _DequantizeBeforeFloatLinear:
    """
    Edge-dialect pass injected into QnnPassManager's pipeline after LayoutTransform.

    `AnnotateQuantAttrs` sets QCOM_QUANT_ATTRS on activation outputs that feed Q ops, and
    `FoldQDQ` removes the Q/DQ ops: on HTP that output is a fixed-point tensor for every
    consumer. A float (un-quantised) linear reading it, e.g. a float k_proj next to a
    quantised q_proj (quant_scope="linear"), would be FC(fixed-point input, float weight),
    which QNN rejects.

    This pass puts `tsurgeon::qnn_to_float` (QNN Dequantize: (code - offset) * scale)
    between that tensor and each such linear, so the linear reads the dequantised values.
    It used to insert `aten._to_copy(x, float16)`, which ExecuTorch lowers to QNN Cast
    when only its input is quantised; Cast ignores the quantisation parameters (QNN
    MasterOpDef), so the linear read the raw codes (0-255): on the x86 HTP simulator the
    tests' tiny decoder with W8 q_proj/gate_proj gave a relative logit error of 1.46
    against the PT2E reference.
    """

    def __init__(self):
        pass

    def __call__(self, graph_module: torch.fx.GraphModule):
        from executorch.backends.qualcomm.builders.node_visitor import dq_ops
        from executorch.backends.qualcomm.utils.constants import QCOM_QUANT_ATTRS
        from executorch.exir.dialects._ops import ops as exir_ops
        from executorch.exir.pass_base import PassResult

        linear_op = exir_ops.edge.aten.linear.default
        dequantize_op = exir_ops.edge.tsurgeon.qnn_to_float.default

        graph = graph_module.graph
        modified = False

        for node in list(graph.nodes):
            if node.op != "call_function" or node.target != linear_op:
                continue

            # Quantized linears: weight comes from a dequantize bypass node.
            # Those have QCOM_QUANT_ATTRS on the weight and QNN handles them via its
            # quantized FC path.  Only float linears (plain float weight param) need fixing.
            weight = node.args[1] if len(node.args) > 1 else None
            if isinstance(weight, torch.fx.Node) and weight.target in dq_ops:
                continue

            input_node = node.args[0]
            if not isinstance(input_node, torch.fx.Node):
                continue
            if not input_node.meta.get(QCOM_QUANT_ATTRS):
                continue

            # A float tensor (no QCOM_QUANT_ATTRS) holding the dequantised input.
            with graph.inserting_before(node):
                dequantized = graph.call_function(dequantize_op, (input_node,))
                dequantized.meta = {
                    k: v for k, v in input_node.meta.items() if k != QCOM_QUANT_ATTRS
                }

            node.replace_input_with(input_node, dequantized)
            modified = True

        if modified:
            _register_float_seam_visitors()
            graph.eliminate_dead_code()
            graph_module.recompile()

        return PassResult(graph_module, modified)


def _undelegated_seams(graph_module: torch.fx.GraphModule) -> list[str]:
    """Names of ``tsurgeon::qnn_to_fixed`` / ``qnn_to_float`` nodes left outside the QNN delegate: no ExecuTorch
    kernel runs them, so such a program would not run."""
    from executorch.exir.dialects._ops import ops as exir_ops

    seams = {exir_ops.edge.tsurgeon.qnn_to_fixed.default, exir_ops.edge.tsurgeon.qnn_to_float.default}
    return [node.name for node in graph_module.graph.nodes if node.op == "call_function" and node.target in seams]


def _canonicalize_pow_tensor_scalar(graph_module: torch.fx.GraphModule) -> int:
    from torchao.quantization.pt2e.utils import get_new_attr_name_with_prefix

    graph = graph_module.graph
    rewritten = 0

    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != torch.ops.aten.pow.Tensor_Scalar:
            continue

        if len(node.args) < 2 or not isinstance(node.args[1], (int, float)):
            continue

        scalar = node.args[1]
        dtype = node.meta["val"].dtype if "val" in node.meta else torch.float32
        device = node.meta["val"].device if "val" in node.meta else torch.device("cpu")
        tensor_value = torch.tensor(float(scalar), dtype=dtype, device=device)

        buffer_name = get_new_attr_name_with_prefix("_pow_scalar_")(graph_module)
        graph_module.register_buffer(buffer_name, tensor_value)

        with graph.inserting_before(node):
            scalar_node = graph.get_attr(buffer_name)
            if "val" in node.meta and hasattr(node.meta["val"], "fake_mode"):
                fake_mode = node.meta["val"].fake_mode
                scalar_node.meta["val"] = fake_mode.from_tensor(tensor_value)

        node.target = torch.ops.aten.pow.Tensor_Tensor
        node.args = (node.args[0], scalar_node)
        rewritten += 1

    if rewritten > 0:
        graph.eliminate_dead_code()
        graph_module.recompile()

    return rewritten


def _untie_shared_weights(wrapper: nn.Module) -> int:
    """Give every nn.Linear its own weight Parameter when it shares one with another
    Linear/Embedding (ExecuTorch's ConvertLinearToConv2d mishandles shared weights)."""
    seen, untied = set(), 0
    for m in wrapper.modules():
        if isinstance(m, nn.Embedding):
            seen.add(id(m.weight))
    for m in wrapper.modules():
        if isinstance(m, nn.Linear):
            if id(m.weight) in seen:
                m.weight = nn.Parameter(m.weight.detach().clone(), requires_grad=False)
                untied += 1
            seen.add(id(m.weight))
    return untied


def _in_layers(node: torch.fx.Node, layer_names) -> bool:
    """Same match as the quantizer's per-layer predicate: any enclosing module."""
    stack = node.meta.get("nn_module_stack", {})
    return any(qname in layer_names for qname, _ in stack.values())


def _split_float_linear_bias(graph_module: torch.fx.GraphModule, quantized_layers) -> list[str]:
    """linear(x, W, b) -> add(linear(x, W), b) for every biased linear outside
    ``quantized_layers`` (those get the 16a16w default config). See
    QNNExportConfig.split_float_linear_bias. Returns the split nodes' module names."""
    graph = graph_module.graph
    split = []
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != torch.ops.aten.linear.default:
            continue
        if len(node.args) < 3 or node.args[2] is None or _in_layers(node, quantized_layers):
            continue
        x, weight, bias = node.args[:3]
        with graph.inserting_before(node):
            linear = graph.call_function(torch.ops.aten.linear.default, (x, weight))
            linear.meta = dict(node.meta)
            add = graph.call_function(torch.ops.aten.add.Tensor, (linear, bias))
            add.meta = dict(node.meta)
        node.replace_all_uses_with(add)
        graph.erase_node(node)
        stack = node.meta.get("nn_module_stack", {})
        split.append(list(stack.values())[-1][0] if stack else node.name)
    if split:
        graph.lint()
        graph_module.recompile()
    return split


def _linear_block_sizes(graph_module: torch.nn.Module, block_layers: dict[str, int]) -> dict[str, tuple]:
    """QnnQuantizer block_size_map (node name -> weight block) for the linear ops of
    LPBQ layers: a (1, group_size) block over the (out, in) weight."""
    sizes, found = {}, set()
    for node in graph_module.graph.nodes:
        if node.op != "call_function" or node.target not in (torch.ops.aten.linear.default,):
            continue
        stack = node.meta.get("nn_module_stack", {})
        if not stack:
            continue
        qname = list(stack.values())[-1][0]
        if qname in block_layers:
            sizes[node.name] = (1, block_layers[qname])
            found.add(qname)
    missing = set(block_layers) - found
    if missing:
        raise RuntimeError(f"QNN export: no linear op found for LPBQ layers {sorted(missing)}.")
    return sizes


def _float_attention_nodes(graph_module) -> list[str]:
    """Nodes kept fp16 inside a quant_scope="all" graph: the attention core of every
    MHACausal (RoPE, KV-cache read/write, scores, mask, softmax, A.V -- everything
    in the attention module except its q/k/v/out linears) and the decoder-level
    mask/RoPE-table slicing. These are rooted in float buffers (RoPE tables,
    mutable KV cache, causal mask) that the QNN quantizer does not observe, which
    makes HTP reject the ops (fp16 input, fixed-point output); and the attention
    scores (|logit| up to ~1e4 plus a -65504 mask) cannot be held by a per-tensor
    16-bit scale anyway. PT2E inserts explicit Q/DQ at the boundaries."""
    names = []
    for node in graph_module.graph.nodes:
        if node.op != "call_function":
            continue
        stack = list(node.meta.get("nn_module_stack", {}).values())
        if not stack:
            continue
        roles = [_export_role(t[1] if isinstance(t, tuple) else t) for t in stack]
        inner = stack[-1][1] if isinstance(stack[-1], tuple) else stack[-1]
        is_linear = issubclass(_module_class(inner) or object, nn.Linear)  # q/k/v/out projections
        if ("attention" in roles and not is_linear) or roles[-1] == "decoder_stack":
            names.append(node.name)
    return names


# EXPORT_ROLE of the blocks/ atoms whose operations QNNExportConfig.float_hidden_states keeps in float16.
_HIDDEN_STATE_ROLES = frozenset({"residual", "norm"})


def _is_hidden_state_node(node: torch.fx.Node) -> bool:
    """Whether ``node`` belongs to a residual join (``AtomicSum``) or a normalisation (``blocks/norm``): the
    ``EXPORT_ROLE`` of its innermost module. Nodes that ExecuTorch's passes create from such a node (with its
    metadata) count too."""
    if node.op != "call_function":
        return False
    stack = list(node.meta.get("nn_module_stack", {}).values())
    if not stack:
        return False
    inner = stack[-1][1] if isinstance(stack[-1], tuple) else stack[-1]
    return _export_role(inner) in _HIDDEN_STATE_ROLES


def _float_hidden_state_nodes(graph_module) -> list[str]:
    """Nodes kept fp16 inside a quant_scope="all" graph by ``QNNExportConfig.float_hidden_states``: every
    residual join and normalisation, so the hidden states between the blocks stay float16 (Quantize/Dequantize
    at the seams: ``_FloatHiddenStateSeams``). A massive activation (Qwen2.5's first token: ~1,590 in one
    channel) otherwise sets the 16-bit step of the residual stream for every token."""
    return [node.name for node in graph_module.graph.nodes if _is_hidden_state_node(node)]


def _discard_after_annotation_passes(quantizer, select) -> None:
    """Make ``quantizer`` leave the nodes named by ``select(graph_module)`` unannotated, chosen after the QNN
    quantiser's own pre-annotation passes (``QnnQuantizer.transform_for_annotation``): ``RecomposeRmsNorm``
    replaces the nodes of a normalisation by a new ``aten.rms_norm`` node, which names taken from the exported
    graph miss. Adds to the nodes ``add_discard_nodes`` gave."""
    transform = quantizer.transform_for_annotation

    def transform_for_annotation(model):
        model = transform(model)
        quantizer.discard_nodes = set(quantizer.discard_nodes) | set(select(model))
        return model

    quantizer.transform_for_annotation = transform_for_annotation


@torch.library.custom_op("tsurgeon::qnn_to_fixed", mutates_args=())
def qnn_to_fixed(x: torch.Tensor) -> torch.Tensor:
    """Seam from a float16 operation to the fixed-point operations reading it, in a QNN graph: lowered to QNN
    Quantize with the encoding in the node's ``QCOM_QUANT_ATTRS``. The identity in PyTorch, so the graph's
    tensors stay float for ExecuTorch's fake-tensor passes (a ``quantize_per_tensor`` node would type them int32
    and, through them, the program's outputs)."""
    return x.clone()


@qnn_to_fixed.register_fake
def _(x):
    return torch.empty_like(x)


@torch.library.custom_op("tsurgeon::qnn_to_float", mutates_args=())
def qnn_to_float(x: torch.Tensor) -> torch.Tensor:
    """Seam from a fixed-point tensor to the float16 operations reading it, in a QNN graph: lowered to QNN
    Dequantize (the source's ``QCOM_QUANT_ATTRS`` give the encoding). The identity in PyTorch."""
    return x.clone()


@qnn_to_float.register_fake
def _(x):
    return torch.empty_like(x)


@functools.lru_cache(maxsize=None)
def _register_float_seam_visitors() -> None:
    """Register the QNN op builders of ``tsurgeon.qnn_to_fixed`` (Quantize) and ``tsurgeon.qnn_to_float``
    (Dequantize) with ExecuTorch's Qualcomm backend, once (``_FloatHiddenStateSeams``,
    ``_DequantizeBeforeFloatLinear``). The tensor types come from the encodings: the source's (fixed point or
    none) and the seam's own (``qnn_to_fixed``: the consumer's; ``qnn_to_float``: none). Their targets are not
    ExecuTorch's quantise/dequantise operations, so ``FoldQDQ`` keeps them and ``NodeVisitor.get_node`` does not
    look through them."""
    import executorch.backends.qualcomm.python.PyQnnManagerAdaptor as PyQnnManager
    from executorch.backends.qualcomm.builders.node_visitor import NodeVisitor
    try:
        from executorch.backends.qualcomm.builders.node_visitor_manager import register_node_visitor
    except ImportError:  # ExecuTorch 1.3
        from executorch.backends.qualcomm.builders.node_visitor import register_node_visitor
    from executorch.backends.qualcomm.builders.qnn_constants import (
        QNN_OP_PACKAGE_NAME_QTI_AISW,
        OpDequantize,
        OpQuantize,
    )

    class _Seam(NodeVisitor):
        qnn_op = None

        def define_node(self, node, nodes_to_wrappers):
            native = PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE
            source, target = [self.define_tensor(n, node, self.get_tensor(n, node), native, nodes_to_wrappers)
                              for n in (node.args[0], node)]
            op = PyQnnManager.PyQnnOpWrapper(node.name, QNN_OP_PACKAGE_NAME_QTI_AISW, self.qnn_op)
            op.AddInputTensors([source])
            op.AddOutputTensors([target])
            return op

    register_node_visitor(type("QnnToFixed", (_Seam,), {"target": ["tsurgeon.qnn_to_fixed.default"],
                                                         "qnn_op": OpQuantize.op_name}))
    register_node_visitor(type("QnnToFloat", (_Seam,), {"target": ["tsurgeon.qnn_to_float.default"],
                                                         "qnn_op": OpDequantize.op_name}))


class _FloatHiddenStateSeams:
    """Edge pass of ``QNNExportConfig.float_hidden_states``: after FoldQDQ and LayoutTransform, before TagQuantIO.

    The quantiser left the hidden-state operations (``_float_hidden_state_nodes``) without annotations, so HTP
    runs them in float16 inside the fixed-point graph, but ExecuTorch has no seams between the two:
    ``AnnotateQuantAttrs`` gives a float operation the encoding of the fixed-point operation that reads it (an
    RmsNorm with a float input and a fixed-point output, which HTP rejects), an operation reading a fixed-point
    tensor gets a fixed-point input, and PT2E's own quantise/dequantise nodes are gone (``FoldQDQ``; QNN's op
    builders also skip every dequantise node, taking it for a frozen weight's). This pass moves that encoding to a
    ``tsurgeon.qnn_to_fixed`` node after each float operation that fixed-point operations read, and inserts a
    ``tsurgeon.qnn_to_float`` node after each fixed-point tensor that float operations read."""

    def __init__(self, edge_program=None):
        self.edge_program = edge_program

    def __call__(self, graph_module: torch.fx.GraphModule):
        from executorch.backends.qualcomm.builders.utils import is_parameter
        from executorch.backends.qualcomm.utils.constants import QCOM_BYPASS_NODE, QCOM_QUANT_ATTRS
        from executorch.exir.dialects._ops import ops as exir_ops
        from executorch.exir.pass_base import PassResult

        graph = graph_module.graph
        floats = [node for node in graph.nodes if _is_hidden_state_node(node)]
        if not floats:
            raise RuntimeError("QNNExportConfig.float_hidden_states: the edge graph has no residual join or "
                               "normalisation (blocks/ atoms with EXPORT_ROLE 'residual' or 'norm').")
        float_set = set(floats)
        for node in floats:
            encoding = node.meta.pop(QCOM_QUANT_ATTRS, None)   # a fixed-point reader's, from AnnotateQuantAttrs
            readers = [user for user in node.users if user not in float_set and user.op != "output"]
            if encoding is None or not readers:
                continue
            with graph.inserting_after(node):
                seam = graph.call_function(exir_ops.edge.tsurgeon.qnn_to_fixed.default, (node,))
            seam.meta["val"] = node.meta["val"]
            seam.meta[QCOM_QUANT_ATTRS] = encoding
            for user in readers:
                user.replace_input_with(node, seam)
        sources = dict.fromkeys(
            arg for node in floats for arg in node.all_input_nodes
            if arg not in float_set and arg.meta.get(QCOM_QUANT_ATTRS) and not arg.meta.get(QCOM_BYPASS_NODE)
            and not is_parameter(arg, self.edge_program))
        for source in sources:
            with graph.inserting_after(source):
                seam = graph.call_function(exir_ops.edge.tsurgeon.qnn_to_float.default, (source,))
            seam.meta["val"] = source.meta["val"]
            for user in [user for user in source.users if user in float_set]:
                user.replace_input_with(source, seam)
        graph.lint()
        graph_module.recompile()
        return PassResult(graph_module, True)


# Operations that write the KV cache of an attention module: index_copy for the mutable
# cache, index_put for io_scatter (functional or in place, before/after functionalisation).
_KV_CACHE_WRITES = {
    torch.ops.aten.index_copy.default, torch.ops.aten.index_copy_.default,
    torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default,
}


def _kv_cache_write_kind(node: torch.fx.Node) -> str | None:
    """``"key"`` or ``"value"``: the cache a KV-cache write updates, from the name of the buffer (``mutable``:
    ``attn.key_cache``) or graph input (``io_scatter``: ``key_caches_<i>``) it writes into. None if the name
    says neither."""
    source = node.args[0] if node.args else None
    while isinstance(source, torch.fx.Node) and source.op == "call_function" and source.args:
        source = source.args[0]   # through the quantise/dequantise pairs of a quantised graph
    if not isinstance(source, torch.fx.Node):
        return None
    name = str(source.target if source.op == "get_attr" else source.name).rsplit(".", 1)[-1]
    return "key" if "key" in name else "value" if "value" in name else None


def _kv_cache_write_predicate(parts=None):
    """Quantiser predicate: the KV-cache writes of every MHACausal (``EXPORT_ROLE ==
    "attention"``), or only those of the caches in ``parts`` (``("value",)``). Giving these nodes an
    8-bit configuration makes the cache, which they produce and the attention reads, an 8-bit
    fixed-point tensor (QNNExportConfig.kv_cache_bits)."""
    def _pred(node: torch.fx.Node) -> bool:
        if node.op != "call_function" or node.target not in _KV_CACHE_WRITES:
            return False
        stack = node.meta.get("nn_module_stack", {}).values()
        if not any(_export_role(t[1] if isinstance(t, tuple) else t) == "attention" for t in stack):
            return False
        return parts is None or _kv_cache_write_kind(node) in parts
    return _pred


def _share_amin_quant_params(graph_module: torch.fx.GraphModule) -> int:
    """Custom annotation of the QNN quantiser: the output of every quantised ``aten.amin`` (HTP ReduceMin)
    takes the scale and zero point of its input. Returns how many it changed.

    A minimum is one of its input values, so the quantisation of its input holds it exactly. The quantiser's
    general rule observes the output on its own instead. The row minimum of masked softmax
    (``blocks/attention/kernels/manual.py``) then gets a near-empty range in a layer whose scores are never
    negative during calibration (empty cache slots score exactly 0, so the minimum stays 0), and HTP cannot
    rescale the scores to it ("scale too large for requant"). A minimum the quantiser left float is skipped."""
    from torchao.quantization.pt2e.quantizer import SharedQuantizationSpec
    from torchao.quantization.pt2e.quantizer.utils import Q_ANNOTATION_KEY

    shared = 0
    for node in graph_module.graph.nodes:
        if node.op != "call_function" or node.target != torch.ops.aten.amin.default:
            continue
        annotation = node.meta.get(Q_ANNOTATION_KEY)
        source = node.args[0]
        if annotation is None or annotation.output_qspec is None or annotation.input_qspec_map.get(source) is None:
            continue
        annotation.output_qspec = SharedQuantizationSpec((source, node))
        shared += 1
    return shared


@functools.lru_cache(maxsize=None)
def _module_class(type_name) -> type | None:
    """Class of an ``nn_module_stack`` entry (a class, or its ``"module.Class"`` name)."""
    if isinstance(type_name, type):
        return type_name
    name = str(type_name).removeprefix("<class '").removesuffix("'>")
    module, _, qualname = name.rpartition(".")
    try:
        return getattr(importlib.import_module(module), qualname)
    except (ImportError, AttributeError, ValueError):
        return None


def _export_role(type_name) -> str | None:
    """``EXPORT_ROLE`` declared by a ``blocks/`` atom (None for any other module)."""
    return getattr(_module_class(type_name), "EXPORT_ROLE", None)


def make_split_graph_blocks_pass(shard_layers):
    """ExecuTorch edge pass inserting ``llama.fallback`` (ExecuTorch's sharding operator)
    at the first node of every block listed in ``shard_layers``: each shard becomes its
    own QNN context."""
    from executorch.backends.qualcomm.utils.constants import QCOM_QUANT_ATTRS
    from executorch.exir.dialects._ops import ops as exir_ops
    from executorch.exir.pass_base import ExportPass, PassResult
    from executorch.extension.llm.custom_ops import model_sharding  # noqa: F401  (registers llama.fallback)

    class SplitGraphBlocks(ExportPass):
        def __init__(self, shard_layers):
            super().__init__()
            self.shard_layers = shard_layers

        def _insert_fallback_op(self, graph_module):
            prev_node = None
            prev_layer = None
            for node in graph_module.graph.nodes:
                if node.op != "call_function" or "nn_module_stack" not in node.meta:
                    continue
                full_qualified_name = list(node.meta["nn_module_stack"].values())[-1][0]
                match = _BLOCK_INDEX.search(full_qualified_name)
                if match is None:
                    continue
                cur_layer = int(match.group(1))
                if cur_layer in self.shard_layers and prev_layer == cur_layer - 1:
                    with graph_module.graph.inserting_after(prev_node):
                        users = list(prev_node.users.keys())
                        inserted_node = graph_module.graph.create_node(
                            "call_function", exir_ops.edge.llama.fallback.default, (prev_node,))
                        inserted_node.meta["val"] = prev_node.meta["val"]
                        if prev_node.meta.get(QCOM_QUANT_ATTRS, None):
                            inserted_node.meta[QCOM_QUANT_ATTRS] = prev_node.meta[QCOM_QUANT_ATTRS]
                        for user in users:
                            user.replace_input_with(prev_node, inserted_node)
                prev_layer = cur_layer
                prev_node = node

        def call(self, graph_module):
            self._insert_fallback_op(graph_module)
            graph_module.recompile()
            return PassResult(graph_module, True)

    return SplitGraphBlocks
