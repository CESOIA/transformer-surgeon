"""export/exporter.py and export/backends/: registry, real exports (capability-gated), graph passes."""
import copy
import json
import os

import numpy as np
import pytest
import torch

from _helpers import capabilities as caps
from _helpers.model_factory import FAMILIES
from transformersurgeon.export import (
    EXPORTERS, BackendExportConfig, build_wrapper, build_zero_caches, convert_for_export, export_to_backend,
    extract_layer_quant_info, get_exporter,
)
from transformersurgeon.export.exporter import resolve_components

CACHE = 16
IO_INPLACE = {"cache_impl": "io_inplace", "max_cache_len": CACHE}


def _model(dtype=torch.float32, quantize_mlp=False):
    torch.manual_seed(0)
    spec = FAMILIES["qwen2"]
    model = spec.build().to(dtype).eval()
    model.config.dtype = dtype  # the converted decoder allocates its cache in the config dtype
    if quantize_mlp:
        mgr = spec.manager(model)
        mgr.set("quantization", "precision", 8, criteria="mlp")
        mgr.set("quantization", "granularity", "per_channel", criteria="mlp")
        mgr.apply(hard=True, show_progress=False)
    return model


def _components(model, options):
    return {"embedding": model.get_input_embeddings(), "decoder": convert_for_export(model, options=options)["text"],
            "final_layer": model.lm_head, "config": model.config}


# --------------------------------------------------------------------------- #
# Registry and component resolution
# --------------------------------------------------------------------------- #
def test_every_backend_is_registered():
    get_exporter("onnx")  # importing the backends registers them
    assert set(EXPORTERS) == {"xnnpack", "qnn", "onnx", "tensorrt"}
    with pytest.raises(ValueError, match="Unknown export backend"):
        get_exporter("nope")


def test_exporter_rejects_a_config_of_another_backend(tmp_path):
    from transformersurgeon.export.backends import XNNPACKExportConfig

    with pytest.raises(TypeError, match="ONNXExportConfig"):
        get_exporter("onnx").export(_model(), XNNPACKExportConfig(output_path=str(tmp_path / "m.pte")))
    with pytest.raises(ValueError, match="config"):
        export_to_backend(_model(), None)
    assert issubclass(XNNPACKExportConfig, BackendExportConfig)


def test_resolve_components_accepts_model_dict_and_tuple():
    model = _model()
    emb, decoder, head, config = resolve_components(model, convert_options=IO_INPLACE)
    assert emb is model.get_input_embeddings() and head is model.lm_head and config is model.config
    assert decoder.cache_impl == "io_inplace" and len(decoder.blocks) == 2
    assert resolve_components((emb, decoder, head)) == (emb, decoder, head, None)
    assert resolve_components({"embedding": emb, "decoder": decoder, "final_layer": head})[3] is None
    with pytest.raises(TypeError):
        resolve_components(object())


def test_float_type_exports_copies_and_leaves_the_callers_model_alone(tmp_path):
    """float_type casts copies of the components (one deep copy, so a tied weight stays tied): the embedding and
    output head handed to the backend are the caller's own, and their dtype must not change. Components already
    in that dtype are handed on as they are."""
    from transformersurgeon.export.exporter import Exporter

    class Components(Exporter):   # returns what a backend's lower() would receive
        backend = "onnx"

        def lower(self, components, config):
            return components

    def export(model):
        config = BackendExportConfig(output_path=str(tmp_path / "m"), backend="onnx", max_seq_len=CACHE,
                                     float_type=torch.float32)
        return Components().export(model, config)

    model = _model(torch.float16)
    model.lm_head.weight = model.get_input_embeddings().weight   # tied, as many checkpoints are
    got = export(model)
    parts = [got["embedding"], got["decoder"], got["final_layer"]]
    assert {p.dtype for m in parts for p in m.parameters() if p.is_floating_point()} == {torch.float32}
    assert got["final_layer"].weight is got["embedding"].weight
    assert model.get_input_embeddings().weight.dtype == model.lm_head.weight.dtype == torch.float16

    model = _model()
    got = export(model)
    assert got["embedding"] is model.get_input_embeddings() and got["final_layer"] is model.lm_head


# --------------------------------------------------------------------------- #
# Real exports
# --------------------------------------------------------------------------- #
@caps.requires_onnx
def test_onnx_export_uses_the_backend_default_cache_and_writes_the_manifest(tmp_path):
    import onnx

    from transformersurgeon.export.backends import ONNXExportConfig

    cfg = ONNXExportConfig(output_path=str(tmp_path / "model.onnx"), max_input_len=8,
                           convert_options={"max_cache_len": CACHE})
    result = export_to_backend(_model(), cfg)
    graph = onnx.load(result.onnx_path, load_external_data=False).graph
    assert [n.op_type for n in graph.node].count("TensorScatter") == 4  # 2 layers x (key, value)
    assert [i.name for i in graph.input][:4] == ["input_ids", "pos_id", "past_key_0", "past_key_1"]
    manifest = json.load(open(result.manifest_path))
    assert manifest["cache_impl"] == "io_inplace" and manifest["max_input_len"] == 8
    assert manifest["caches"][0]["key"]["shape"] == [1, 2, CACHE, 16]


@caps.requires_onnx
def test_onnx_export_rejects_an_unsupported_cache(tmp_path):
    from transformersurgeon.export.backends import ONNXExportConfig

    cfg = ONNXExportConfig(output_path=str(tmp_path / "m.onnx"), convert_options={"cache_impl": "mutable"})
    with pytest.raises(ValueError, match="mutable"):
        export_to_backend(_model(), cfg)


@caps.requires_tensorrt
def test_tensorrt_engine_matches_the_eager_wrapper(tmp_path):
    from transformersurgeon.export.backends import TensorRTExportConfig
    from transformersurgeon.export.backends.tensorrt.session import TensorRTLLMSession

    options = {**IO_INPLACE, "rmsnorm_impl": "rmsnorm_upcast"}
    cfg = TensorRTExportConfig(output_path=str(tmp_path / "model.onnx"), max_input_len=8, convert_options=options)
    result = export_to_backend(_model(torch.float16), cfg)
    assert os.path.isfile(result.engine_path)

    prompt = torch.tensor([3, 17, 42, 5, 99])
    session = TensorRTLLMSession(result.manifest_path)
    session.prefill(prompt)
    wrapper = build_wrapper(_components(_model(torch.float16), options)).cuda().eval()
    keys, values = build_zero_caches(wrapper.decoder)
    with torch.no_grad():
        ref = wrapper(prompt.cuda(), torch.tensor([0]).cuda(), [k.cuda() for k in keys], [v.cuda() for v in values])[0]
    torch.testing.assert_close(session.logits.float(), ref.float(), atol=3e-2, rtol=3e-2)


@caps.requires_executorch
def test_xnnpack_export_writes_a_program(tmp_path):
    from transformersurgeon.export.backends import XNNPACKExportConfig

    pte = str(tmp_path / "model.pte")
    cfg = XNNPACKExportConfig(output_path=pte, max_seq_len=CACHE, run_weight_mismatch_check=False, verbose=False)
    result = export_to_backend(_components(_model(quantize_mlp=True), {"max_cache_len": CACHE}), cfg)
    assert os.path.getsize(pte) > 0 and result.pte_path == pte and os.path.isfile(result.manifest_path)


@caps.requires_executorch
def test_xnnpack_torchao_path_rejects_weight_groups_xnnpack_cannot_hold(tmp_path):
    """XNNPACK groups only 4-bit weights, in groups of a multiple of 32 values. ExecuTorch checks both only deep in
    its lowering (an AssertionError minutes into a large export); the exporter says so before tracing."""
    from transformersurgeon.export.backends import XNNPACKExportConfig

    def model(bits, group_size):
        m = _model()
        manager = FAMILIES["qwen2"].manager(m)
        for key, value in {"precision": bits, "granularity": "per_group", "group_size": group_size,
                           "precision_activation": 8, "method_activation": "dynamic_per_token"}.items():
            manager.set("quantization", key, value, criteria="mlp")
        manager.apply(hard=True, show_progress=False)
        return m

    cfg = XNNPACKExportConfig(output_path=str(tmp_path / "m.pte"), max_seq_len=CACHE, quant_path="torchao",
                              run_weight_mismatch_check=False, verbose=False)
    with pytest.raises(ValueError, match="groups only 4-bit weights.*per_channel"):
        export_to_backend(model(8, 32), cfg)
    with pytest.raises(ValueError, match="multiple of 32"):
        export_to_backend(model(4, 16), cfg)
    assert not os.path.exists(cfg.output_path)


@caps.requires_qnn
def test_qnn_export_writes_a_program(tmp_path):
    from transformersurgeon.export.backends import QNNExportConfig

    pte = str(tmp_path / "model.pte")
    # Whole-graph quantization (vendor recipe): the float/quantized seams of the
    # default scope do not all lower on the HTP of this toolchain version.
    cfg = QNNExportConfig(output_path=pte, soc_model="SM8850", max_seq_len=CACHE, quant_scope="all",
                          calibration_token_ids=[[(i * 37 + j * 11) % 256 for j in range(8)] for i in range(2)],
                          run_weight_mismatch_check=False, verbose=False)
    result = export_to_backend(_components(_model(quantize_mlp=True), {"max_cache_len": CACHE}), cfg)
    assert os.path.getsize(pte) > 0 and os.path.isfile(result.manifest_path)


def _global_symbol_library(name):
    """Path of the library that provides ``name`` in the process's global symbol scope."""
    import ctypes

    class DlInfo(ctypes.Structure):
        _fields_ = [("fname", ctypes.c_char_p), ("fbase", ctypes.c_void_p), ("sname", ctypes.c_char_p),
                    ("saddr", ctypes.c_void_p)]

    info = DlInfo()
    address = ctypes.cast(getattr(ctypes.CDLL(None), name), ctypes.c_void_p)
    ctypes.CDLL("libc.so.6").dladdr(address, ctypes.byref(info))
    return info.fname.decode()


@caps.requires_qnn
def test_qnn_export_leaves_the_cxx_exception_symbols_to_gccs_runtime(tmp_path):
    """The QNN SDK brings LLVM's libc++abi and libunwind into the global symbol scope; the exporter puts GCC's
    runtime there first, otherwise a GCC-built library loaded afterwards (ONNX Runtime) segfaults as it loads."""
    from transformersurgeon.export.backends import QNNExportConfig

    cfg = QNNExportConfig(output_path=str(tmp_path / "model.pte"), soc_model="SM8850", max_seq_len=CACHE,
                          quant_scope="all",
                          calibration_token_ids=[[(i * 37 + j * 11) % 256 for j in range(8)] for i in range(2)],
                          run_weight_mismatch_check=False, verbose=False)
    export_to_backend(_components(_model(quantize_mlp=True), {"max_cache_len": CACHE}), cfg)
    assert "libstdc++" in _global_symbol_library("__cxa_throw")
    assert "libgcc_s" in _global_symbol_library("_Unwind_Resume")


@caps.requires_qnn
def test_qnn_quantize_float_model_requires_quant_scope_all(tmp_path):
    from transformersurgeon.export.backends import QNNExportConfig

    cfg = QNNExportConfig(output_path=str(tmp_path / "m.pte"), soc_model="SM8850", max_seq_len=CACHE,
                          quant_scope="linear", quantize_float_model=True, run_weight_mismatch_check=False,
                          verbose=False)
    with pytest.raises(ValueError, match="quantize_float_model"):
        export_to_backend(_components(_model(), {"max_cache_len": CACHE}), cfg)


def test_qnn_quant_scope_all_traces_in_float32():
    from transformersurgeon.export.backends import QNNExportConfig

    assert QNNExportConfig(output_path="m.pte", quant_scope="all").float_type == torch.float32
    assert QNNExportConfig(output_path="m.pte", quant_scope="linear").float_type is None
    assert QNNExportConfig(output_path="m.pte", quant_scope="all", float_type=torch.float16).float_type == torch.float16


@caps.requires_qnn
def test_qnn_quant_scope_all_exports_a_float16_model(tmp_path):
    """Traced in float16, a quant_scope="all" graph keeps float16 casts next to its fixed-point tensors: HTP
    rejects those operations ("mismatching datatypes 0x216 != 0x416") and the lowering fails. The export traces a
    float32 copy instead, and the caller's model keeps its float16 weights."""
    from transformersurgeon.export.backends import QNNExportConfig

    model = _model(torch.float16, quantize_mlp=True)
    pte = str(tmp_path / "model.pte")
    cfg = QNNExportConfig(output_path=pte, soc_model="SM8850", max_seq_len=CACHE, quant_scope="all",
                          convert_options={"max_cache_len": CACHE},
                          calibration_token_ids=[[(i * 37 + j * 11) % 256 for j in range(8)] for i in range(2)],
                          run_weight_mismatch_check=False, verbose=False)
    export_to_backend(model, cfg)
    assert os.path.getsize(pte) > 0
    assert model.get_input_embeddings().weight.dtype == model.lm_head.weight.dtype == torch.float16


@caps.requires_qnn
def test_qnn_quantize_float_model_lowers_an_uncompressed_model_as_fixed_point(tmp_path):
    from transformersurgeon.export.backends import QNNExportConfig

    # Activation-only reference: no compression-quantized linear, yet the graph is 16a16w everywhere.
    options = {"max_cache_len": CACHE, "use_sdpa": False, "masked_softmax": True}
    tokens = [5, 17, 99, 3, 42, 200, 7, 64]

    def logits(module):
        out = []
        with torch.no_grad():
            for pos, tok in enumerate(tokens):
                o = module(torch.tensor([tok]), torch.tensor([pos]))
                out.append((o[0] if isinstance(o, (tuple, list)) else o).float().reshape(-1))
        return torch.stack(out)

    ref = logits(build_wrapper(_components(_model(), options)).eval())
    cfg = QNNExportConfig(output_path=str(tmp_path / "m.pte"), soc_model="SM8850", max_seq_len=CACHE,
                          convert_options=options, quant_scope="all", quantize_float_model=True,
                          keep_reference_module=True,
                          calibration_token_ids=[[(i * 37 + j * 11) % 256 for j in range(CACHE)] for i in range(4)],
                          run_weight_mismatch_check=False, verbose=False)
    gm = export_to_backend(_components(_model(), options), cfg).reference_module
    targets = {str(n.target) for n in gm.graph.nodes if n.op == "call_function"}
    assert any("quantize_per_tensor" in t for t in targets), "no activation fake-quant in the reference"
    assert any("quantize_per_channel" in t for t in targets), "no 16-bit weight fake-quant in the reference"
    fq = logits(gm)
    assert bool((fq.argmax(-1) == ref.argmax(-1)).all()) and (fq - ref).abs().max().item() < 0.1


@caps.requires_qnn
def test_qnn_masked_softmax_minimum_takes_the_quantisation_of_its_input(tmp_path):
    """The row minimum of masked softmax is one of the scores, so it needs no range of its own. With one, a
    minimum that stays 0 through calibration gets a near-empty range, and HTP cannot rescale the scores to it
    ("scale too large for requant")."""
    from transformersurgeon.export.backends import QNNExportConfig

    model = _model(quantize_mlp=True)
    cfg = QNNExportConfig(output_path=str(tmp_path / "model.pte"), soc_model="SM8850", max_seq_len=CACHE,
                          convert_options={"max_cache_len": CACHE, "masked_softmax": True}, quant_scope="all",
                          keep_reference_module=True,
                          calibration_token_ids=[[(i * 37 + j * 11) % 256 for j in range(CACHE)] for i in range(4)],
                          run_weight_mismatch_check=False, verbose=False)
    graph = export_to_backend(model, cfg).reference_module.graph
    minima = [n for n in graph.nodes if n.op == "call_function" and n.target == torch.ops.aten.amin.default]
    assert len(minima) == model.config.num_hidden_layers
    for minimum in minima:
        (dequantize,), (quantize,) = minimum.all_input_nodes, minimum.users
        assert dequantize.target.__name__ == "dequantize_per_tensor.default"
        assert quantize.target.__name__ == "quantize_per_tensor.default"
        assert quantize.args[1:] == dequantize.args[1:]  # scale, zero point, integer range, dtype


def _float_linears_read_quantised_inputs(reference):
    """A copy of QNN's fake-quantised model in which each float linear whose input another (quantised) linear
    quantises reads that input quantised and dequantised: on HTP it is one fixed-point tensor for both. Returns the
    copy and how many linears it changed."""
    module = copy.deepcopy(reference)
    qd = torch.ops.quantized_decomposed
    changed = 0
    for node in list(module.graph.nodes):
        if node.target != torch.ops.aten.linear.default or node.args[1].op != "get_attr":
            continue   # not a linear, or a quantised one (its weight goes through a dequantise node)
        x = node.args[0]
        quantize = next((user for user in x.users if user.target == qd.quantize_per_tensor.default), None)
        if quantize is None:
            continue
        with module.graph.inserting_before(node):
            codes = module.graph.call_function(qd.quantize_per_tensor.default, (x, *quantize.args[1:]))
            node.replace_input_with(x, module.graph.call_function(qd.dequantize_per_tensor.default,
                                                                  (codes, *quantize.args[1:])))
        changed += 1
    module.recompile()
    return module, changed


@caps.requires_qnn
def test_qnn_float_linear_next_to_a_quantised_one_reads_dequantised_values(tmp_path, monkeypatch):
    """quant_scope="linear" with only q_proj and gate_proj quantised (8a8w): the float k_proj, v_proj and up_proj
    read the RMSNorm outputs those two quantise, which HTP holds as uint8 codes. Run token by token on Qualcomm's x86
    HTP simulator, the program reproduces its fake-quantised model with those inputs dequantised. (A QNN Cast in
    front of the float linears passed them the raw codes: relative error 1.46.)"""
    from executorch.backends.qualcomm._passes import RecomposeRmsNorm
    from executorch.exir.pass_base import PassResult

    from transformersurgeon.export.backends import QNNExportConfig

    # A decomposed RMSNorm: ExecuTorch 1.5.1 fuses every RMSNorm atom into one aten.rms_norm, which HTP rejects with
    # a float input and a fixed-point output and which has no CPU kernel (the export fails). Decomposed, its last
    # multiply runs on the CPU.
    monkeypatch.setattr(RecomposeRmsNorm, "call", lambda self, graph_module: PassResult(graph_module, False))
    model = _model()
    manager = FAMILIES["qwen2"].manager(model)
    for layer in ("q_proj", "gate_proj"):
        manager.set("quantization", "precision", 8, criteria=layer)
        manager.set("quantization", "granularity", "per_channel", criteria=layer)
    manager.apply(hard=True, show_progress=False)
    options = {"max_cache_len": CACHE}
    pte = str(tmp_path / "model.pte")
    cfg = QNNExportConfig(output_path=pte, max_seq_len=CACHE, quant_scope="linear", keep_reference_module=True,
                          calibration_token_ids=[[(i * 37 + j * 11) % 256 for j in range(CACHE)] for i in range(4)],
                          convert_options=options, run_weight_mismatch_check=False, verbose=False)
    reference = export_to_backend(_components(model, options), cfg).reference_module
    dequantised, changed = _float_linears_read_quantised_inputs(reference)
    assert changed == 3 * model.config.num_hidden_layers   # k_proj, v_proj, up_proj

    from executorch.runtime import Runtime

    runtime = Runtime.get()
    if not runtime.backend_registry.is_available("QnnBackend"):
        pytest.skip("ExecuTorch's runtime has no QNN backend (the x86 HTP simulator)")
    method = runtime.load_program(pte).load_method("forward")
    logits = lambda out: (out[0] if isinstance(out, (tuple, list)) else out).reshape(-1)
    got, expected, fake_quantised = [], [], []
    with torch.no_grad():
        for position, token in enumerate([3, 17, 42, 5, 99, 7]):
            args = [torch.tensor([token]), torch.tensor([position])]
            got.append(logits(method.execute(args)))
            expected.append(logits(dequantised(*args)))
            fake_quantised.append(logits(reference(*args)))
    got, expected, fake_quantised = torch.stack(got), torch.stack(expected), torch.stack(fake_quantised)
    relative = lambda a, b: ((a - b).norm() / b.norm()).item()
    assert relative(got, expected) < 1e-2            # measured 0.0026 (1.46 with the old QNN Cast)
    assert relative(got, fake_quantised) < 5e-2      # measured 0.015: the float linears' inputs rounded to 8 bits


@caps.requires_qnn
def test_qnn_export_of_a_model_folder_without_a_tokenizer_is_calibrated(tmp_path):
    """A model loaded from a folder without tokenizer files (as generate_models.py --tiny writes it), exported without
    calibration_token_ids: the built-in sentences give no tokens, so calibration runs on random tokens. It used to
    run no pass at all: the 4-bit block-quantised (LPBQ) MLP failed in convert_pt2e ("Expecting original_dtype to be
    populated"), and without such layers the program computed garbage."""
    from transformersurgeon.export.backends import QNNExportConfig

    folder = tmp_path / "model"
    base = _model()
    base.save_pretrained(folder)  # config and weights only
    model = type(base).from_pretrained(folder).eval()
    manager = FAMILIES["qwen2"].manager(model)
    for key, value in {"precision": 4, "granularity": "per_group", "group_size": 32, "group_scale_bits": 4}.items():
        manager.set("quantization", key, value, criteria="mlp")
    manager.apply(hard=True, show_progress=False)
    options = {"max_cache_len": CACHE}
    cfg = QNNExportConfig(output_path=str(tmp_path / "model.pte"), soc_model="SM8850", max_seq_len=CACHE,
                          quant_scope="all", keep_reference_module=True, convert_options=options,
                          run_weight_mismatch_check=False, verbose=False)
    with pytest.warns(UserWarning, match="random tokens"):
        reference = export_to_backend(_components(model, options), cfg).reference_module

    def logits(module):
        out = []
        with torch.no_grad():
            for pos, tok in enumerate([3, 17, 42, 5, 99, 7]):
                o = module(torch.tensor([tok]), torch.tensor([pos]))
                out.append((o[0] if isinstance(o, (tuple, list)) else o).float().reshape(-1))
        return torch.stack(out)

    eager = logits(build_wrapper(_components(model, options)).eval())
    fake_quantised = logits(reference)
    # Measured 0.046 (16-bit activations with ranges from random tokens); uncalibrated ranges give about 1.
    assert ((fake_quantised - eager).norm() / eager.norm()).item() < 0.1


# --------------------------------------------------------------------------- #
# Backend graph passes
# --------------------------------------------------------------------------- #
def test_qnn_split_float_linear_bias_moves_only_float_biases_and_keeps_outputs():
    pytest.importorskip("torchao")
    pytest.importorskip("executorch")
    from torch.export import export as torch_export

    from transformersurgeon.export.backends.qnn.passes import (
        _decompose_wrap_with_set_grad_enabled, _split_float_linear_bias,
    )

    wrapper = build_wrapper(_components(_model(quantize_mlp=True), {"max_cache_len": CACHE})).eval()
    layer_info = extract_layer_quant_info(wrapper)
    inputs = (torch.tensor([3]), torch.tensor([0]))
    with torch.inference_mode():
        gm = torch_export(wrapper, inputs).module()
    _decompose_wrap_with_set_grad_enabled(gm)
    with torch.no_grad():
        before = gm(*inputs).clone()

    split = _split_float_linear_bias(gm, frozenset(layer_info))
    # Only q/k/v carry a bias, and they are not quantized; the MLP linears are left alone.
    assert sorted(split) == sorted(f"decoder.blocks.{i}.attn.{p}" for i in range(2) for p in ("q_proj", "k_proj", "v_proj"))
    for name, buf in gm.named_buffers():  # same empty KV state for the second run
        if name.endswith("_cache"):
            buf.zero_()
    with torch.no_grad():
        torch.testing.assert_close(gm(*inputs), before, rtol=1e-5, atol=1e-5)


def test_execution_features_reduce_a_graph_summary():
    from transformersurgeon.export.graph_summary import EXECUTION_FEATURES, execution_features

    summary = {"format": "executorch", "partitions": {"XnnpackBackend": 3},
               "cpu_ops": {"aten.index_put.default": 4, "aten.mean.dim": 2}, "delegated_ops": {},
               "linear_kernels": ["float", "channel8", "channel8", "group4", "float"], "qdq_ops": 9, "convert_ops": 5,
               "kv_cache_read_ops": 0}
    events = execution_features(summary)
    assert tuple(events) == EXECUTION_FEATURES
    assert events == {"partitions": 3, "cpu_fallback_ops": 6, "convert_ops": 5, "qdq_ops": 9, "kernel_switches": 3,
                      "kv_cache_read_ops": 0}
    # An ONNX graph is one graph for its runtime; where it runs is the runtime's choice.
    assert execution_features({**summary, "format": "onnx", "partitions": {}, "cpu_ops": {}})["partitions"] == 1


def test_qnn_float_hidden_state_nodes_are_the_residual_joins_and_normalisations():
    from torch.export import export as torch_export

    from transformersurgeon.export.backends.qnn.passes import _float_hidden_state_nodes

    wrapper = build_wrapper(_components(_model(), {"max_cache_len": CACHE})).eval()
    with torch.inference_mode():
        gm = torch_export(wrapper, (torch.tensor([3]), torch.tensor([0]))).module()
    chosen = [node for node in gm.graph.nodes if node.name in set(_float_hidden_state_nodes(gm))]
    module = lambda node: list(node.meta["nn_module_stack"].values())[-1][0]   # innermost module path
    blocks = range(len(wrapper.decoder.blocks))
    # Every normalisation (the final one too) and residual join, and nothing of the attention, MLP or head.
    assert {module(node) for node in chosen} == {"decoder.norm"} | {
        f"decoder.blocks.{i}.{name}" for i in blocks for name in ("norm_in", "norm_out", "atomic_sum")}
    joins = [node for node in chosen if module(node).endswith("atomic_sum")]
    assert [node.target for node in joins] == [torch.ops.aten.add.Tensor] * 2 * len(blocks)
    # The whole normalisation: the max-abs rescale (rmsnorm_prescaled) and the RMS operations.
    assert {torch.ops.aten.abs.default, torch.ops.aten.rsqrt.default} <= {node.target for node in chosen}


def test_qnn_float_hidden_states_requires_quant_scope_all():
    from transformersurgeon.export.backends import QNNExportConfig
    from transformersurgeon.export.backends.qnn.exporter import QNNExporter

    assert QNNExportConfig(output_path="x").float_hidden_states is False
    config = QNNExportConfig(output_path="x", quant_scope="linear", float_hidden_states=True)
    with pytest.raises(ValueError, match="float_hidden_states requires quant_scope='all'"):
        QNNExporter().lower(_components(_model(), {"max_cache_len": CACHE}), config)


def test_qnn_share_amin_quant_params_skips_a_minimum_the_quantiser_left_float():
    pytest.importorskip("torchao")
    from torch.export import export as torch_export

    from transformersurgeon.export.backends.qnn.passes import _share_amin_quant_params

    class RowMinimum(torch.nn.Module):
        def forward(self, scores):
            return torch.amin(scores, dim=-1, keepdim=True) - 20

    gm = torch_export(RowMinimum(), (torch.rand(2, 4),)).module()
    assert any(node.target == torch.ops.aten.amin.default for node in gm.graph.nodes)
    # float_attention_core=True and quant_scope="linear" leave the attention core without annotations.
    assert _share_amin_quant_params(gm) == 0
    assert not any("quantization_annotation" in node.meta for node in gm.graph.nodes)


def _onnx_graph(nodes, inits, x_shape, y_shape):
    from onnx import TensorProto, helper

    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT16, x_shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT16, y_shape)], inits)
    return helper.make_model(graph)


@caps.requires_onnx
def test_fp32_accumulate_lrd_only_touches_low_rank_gemms():
    from onnx import TensorProto, helper, numpy_helper

    from transformersurgeon.export.backends.tensorrt.precision_passes import fp32_accumulate_lrd

    f16 = lambda name, shape: numpy_helper.from_array(np.zeros(shape, np.float16), name)
    model = _onnx_graph(
        [helper.make_node("Gemm", ["x", "a.linear_V.weight"], ["h"], transB=1, name="a_v"),
         helper.make_node("Gemm", ["h", "a.weight"], ["z"], transB=1, name="a_u"),
         helper.make_node("Gemm", ["z", "b.weight"], ["y"], transB=1, name="b")],
        [f16("a.linear_V.weight", (4, 8)), f16("a.weight", (8, 4)), f16("b.weight", (8, 8))], [1, 8], [1, 8])
    manifest = {}
    fp32_accumulate_lrd(model, manifest)
    assert manifest["graph_passes"] == [{"name": "fp32_accumulate_lrd", "gemms": 2}]
    gemms = {n.name: n for n in model.graph.node if n.op_type == "Gemm"}
    assert all("__acc32_" in i for n in ("a_v", "a_u") for i in gemms[n].input)
    assert list(gemms["b"].input) == ["z", "b.weight"]
    assert all(i.data_type == TensorProto.FLOAT16 for i in model.graph.initializer)


@caps.requires_onnx
def test_fp32_attention_scores_wraps_the_score_path_in_casts():
    import onnx
    from onnx import TensorProto, helper

    from transformersurgeon.export.backends.tensorrt.attention_passes import fp32_attention_scores

    model = _onnx_graph(
        [helper.make_node("MatMul", ["x", "x"], ["s"], name="mm"),
         helper.make_node("Add", ["s", "x"], ["m"], name="add"),
         helper.make_node("Softmax", ["m"], ["y"], name="sm")], [], [4, 4], [4, 4])
    manifest = {}
    fp32_attention_scores(model, manifest)
    assert manifest["graph_passes"] == [{"name": "fp32_attention_scores", "patterns": 1}]
    casts = [helper.get_attribute_value(n.attribute[0]) for n in model.graph.node if n.op_type == "Cast"]
    assert casts.count(TensorProto.FLOAT) == 3 and casts.count(TensorProto.FLOAT16) == 1
    assert model.graph.node[-1].output[0] == "y"  # consumers still read the fp16 output name
    onnx.checker.check_model(model)
    with pytest.raises(RuntimeError, match="no MatMul"):
        fp32_attention_scores(_onnx_graph([helper.make_node("Relu", ["x"], ["y"])], [], [4], [4]))
