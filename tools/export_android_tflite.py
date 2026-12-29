#!/usr/bin/env python3
"""
Self-contained converter & quantizer for 4x-ClearRealityV1 (SPAN architecture)
targeting PICO Space Pro / Qualcomm Hexagon HTP v81 NPU (LiteRT + QNN delegate).

Produces two TFLite variants per resolution (144 / 160 / 192):
  - clearreality_4x_{size}_w8a8_split.tflite (~467 KB):
      Algebraic Split-Concat PURE W8A8 (INT8 weights + INT8 activations, UINT8 [0..255] I/O).
      Splits SPAN's single high-variance Concat->1x1 Conv into 4 independent INT8 1x1 Convs + Adds,
      fitting inside Hexagon VTCM SRAM with zero Concat quantization crush.
  - clearreality_4x_{size}_f32io.tflite (~1.64 MB):
      Exact unquantized FP32/FP16-on-HTP graph (FLOAT32 [0..1] I/O).

Usage:
  python tools/export_android_tflite.py ^
      --weights 4x-ClearRealityV1.pth ^
      --out-dir Assets/StreamingAssets/NpuModels ^
      --sizes 144 160 192
  # Optionally provide real images for W8A8 activation calibration:
  python tools/export_android_tflite.py ^
      --weights 4x-ClearRealityV1.pth ^
      --out-dir Assets/StreamingAssets/NpuModels ^
      --calib-dir path/to/sample_images
"""
import argparse
import importlib
import os
import sys
import tempfile
import types

import flatbuffers
import numpy as np
import onnx
import tflite
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from PIL import Image
from tflite import ActivationFunctionType, BuiltinOperator, BuiltinOptions, Padding, TensorType

_Model = importlib.import_module("tflite.Model")
_SubGraph = importlib.import_module("tflite.SubGraph")
_Tensor = importlib.import_module("tflite.Tensor")
_Buffer = importlib.import_module("tflite.Buffer")
_Operator = importlib.import_module("tflite.Operator")
_OperatorCode = importlib.import_module("tflite.OperatorCode")
_QuantizationParameters = importlib.import_module("tflite.QuantizationParameters")
_Conv2DOptions = importlib.import_module("tflite.Conv2DOptions")
_ConcatenationOptions = importlib.import_module("tflite.ConcatenationOptions")
_DepthToSpaceOptions = importlib.import_module("tflite.DepthToSpaceOptions")
_AddOptions = importlib.import_module("tflite.AddOptions")
_MulOptions = importlib.import_module("tflite.MulOptions")
_SubOptions = importlib.import_module("tflite.SubOptions")
_QuantizeOptions = importlib.import_module("tflite.QuantizeOptions")
_MaximumMinimumOptions = importlib.import_module("tflite.MaximumMinimumOptions")


class _DummyMod(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


def _install_torchvision_stub():
    tv = _DummyMod("torchvision")
    tv_t = _DummyMod("torchvision.transforms")
    tv_tf = _DummyMod("torchvision.transforms.functional")
    tv_tf.InterpolationMode = object
    tv_t.functional = tv_tf
    tv.transforms = tv_t
    sys.modules.setdefault("torchvision", tv)
    sys.modules.setdefault("torchvision.transforms", tv_t)
    sys.modules.setdefault("torchvision.transforms.functional", tv_tf)
    sys.modules.setdefault("torchvision.ops", _DummyMod("torchvision.ops"))
    sys.modules.setdefault("torchvision.models", _DummyMod("torchvision.models"))


# ---------------------------------------------------------------------------
# FlatBuffer TFLite Graph Builders
# ---------------------------------------------------------------------------

class _BaseTFLiteBuilder:
    OP_VERSIONS = {
        BuiltinOperator.CONV_2D: 3,
        BuiltinOperator.ADD: 2,
        BuiltinOperator.SUB: 2,
        BuiltinOperator.MUL: 2,
        BuiltinOperator.LOGISTIC: 2,
        BuiltinOperator.CONCATENATION: 2,
        BuiltinOperator.DEPTH_TO_SPACE: 1,
        BuiltinOperator.QUANTIZE: 2,
    }

    def __init__(self, description: str, use_quant_versions: bool = True):
        self.description = description
        self.use_quant_versions = use_quant_versions
        self.buffers = [b""]
        self.tensors = []
        self.opcodes = []
        self.opcode_map = {}
        self.ops = []
        self.input_ids = []
        self.output_ids = []

    def add_buffer(self, raw: bytes) -> int:
        idx = len(self.buffers)
        self.buffers.append(raw)
        return idx

    def add_tensor(
        self,
        name: str,
        shape: list,
        ttype: int,
        data: np.ndarray = None,
        scales=None,
        zero_points=None,
        qdim: int = 0,
    ) -> int:
        buf_idx = self.add_buffer(np.ascontiguousarray(data).tobytes()) if data is not None else 0
        tid = len(self.tensors)
        self.tensors.append(
            {
                "name": name,
                "shape": [int(x) for x in shape],
                "type": int(ttype),
                "buffer": int(buf_idx),
                "scales": [float(s) for s in scales] if scales is not None else None,
                "zps": [int(z) for z in zero_points] if zero_points is not None else None,
                "qdim": int(qdim),
            }
        )
        return tid

    def get_opcode(self, code: int) -> int:
        if code not in self.opcode_map:
            self.opcode_map[code] = len(self.opcodes)
            self.opcodes.append(int(code))
        return self.opcode_map[code]

    def add_op(self, code: int, inputs: list, outputs: list, opt_type: int = 0, opt_fn=None):
        self.ops.append(
            {
                "opcode_idx": self.get_opcode(code),
                "inputs": [int(x) for x in inputs],
                "outputs": [int(x) for x in outputs],
                "opt_type": int(opt_type),
                "opt_fn": opt_fn,
            }
        )

    def serialize(self) -> bytes:
        b = flatbuffers.Builder(1024 * 1024)

        buf_offsets = []
        for raw in self.buffers:
            dv = b.CreateByteVector(raw) if len(raw) > 0 else 0
            _Buffer.BufferStart(b)
            if dv:
                _Buffer.BufferAddData(b, dv)
            buf_offsets.append(_Buffer.BufferEnd(b))
        _Model.ModelStartBuffersVector(b, len(buf_offsets))
        for off in reversed(buf_offsets):
            b.PrependUOffsetTRelative(off)
        buffers_vec = b.EndVector()

        oc_offsets = []
        for code in self.opcodes:
            ver = self.OP_VERSIONS.get(code, 1) if self.use_quant_versions else 1
            _OperatorCode.OperatorCodeStart(b)
            _OperatorCode.OperatorCodeAddDeprecatedBuiltinCode(b, code if code < 127 else 127)
            _OperatorCode.OperatorCodeAddVersion(b, ver)
            _OperatorCode.OperatorCodeAddBuiltinCode(b, code)
            oc_offsets.append(_OperatorCode.OperatorCodeEnd(b))
        _Model.ModelStartOperatorCodesVector(b, len(oc_offsets))
        for off in reversed(oc_offsets):
            b.PrependUOffsetTRelative(off)
        opcodes_vec = b.EndVector()

        t_offsets = []
        for t in self.tensors:
            name_off = b.CreateString(t["name"])
            _Tensor.TensorStartShapeVector(b, len(t["shape"]))
            for dim in reversed(t["shape"]):
                b.PrependInt32(dim)
            shape_vec = b.EndVector()

            q_off = 0
            if t["scales"] is not None:
                _QuantizationParameters.QuantizationParametersStartScaleVector(b, len(t["scales"]))
                for s in reversed(t["scales"]):
                    b.PrependFloat32(s)
                s_vec = b.EndVector()

                _QuantizationParameters.QuantizationParametersStartZeroPointVector(b, len(t["zps"]))
                for z in reversed(t["zps"]):
                    b.PrependInt64(z)
                z_vec = b.EndVector()

                _QuantizationParameters.QuantizationParametersStart(b)
                _QuantizationParameters.QuantizationParametersAddScale(b, s_vec)
                _QuantizationParameters.QuantizationParametersAddZeroPoint(b, z_vec)
                _QuantizationParameters.QuantizationParametersAddQuantizedDimension(b, t["qdim"])
                q_off = _QuantizationParameters.QuantizationParametersEnd(b)

            _Tensor.TensorStart(b)
            _Tensor.TensorAddShape(b, shape_vec)
            _Tensor.TensorAddType(b, t["type"])
            _Tensor.TensorAddBuffer(b, t["buffer"])
            _Tensor.TensorAddName(b, name_off)
            if q_off:
                _Tensor.TensorAddQuantization(b, q_off)
            t_offsets.append(_Tensor.TensorEnd(b))

        _SubGraph.SubGraphStartTensorsVector(b, len(t_offsets))
        for off in reversed(t_offsets):
            b.PrependUOffsetTRelative(off)
        tensors_vec = b.EndVector()

        op_offsets = []
        for op in self.ops:
            _Operator.OperatorStartInputsVector(b, len(op["inputs"]))
            for i in reversed(op["inputs"]):
                b.PrependInt32(i)
            in_vec = b.EndVector()

            _Operator.OperatorStartOutputsVector(b, len(op["outputs"]))
            for o in reversed(op["outputs"]):
                b.PrependInt32(o)
            out_vec = b.EndVector()

            opt_off = op["opt_fn"](b) if op["opt_fn"] is not None else 0
            _Operator.OperatorStart(b)
            _Operator.OperatorAddOpcodeIndex(b, op["opcode_idx"])
            _Operator.OperatorAddInputs(b, in_vec)
            _Operator.OperatorAddOutputs(b, out_vec)
            if op["opt_type"] != 0:
                _Operator.OperatorAddBuiltinOptionsType(b, op["opt_type"])
                _Operator.OperatorAddBuiltinOptions(b, opt_off)
            op_offsets.append(_Operator.OperatorEnd(b))

        _SubGraph.SubGraphStartOperatorsVector(b, len(op_offsets))
        for off in reversed(op_offsets):
            b.PrependUOffsetTRelative(off)
        ops_vec = b.EndVector()

        _SubGraph.SubGraphStartInputsVector(b, len(self.input_ids))
        for i in reversed(self.input_ids):
            b.PrependInt32(i)
        sg_in = b.EndVector()

        _SubGraph.SubGraphStartOutputsVector(b, len(self.output_ids))
        for o in reversed(self.output_ids):
            b.PrependInt32(o)
        sg_out = b.EndVector()

        sg_name = b.CreateString("main")
        _SubGraph.SubGraphStart(b)
        _SubGraph.SubGraphAddTensors(b, tensors_vec)
        _SubGraph.SubGraphAddInputs(b, sg_in)
        _SubGraph.SubGraphAddOutputs(b, sg_out)
        _SubGraph.SubGraphAddOperators(b, ops_vec)
        _SubGraph.SubGraphAddName(b, sg_name)
        sg_off = _SubGraph.SubGraphEnd(b)

        _Model.ModelStartSubgraphsVector(b, 1)
        b.PrependUOffsetTRelative(sg_off)
        sgs_vec = b.EndVector()

        desc_off = b.CreateString(self.description)
        _Model.ModelStart(b)
        _Model.ModelAddVersion(b, 3)
        _Model.ModelAddOperatorCodes(b, opcodes_vec)
        _Model.ModelAddSubgraphs(b, sgs_vec)
        _Model.ModelAddDescription(b, desc_off)
        _Model.ModelAddBuffers(b, buffers_vec)
        model_off = _Model.ModelEnd(b)

        b.Finish(model_off, file_identifier=b"TFL3")
        return bytes(b.Output())


def _opt_conv2d(b):
    _Conv2DOptions.Conv2DOptionsStart(b)
    _Conv2DOptions.Conv2DOptionsAddPadding(b, Padding.SAME)
    _Conv2DOptions.Conv2DOptionsAddStrideW(b, 1)
    _Conv2DOptions.Conv2DOptionsAddStrideH(b, 1)
    _Conv2DOptions.Conv2DOptionsAddFusedActivationFunction(b, ActivationFunctionType.NONE)
    _Conv2DOptions.Conv2DOptionsAddDilationWFactor(b, 1)
    _Conv2DOptions.Conv2DOptionsAddDilationHFactor(b, 1)
    return _Conv2DOptions.Conv2DOptionsEnd(b)


def _opt_add(b):
    _AddOptions.AddOptionsStart(b)
    _AddOptions.AddOptionsAddFusedActivationFunction(b, ActivationFunctionType.NONE)
    return _AddOptions.AddOptionsEnd(b)


def _opt_sub(b):
    _SubOptions.SubOptionsStart(b)
    _SubOptions.SubOptionsAddFusedActivationFunction(b, ActivationFunctionType.NONE)
    return _SubOptions.SubOptionsEnd(b)


def _opt_mul(b):
    _MulOptions.MulOptionsStart(b)
    _MulOptions.MulOptionsAddFusedActivationFunction(b, ActivationFunctionType.NONE)
    return _MulOptions.MulOptionsEnd(b)


def _opt_concat_ch(b):
    _ConcatenationOptions.ConcatenationOptionsStart(b)
    _ConcatenationOptions.ConcatenationOptionsAddAxis(b, 3)
    _ConcatenationOptions.ConcatenationOptionsAddFusedActivationFunction(b, ActivationFunctionType.NONE)
    return _ConcatenationOptions.ConcatenationOptionsEnd(b)


def _opt_d2s(bs):
    def _fn(b):
        _DepthToSpaceOptions.DepthToSpaceOptionsStart(b)
        _DepthToSpaceOptions.DepthToSpaceOptionsAddBlockSize(b, bs)
        return _DepthToSpaceOptions.DepthToSpaceOptionsEnd(b)
    return _fn


def _opt_quantize(b):
    _QuantizeOptions.QuantizeOptionsStart(b)
    return _QuantizeOptions.QuantizeOptionsEnd(b)


def _opt_maxmin(b):
    _MaximumMinimumOptions.MaximumMinimumOptionsStart(b)
    return _MaximumMinimumOptions.MaximumMinimumOptionsEnd(b)


def _calc_asym_qparams(vmin: float, vmax: float, qmin=-128, qmax=127):
    vmin = min(float(vmin), 0.0)
    vmax = max(float(vmax), 0.0)
    if vmax - vmin < 1e-7:
        vmax = vmin + 1e-4
    scale = (vmax - vmin) / float(qmax - qmin)
    zp = max(qmin, min(qmax, int(round(qmin - vmin / scale))))
    return float(scale), int(zp)


def _q_asym_int8(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)


def _quantize_conv_weights_per_channel(w_ohwi: np.ndarray, b_arr: np.ndarray, in_scale: float):
    cout = w_ohwi.shape[0]
    w_scales = np.maximum(np.max(np.abs(w_ohwi.reshape(cout, -1)), axis=1) / 127.0, 1e-8).astype(np.float32)
    w_q = np.clip(np.round(w_ohwi / w_scales[:, None, None, None]), -127, 127).astype(np.int8)
    b_scales = (in_scale * w_scales).astype(np.float32)
    b_q = np.clip(np.round(b_arr / b_scales), -2147483648, 2147483647).astype(np.int32)
    return w_q, w_scales, [0] * cout, b_q, b_scales, [0] * cout


def load_calibration_patches(calib_dir: str = None, size: int = 128, count: int = 16):
    patches = []
    if calib_dir and os.path.isdir(calib_dir):
        exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
        img_paths = [
            os.path.join(root, f)
            for root, _, files in os.walk(calib_dir)
            for f in sorted(files)
            if f.lower().endswith(exts)
        ]
        for p in img_paths:
            if len(patches) >= count:
                break
            try:
                im = Image.open(p).convert("RGB")
                w, h = im.size
                if w >= size and h >= size:
                    x0 = (w - size) // 2
                    y0 = (h - size) // 2
                    crop = im.crop((x0, y0, x0 + size, y0 + size))
                else:
                    crop = im.resize((size, size), Image.BICUBIC)
                patches.append(np.array(crop, dtype=np.float32) / 255.0)
            except Exception:
                continue
        if patches:
            print(f"Loaded {len(patches)} calibration patches from {calib_dir}")

    if not patches:
        print(f"No --calib-dir provided (or empty); generating {count} deterministic synthetic calibration patches.")
        rng = np.random.default_rng(42)
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, size, dtype=np.float32),
            np.linspace(0.0, 1.0, size, dtype=np.float32),
            indexing="ij",
        )
        for i in range(count):
            mode = i % 4
            if mode == 0:
                # Smooth color gradient (protects skin tones & walls)
                c0 = rng.uniform(0.0, 0.4, size=3).astype(np.float32)
                c1 = rng.uniform(0.55, 1.0, size=3).astype(np.float32)
                t = 0.5 * (xx + yy) if (i % 8 == 0) else xx
                arr = c0[None, None, :] * (1.0 - t[..., None]) + c1[None, None, :] * t[..., None]
            elif mode == 1:
                # Soft natural edges & curves
                base = rng.uniform(0.1, 0.8, size=(1, 1, 3)).astype(np.float32)
                wave = 0.5 + 0.5 * np.sin((xx * (4 + i) + yy * (3 + i % 5)) * np.pi)
                arr = np.clip(base + (wave[..., None] - 0.5) * rng.uniform(0.25, 0.85), 0.0, 1.0)
            elif mode == 2:
                # Sharp steps & dark/bright contrast
                mask = ((xx * (2 + i % 4) + yy * 1.5) % 1.0 > 0.5).astype(np.float32)[..., None]
                lo = rng.uniform(0.0, 0.25, size=(1, 1, 3)).astype(np.float32)
                hi = rng.uniform(0.75, 1.0, size=(1, 1, 3)).astype(np.float32)
                arr = lo * (1.0 - mask) + hi * mask
            else:
                # Multi-frequency textured pattern with slight noise
                lo = rng.uniform(0.05, 0.5, size=(1, 1, 3)).astype(np.float32)
                tex = rng.normal(0.0, 0.18, size=(size, size, 3)).astype(np.float32)
                arr = np.clip(lo + tex + 0.35 * xx[..., None], 0.0, 1.0)
            patches.append(arr.astype(np.float32))
    return patches


def _load_onnx_consts_and_nodes(onnx_path: str):
    model = onnx.load(onnx_path)
    consts = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    nodes = [n for n in model.graph.node if n.op_type != "Constant"]
    return model, consts, nodes


def export_span_fp32_tflite(onnx_path: str, out_path: str, size: int, scale: int):
    model, consts, nodes = _load_onnx_consts_and_nodes(onnx_path)
    in_name = model.graph.input[0].name
    d2s_input = next((n.input[0] for n in nodes if n.op_type == "DepthToSpace"), None)

    g = _BaseTFLiteBuilder(f"4xClearRealityV1_{size}x{size}_f32io", use_quant_versions=False)
    t_in = g.add_tensor("image", [1, size, size, 3], TensorType.FLOAT32)
    g.input_ids.append(t_in)
    tmap = {in_name: t_in}
    shapes = {in_name: [1, size, size, 3]}

    def get_const(name: str):
        if name in tmap:
            return tmap[name]
        arr = consts[name].astype(np.float32)
        if arr.ndim == 4 and arr.shape == (1, 3, 1, 1):
            arr = arr.reshape(1, 1, 1, 3)
        elif arr.ndim == 0:
            arr = arr.reshape(1)
        tid = g.add_tensor(name, list(arr.shape), TensorType.FLOAT32, arr)
        tmap[name] = tid
        shapes[name] = list(arr.shape)
        return tid

    last_tid = t_in
    for n in nodes:
        op, out_name = n.op_type, n.output[0]
        if op == "Conv":
            x_id, x_sh = tmap[n.input[0]], shapes[n.input[0]]
            w_arr = consts[n.input[1]].astype(np.float32).copy()
            b_arr = consts[n.input[2]].astype(np.float32).copy()
            if out_name == d2s_input:
                cout, cin, kh, kw = w_arr.shape
                w_arr = w_arr.reshape(3, scale, scale, cin, kh, kw).transpose(1, 2, 0, 3, 4, 5).reshape(cout, cin, kh, kw)
                b_arr = b_arr.reshape(3, scale, scale).transpose(1, 2, 0).reshape(cout)
            w_ohwi = np.ascontiguousarray(w_arr.transpose(0, 2, 3, 1))
            cout = w_ohwi.shape[0]
            w_id = g.add_tensor(n.input[1], list(w_ohwi.shape), TensorType.FLOAT32, w_ohwi)
            b_id = g.add_tensor(n.input[2], list(b_arr.shape), TensorType.FLOAT32, b_arr)
            out_sh = [1, x_sh[1], x_sh[2], cout]
            out_id = g.add_tensor(out_name, out_sh, TensorType.FLOAT32)
            g.add_op(BuiltinOperator.CONV_2D, [x_id, w_id, b_id], [out_id], BuiltinOptions.Conv2DOptions, _opt_conv2d)
            tmap[out_name], shapes[out_name] = out_id, out_sh
            last_tid = out_id
        elif op == "Sigmoid":
            x_id, out_sh = tmap[n.input[0]], list(shapes[n.input[0]])
            out_id = g.add_tensor(out_name, out_sh, TensorType.FLOAT32)
            g.add_op(BuiltinOperator.LOGISTIC, [x_id], [out_id])
            tmap[out_name], shapes[out_name] = out_id, out_sh
            last_tid = out_id
        elif op in ("Add", "Mul", "Sub"):
            a_id = tmap[n.input[0]] if n.input[0] in tmap else get_const(n.input[0])
            b_id = tmap[n.input[1]] if n.input[1] in tmap else get_const(n.input[1])
            s1 = shapes.get(n.input[0], [])
            s2 = shapes.get(n.input[1], [])
            out_sh = list(s1 if len(s1) == 4 else s2)
            out_id = g.add_tensor(out_name, out_sh, TensorType.FLOAT32)
            if op == "Add":
                g.add_op(BuiltinOperator.ADD, [a_id, b_id], [out_id], BuiltinOptions.AddOptions, _opt_add)
            elif op == "Mul":
                g.add_op(BuiltinOperator.MUL, [a_id, b_id], [out_id], BuiltinOptions.MulOptions, _opt_mul)
            else:
                g.add_op(BuiltinOperator.SUB, [a_id, b_id], [out_id], BuiltinOptions.SubOptions, _opt_sub)
            tmap[out_name], shapes[out_name] = out_id, out_sh
            last_tid = out_id
        elif op == "Concat":
            in_ids = [tmap[x] for x in n.input]
            base_sh = shapes[n.input[0]]
            out_sh = [1, base_sh[1], base_sh[2], sum(shapes[x][3] for x in n.input)]
            out_id = g.add_tensor(out_name, out_sh, TensorType.FLOAT32)
            g.add_op(BuiltinOperator.CONCATENATION, in_ids, [out_id], BuiltinOptions.ConcatenationOptions, _opt_concat_ch)
            tmap[out_name], shapes[out_name] = out_id, out_sh
            last_tid = out_id
        elif op == "DepthToSpace":
            x_id, x_sh = tmap[n.input[0]], shapes[n.input[0]]
            out_sh = [1, x_sh[1] * scale, x_sh[2] * scale, x_sh[3] // (scale * scale)]
            out_id = g.add_tensor(out_name, out_sh, TensorType.FLOAT32)
            g.add_op(BuiltinOperator.DEPTH_TO_SPACE, [x_id], [out_id], BuiltinOptions.DepthToSpaceOptions, _opt_d2s(scale))
            tmap[out_name], shapes[out_name] = out_id, out_sh
            last_tid = out_id
        elif op == "Clip":
            x_id, out_sh = tmap[n.input[0]], list(shapes[n.input[0]])
            t_zero = g.add_tensor("clip_zero", [1], TensorType.FLOAT32, np.array([0.0], dtype=np.float32))
            t_one = g.add_tensor("clip_one", [1], TensorType.FLOAT32, np.array([1.0], dtype=np.float32))
            t_max = g.add_tensor("clip_max", out_sh, TensorType.FLOAT32)
            t_min = g.add_tensor(out_name, out_sh, TensorType.FLOAT32)
            g.add_op(BuiltinOperator.MAXIMUM, [x_id, t_zero], [t_max], BuiltinOptions.MaximumMinimumOptions, _opt_maxmin)
            g.add_op(BuiltinOperator.MINIMUM, [t_max, t_one], [t_min], BuiltinOptions.MaximumMinimumOptions, _opt_maxmin)
            tmap[out_name], shapes[out_name] = t_min, out_sh
            last_tid = t_min
        else:
            raise ValueError(f"Unsupported op in SPAN FP32 export: {op}")

    g.output_ids.append(last_tid)
    raw = g.serialize()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(raw)
    print(f"Saved FP32/FP16 TFLite: {out_path} ({len(raw) / 1024:.1f} KB, {len(g.tensors)} tensors, {len(g.ops)} ops)")


def export_span_split_concat_w8a8(onnx_path: str, calib_patches: list, out_path: str, size: int, scale: int):
    model, consts, nodes = _load_onnx_consts_and_nodes(onnx_path)
    in_name = model.graph.input[0].name

    concat_node = None
    d2s_conv_out = None
    for n in nodes:
        if n.op_type == "Concat":
            concat_node = n
        elif n.op_type == "DepthToSpace":
            d2s_conv_out = n.input[0]
    concat_consumer = next(
        (n for n in nodes if n.op_type == "Conv" and concat_node is not None and n.input[0] == concat_node.output[0]),
        None,
    )
    if concat_node is None or concat_consumer is None:
        raise RuntimeError("Expected SPAN Concat -> 1x1 Conv pattern (is this a 4x-ClearRealityV1 checkpoint?)")

    cat_inputs = list(concat_node.input)
    cat_w = consts[concat_consumer.input[1]].astype(np.float32)
    cat_b = consts[concat_consumer.input[2]].astype(np.float32)
    cout_cat = cat_w.shape[0]
    kh_cat, kw_cat = cat_w.shape[2], cat_w.shape[3]

    # 1. Calibrate activations (including algebraic split-branch partial sums)
    act_mins, act_maxs = {}, {}
    branch_ch = []

    def rec(name, ten):
        arr = ten.detach().cpu().numpy()
        lo = float(np.percentile(arr, 0.01))
        hi = float(np.percentile(arr, 99.99))
        act_mins[name] = min(act_mins.get(name, lo), lo)
        act_maxs[name] = max(act_maxs.get(name, hi), hi)

    with torch.no_grad():
        for p_idx, p in enumerate(calib_patches):
            vals = {in_name: torch.from_numpy(p).permute(2, 0, 1).unsqueeze(0)}
            for n in nodes:
                op, on = n.op_type, n.output[0]
                if n is concat_node:
                    if p_idx == 0:
                        branch_ch = [int(vals[k].shape[1]) for k in cat_inputs]
                    vals[on] = torch.cat([vals[k] for k in cat_inputs], dim=1)
                elif n is concat_consumer:
                    off = 0
                    acc = None
                    for bi, k in enumerate(cat_inputs):
                        cin_i = branch_ch[bi]
                        wi = torch.from_numpy(cat_w[:, off : off + cin_i, :, :].copy())
                        bi_t = torch.from_numpy(cat_b.copy()) if bi == 0 else torch.zeros(cout_cat)
                        off += cin_i
                        yi = F.conv2d(vals[k], wi, bi_t, padding=(kh_cat // 2, kw_cat // 2))
                        rec(f"split_conv_{bi}", yi)
                        if acc is None:
                            acc = yi
                        else:
                            acc = acc + yi
                            rec(f"split_add_{bi}", acc)
                    vals[on] = acc
                elif op == "Conv":
                    x = vals[n.input[0]]
                    wt = torch.from_numpy(consts[n.input[1]].astype(np.float32))
                    bi = torch.from_numpy(consts[n.input[2]].astype(np.float32))
                    vals[on] = F.conv2d(x, wt, bi, padding=(wt.shape[2] // 2, wt.shape[3] // 2))
                elif op == "Sigmoid":
                    vals[on] = torch.sigmoid(vals[n.input[0]])
                elif op in ("Add", "Sub", "Mul"):
                    a = vals[n.input[0]] if n.input[0] in vals else torch.from_numpy(consts[n.input[0]].astype(np.float32))
                    b_ = vals[n.input[1]] if n.input[1] in vals else torch.from_numpy(consts[n.input[1]].astype(np.float32))
                    vals[on] = (a + b_) if op == "Add" else (a - b_) if op == "Sub" else (a * b_)
                elif op == "DepthToSpace":
                    vals[on] = F.pixel_shuffle(vals[n.input[0]], scale)
                elif op == "Clip":
                    vals[on] = torch.clamp(vals[n.input[0]], 0.0, 1.0)
                rec(on, vals[on])

    # 2. Emit 100% pure W8A8 TFLite (INT8xINT8, UINT8 [0..255] I/O, zero Concat bottleneck)
    g = _BaseTFLiteBuilder(f"4xClearRealityV1_{size}x{size}_SplitW8A8", use_quant_versions=True)
    s_u8 = 1.0 / 255.0

    t_in_u8 = g.add_tensor("image", [1, size, size, 3], TensorType.UINT8, scales=[s_u8], zero_points=[0])
    g.input_ids.append(t_in_u8)
    t_in_i8 = g.add_tensor("image_i8", [1, size, size, 3], TensorType.INT8, scales=[s_u8], zero_points=[-128])
    g.add_op(BuiltinOperator.QUANTIZE, [t_in_u8], [t_in_i8], BuiltinOptions.QuantizeOptions, _opt_quantize)

    tmap = {in_name: t_in_i8}
    shapes = {in_name: [1, size, size, 3]}
    qinfo = {in_name: (s_u8, -128)}

    def get_const_i8(name: str):
        if name in tmap:
            return tmap[name]
        arr = consts[name].astype(np.float32)
        if arr.ndim == 4 and arr.shape[2] == 1 and arr.shape[3] == 1:
            arr = arr.transpose(0, 2, 3, 1)
        elif arr.ndim == 0:
            arr = arr.reshape(1)
        sc, zp = _calc_asym_qparams(float(arr.min()), float(arr.max()))
        tid = g.add_tensor(name, list(arr.shape), TensorType.INT8, _q_asym_int8(arr, sc, zp), scales=[sc], zero_points=[zp])
        tmap[name], shapes[name], qinfo[name] = tid, list(arr.shape), (sc, zp)
        return tid

    fold_input_norm = False
    norm_mean = None
    norm_scale = 1.0
    norm_out_name = None
    emit_nodes = list(nodes)
    if len(emit_nodes) >= 2 and emit_nodes[0].op_type == "Sub" and emit_nodes[0].input[0] == in_name and emit_nodes[1].op_type == "Mul":
        fold_input_norm = True
        norm_mean = consts[emit_nodes[0].input[1]].astype(np.float32).reshape(3)
        norm_scale = float(consts[emit_nodes[1].input[1]].flatten()[0])
        norm_out_name = emit_nodes[1].output[0]
        tmap[norm_out_name] = t_in_i8
        shapes[norm_out_name] = [1, size, size, 3]
        qinfo[norm_out_name] = (s_u8, -128)
        emit_nodes = emit_nodes[2:]

    first_conv_done = False
    d2s_out_id = None

    for n in emit_nodes:
        op, on = n.op_type, n.output[0]
        if op == "Clip" or n is concat_node:
            continue

        if n is concat_consumer:
            off = 0
            acc_id = acc_sh = acc_q = None
            for bi, k in enumerate(cat_inputs):
                cin_i = branch_ch[bi]
                x_id, x_sh = tmap[k], shapes[k]
                in_sc, _ = qinfo[k]
                w_arr = cat_w[:, off : off + cin_i, :, :].copy()
                b_arr = cat_b.copy() if bi == 0 else np.zeros(cout_cat, dtype=np.float32)
                off += cin_i

                w_ohwi = np.ascontiguousarray(w_arr.transpose(0, 2, 3, 1))
                w_q, w_sc, w_zp, b_q, b_sc, b_zp = _quantize_conv_weights_per_channel(w_ohwi, b_arr, in_sc)
                w_id = g.add_tensor(f"split_w_{bi}", list(w_ohwi.shape), TensorType.INT8, w_q, scales=w_sc, zero_points=w_zp, qdim=0)
                b_id = g.add_tensor(f"split_b_{bi}", [cout_cat], TensorType.INT32, b_q, scales=b_sc, zero_points=b_zp, qdim=0)

                out_s, out_z = _calc_asym_qparams(act_mins[f"split_conv_{bi}"], act_maxs[f"split_conv_{bi}"])
                out_sh = [1, x_sh[1], x_sh[2], cout_cat]
                conv_id = g.add_tensor(f"split_conv_{bi}", out_sh, TensorType.INT8, scales=[out_s], zero_points=[out_z])
                g.add_op(BuiltinOperator.CONV_2D, [x_id, w_id, b_id], [conv_id], BuiltinOptions.Conv2DOptions, _opt_conv2d)

                if acc_id is None:
                    acc_id, acc_sh, acc_q = conv_id, out_sh, (out_s, out_z)
                else:
                    add_s, add_z = _calc_asym_qparams(act_mins[f"split_add_{bi}"], act_maxs[f"split_add_{bi}"])
                    add_id = g.add_tensor(
                        on if bi == len(cat_inputs) - 1 else f"split_add_{bi}",
                        out_sh,
                        TensorType.INT8,
                        scales=[add_s],
                        zero_points=[add_z],
                    )
                    g.add_op(BuiltinOperator.ADD, [acc_id, conv_id], [add_id], BuiltinOptions.AddOptions, _opt_add)
                    acc_id, acc_sh, acc_q = add_id, out_sh, (add_s, add_z)

            tmap[on], shapes[on], qinfo[on] = acc_id, acc_sh, acc_q
            continue

        if op == "Conv":
            x_name = n.input[0]
            x_id, x_sh = tmap[x_name], shapes[x_name]
            in_sc, _ = qinfo[x_name]
            w_arr = consts[n.input[1]].astype(np.float32).copy()
            b_arr = consts[n.input[2]].astype(np.float32).copy()

            if fold_input_norm and not first_conv_done and x_name == norm_out_name:
                w_scaled = w_arr * norm_scale
                w_ohwi_tmp = np.ascontiguousarray(w_scaled.transpose(0, 2, 3, 1))
                cout_tmp = w_ohwi_tmp.shape[0]
                w_sc_tmp = np.maximum(np.max(np.abs(w_ohwi_tmp.reshape(cout_tmp, -1)), axis=1) / 127.0, 1e-8).astype(np.float32)
                w_q_tmp = np.clip(np.round(w_ohwi_tmp / w_sc_tmp[:, None, None, None]), -127, 127).astype(np.int8)
                w_deq_nchw = (w_q_tmp.astype(np.float32) * w_sc_tmp[:, None, None, None]).transpose(0, 3, 1, 2)
                b_arr = b_arr - np.sum(w_deq_nchw * norm_mean[None, :, None, None], axis=(1, 2, 3))
                w_arr = w_scaled
                first_conv_done = True

            is_final_conv = on == d2s_conv_out
            if is_final_conv:
                cout, cin, kh, kw = w_arr.shape
                w_arr = w_arr.reshape(3, scale, scale, cin, kh, kw).transpose(1, 2, 0, 3, 4, 5).reshape(cout, cin, kh, kw)
                b_arr = b_arr.reshape(3, scale, scale).transpose(1, 2, 0).reshape(cout)

            w_ohwi = np.ascontiguousarray(w_arr.transpose(0, 2, 3, 1))
            cout = w_ohwi.shape[0]
            w_q, w_sc, w_zp, b_q, b_sc, b_zp = _quantize_conv_weights_per_channel(w_ohwi, b_arr, in_sc)
            w_id = g.add_tensor(n.input[1], list(w_ohwi.shape), TensorType.INT8, w_q, scales=w_sc, zero_points=w_zp, qdim=0)
            b_id = g.add_tensor(n.input[2], [cout], TensorType.INT32, b_q, scales=b_sc, zero_points=b_zp, qdim=0)

            out_s, out_z = (s_u8, -128) if is_final_conv else _calc_asym_qparams(act_mins[on], act_maxs[on])
            out_sh = [1, x_sh[1], x_sh[2], cout]
            out_id = g.add_tensor(on, out_sh, TensorType.INT8, scales=[out_s], zero_points=[out_z])
            g.add_op(BuiltinOperator.CONV_2D, [x_id, w_id, b_id], [out_id], BuiltinOptions.Conv2DOptions, _opt_conv2d)
            tmap[on], shapes[on], qinfo[on] = out_id, out_sh, (out_s, out_z)

        elif op == "Sigmoid":
            x_id, out_sh = tmap[n.input[0]], list(shapes[n.input[0]])
            out_s, out_z = 1.0 / 256.0, -128
            out_id = g.add_tensor(on, out_sh, TensorType.INT8, scales=[out_s], zero_points=[out_z])
            g.add_op(BuiltinOperator.LOGISTIC, [x_id], [out_id])
            tmap[on], shapes[on], qinfo[on] = out_id, out_sh, (out_s, out_z)

        elif op in ("Add", "Sub", "Mul"):
            a_id = tmap[n.input[0]] if n.input[0] in tmap else get_const_i8(n.input[0])
            b_id = tmap[n.input[1]] if n.input[1] in tmap else get_const_i8(n.input[1])
            s1, s2 = shapes[n.input[0]], shapes[n.input[1]]
            out_sh = list(s1 if len(s1) == 4 else s2)
            out_s, out_z = _calc_asym_qparams(act_mins[on], act_maxs[on])
            out_id = g.add_tensor(on, out_sh, TensorType.INT8, scales=[out_s], zero_points=[out_z])
            if op == "Add":
                g.add_op(BuiltinOperator.ADD, [a_id, b_id], [out_id], BuiltinOptions.AddOptions, _opt_add)
            elif op == "Sub":
                g.add_op(BuiltinOperator.SUB, [a_id, b_id], [out_id], BuiltinOptions.SubOptions, _opt_sub)
            else:
                g.add_op(BuiltinOperator.MUL, [a_id, b_id], [out_id], BuiltinOptions.MulOptions, _opt_mul)
            tmap[on], shapes[on], qinfo[on] = out_id, out_sh, (out_s, out_z)

        elif op == "DepthToSpace":
            x_id, x_sh = tmap[n.input[0]], shapes[n.input[0]]
            t_q_u8 = g.add_tensor(on + "_pre_u8", list(x_sh), TensorType.UINT8, scales=[s_u8], zero_points=[0])
            g.add_op(BuiltinOperator.QUANTIZE, [x_id], [t_q_u8], BuiltinOptions.QuantizeOptions, _opt_quantize)
            out_sh = [1, x_sh[1] * scale, x_sh[2] * scale, 3]
            out_id = g.add_tensor("upscaled_image", out_sh, TensorType.UINT8, scales=[s_u8], zero_points=[0])
            g.add_op(BuiltinOperator.DEPTH_TO_SPACE, [t_q_u8], [out_id], BuiltinOptions.DepthToSpaceOptions, _opt_d2s(scale))
            d2s_out_id = out_id
            tmap[on], shapes[on], qinfo[on] = out_id, out_sh, (s_u8, 0)

    g.output_ids.append(d2s_out_id)
    raw = g.serialize()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(raw)
    print(f"Saved W8A8 Split TFLite: {out_path} ({len(raw) / 1024:.1f} KB, {len(g.tensors)} tensors, {len(g.ops)} ops)")


def main():
    p = argparse.ArgumentParser(description="Convert 4x-ClearRealityV1 (SPAN) to Android Hexagon NPU TFLite models.")
    p.add_argument("--weights", required=True, help="Path to 4x-ClearRealityV1.pth or .safetensors")
    p.add_argument("--out-dir", default="Assets/StreamingAssets/NpuModels", help="Output directory for .tflite files")
    p.add_argument("--sizes", type=int, nargs="+", default=[144, 160, 192], help="Input patch sizes to generate")
    p.add_argument("--scale", type=int, default=4, help="Upscale factor (default: 4)")
    p.add_argument("--formats", choices=["both", "w8a8", "fp16"], default="both")
    p.add_argument("--calib-dir", default=None, help="Optional folder of sample images for W8A8 calibration")
    args = p.parse_args()

    _install_torchvision_stub()
    import spandrel

    if not os.path.isfile(args.weights):
        raise FileNotFoundError(f"Weights file not found: {args.weights}")

    model = spandrel.ModelLoader(device="cpu").load_from_file(args.weights).model.cpu().float().eval()
    calib = load_calibration_patches(args.calib_dir, size=128) if args.formats in ("both", "w8a8") else None

    os.makedirs(args.out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fp32_onnx = os.path.join(tmp, "clearreality_fp32.onnx")
        dummy = torch.randn(1, 3, 128, 128)
        export_kwargs = dict(
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}},
            opset_version=17,
            do_constant_folding=True,
        )
        try:
            torch.onnx.export(model, dummy, fp32_onnx, dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, dummy, fp32_onnx, **export_kwargs)

        for sz in args.sizes:
            if args.formats in ("both", "w8a8"):
                out_w8 = os.path.join(args.out_dir, f"clearreality_{args.scale}x_{sz}_w8a8_split.tflite")
                export_span_split_concat_w8a8(fp32_onnx, calib, out_w8, sz, args.scale)
            if args.formats in ("both", "fp16"):
                out_fp = os.path.join(args.out_dir, f"clearreality_{args.scale}x_{sz}_f32io.tflite")
                export_span_fp32_tflite(fp32_onnx, out_fp, sz, args.scale)


if __name__ == "__main__":
    main()
