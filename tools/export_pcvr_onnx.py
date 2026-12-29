#!/usr/bin/env python3
"""
Export upstream PyTorch / Safetensors SR weights to TensorRT 10 FP16 ONNX
models compatible with PicoFoveatedVideoSR PCVR.

Key patches applied automatically for RealPLKSR + DySample architectures:
  - Stubs optional torchvision imports so spandrel loads cleanly without it.
  - Replaces in-place PLKConv2d slice assignment with torch.cat (removes
    slow ScatterND / Range / Where ops in TensorRT 10).
  - Replaces channels-first manual LayerNorm with F.layer_norm.
  - Converts graph to FP16 while keeping Resize / GridSample ops in FP32 and
    forces Resize scale tensors to FP32.

Examples:
  # RealPLKSR 2x (192->384, batch=2 stereo) for PCVR Lite / default mode:
  python tools/export_pcvr_onnx.py ^
      --arch realplksr2x ^
      --weights 2xPublic_realplksr_dysample_layernorm_real_nn.pth ^
      --out Assets/StreamingAssets/RTXModels/2xPublic_realplksr_nn_192_dyn_fp16.onnx ^
      --size 192 --batch 2

  # 4x-ClearRealityV1 (dynamic H/W, batch=1) for PCVR:
  python tools/export_pcvr_onnx.py ^
      --arch clearreality4x ^
      --weights 4x-ClearRealityV1.pth ^
      --out Assets/StreamingAssets/RTXModels/4x_ClearRealityV1_fp16.onnx
"""
import argparse
import os
import sys
import tempfile
import types
from collections import Counter

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import TensorProto, numpy_helper
from onnxruntime.transformers import float16 as ort_fp16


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


def _fix_resize_scales_fp32(model: onnx.ModelProto):
    inits = {i.name: i for i in model.graph.initializer}
    const_nodes = {n.output[0]: n for n in model.graph.node if n.op_type == "Constant"}
    for n in model.graph.node:
        if n.op_type == "Resize" and len(n.input) >= 3 and n.input[2]:
            nm = n.input[2]
            if nm in inits and inits[nm].data_type == TensorProto.FLOAT16:
                arr = numpy_helper.to_array(inits[nm]).astype(np.float32)
                inits[nm].CopyFrom(numpy_helper.from_array(arr, nm))
            elif nm in const_nodes:
                for a in const_nodes[nm].attribute:
                    if a.name == "value" and a.t.data_type == TensorProto.FLOAT16:
                        arr = numpy_helper.to_array(a.t).astype(np.float32)
                        a.t.CopyFrom(numpy_helper.from_array(arr, a.t.name))


def _plk_forward(self, x):
    x1 = self.conv(x[:, : self.idx])
    x2 = x[:, self.idx :]
    return torch.cat([x1, x2], dim=1)


def _ln_forward(self, x):
    y = x.permute(0, 2, 3, 1)
    y = F.layer_norm(y, (self.weight.shape[0],), self.weight, self.bias, self.eps)
    return y.permute(0, 3, 1, 2)


def _patch_realplksr(model):
    test_x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        orig_out = model(test_x).clone()

    n_plk = 0
    n_ln = 0
    for mod in model.modules():
        cname = mod.__class__.__name__
        if cname == "PLKConv2d":
            mod.forward = types.MethodType(_plk_forward, mod)
            n_plk += 1
        elif cname == "LayerNorm":
            mod.forward = types.MethodType(_ln_forward, mod)
            n_ln += 1

    with torch.no_grad():
        patched_out = model(test_x)
    max_diff = float((orig_out - patched_out).abs().max().item())
    mean_diff = float((orig_out - patched_out).abs().mean().item())
    print(f"Patched PLKConv2d={n_plk}, LayerNorm={n_ln} | max_abs_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
    if max_diff >= 1e-3 or mean_diff >= 5e-5:
        raise RuntimeError(f"RealPLKSR patch numerical mismatch: max_diff={max_diff} mean_diff={mean_diff}")


def export_model(arch: str, weights_path: str, out_path: str, size: int, batch: int, block_ln: bool):
    _install_torchvision_stub()
    import spandrel

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    loader = spandrel.ModelLoader(device="cpu")
    desc = loader.load_from_file(weights_path)
    model = desc.model.cpu().float().eval()

    if arch == "auto":
        arch_name = desc.architecture.name.lower() if hasattr(desc, "architecture") else ""
        if "plksr" in arch_name:
            arch = "realplksr2x"
        elif "span" in arch_name:
            arch = "clearreality4x"
        else:
            arch = "generic"
        print(f"Auto-detected architecture: {arch} (spandrel: {arch_name})")

    op_block = ["Resize", "GridSample"]
    if block_ln:
        op_block.append("LayerNormalization")

    if arch == "realplksr2x":
        _patch_realplksr(model)
        dummy = torch.randn(batch, 3, size, size)
        dyn_axes = {"input": {0: "batch"}, "output": {0: "batch"}}
    elif arch == "clearreality4x":
        dummy = torch.randn(1, 3, size, size)
        dyn_axes = {
            "input": {2: "h", 3: "w"},
            "output": {2: "oh", 3: "ow"},
        }
    else:
        dummy = torch.randn(batch, 3, size, size)
        dyn_axes = {"input": {0: "batch"}, "output": {0: "batch"}}

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        fp32_path = os.path.join(tmp, "model_fp32.onnx")
        export_kwargs = dict(
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dyn_axes,
            opset_version=17,
            do_constant_folding=True,
        )
        # PyTorch 2.9+ defaults to dynamo=True; legacy TorchScript exporter preserves opset 17 TRT compatibility
        try:
            torch.onnx.export(model, dummy, fp32_path, dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, dummy, fp32_path, **export_kwargs)

        m = onnx.load(fp32_path)
        m16 = ort_fp16.convert_float_to_float16(
            m,
            keep_io_types=False,
            disable_shape_infer=True,
            op_block_list=op_block,
        )
        _fix_resize_scales_fp32(m16)
        onnx.save(m16, out_path)

    cnt = Counter(n.op_type for n in m16.graph.node)
    print(
        f"Saved FP16 ONNX: {out_path} ({os.path.getsize(out_path) / 1e6:.2f} MB) | "
        f"ScatterND={cnt['ScatterND']} Range={cnt['Range']} Where={cnt['Where']} "
        f"LayerNorm={cnt['LayerNormalization']} Cast={cnt['Cast']}"
    )
    if arch == "realplksr2x" and (cnt["ScatterND"] != 0 or cnt["Where"] != 0):
        raise RuntimeError(f"Unexpected slow ops left in RealPLKSR ONNX: ScatterND={cnt['ScatterND']} Where={cnt['Where']}")


def main():
    p = argparse.ArgumentParser(description="Export upstream SR weights to TensorRT 10 FP16 ONNX for PCVR.")
    p.add_argument("--arch", choices=["realplksr2x", "clearreality4x", "auto"], default="auto")
    p.add_argument("--weights", required=True, help="Path to upstream .pth / .safetensors checkpoint")
    p.add_argument("--out", required=True, help="Output FP16 .onnx path")
    p.add_argument("--size", type=int, default=192, help="Spatial dummy size (e.g., 192 or 256; DySample requires exact target size)")
    p.add_argument("--batch", type=int, default=2, help="Dummy batch size (2 for stereo RealPLKSR, 1 for ClearRealityV1)")
    p.add_argument("--block-ln", action="store_true", help="Keep LayerNormalization in FP32")
    args = p.parse_args()

    export_model(args.arch, args.weights, args.out, args.size, args.batch, args.block_ln)


if __name__ == "__main__":
    main()
