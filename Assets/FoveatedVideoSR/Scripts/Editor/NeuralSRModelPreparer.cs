using System;
using System.IO;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;

namespace PicoFoveatedSR.Editor
{
    public static class NeuralSRModelPreparer
    {
        private const string SourceDir = "Assets/FoveatedVideoSR/SourceOnnx";
        private const string OutDir = "Assets/FoveatedVideoSR/Resources/Models";

        private static readonly string[] ModelNames =
        {
            "4xNomosUni_SPAN",
            "realesr_general_x4v3",
            "4x_UltraSharpV2_Lite",
            "RealESRGAN_x4plus"
        };

        [MenuItem("PICO Foveated SR/Prepare Quantized FP16 Neural Models & Scene")]
        public static void PrepareAllAndSetupScene()
        {
            Directory.CreateDirectory(OutDir);
            AssetDatabase.Refresh(ImportAssetOptions.ForceUpdate);

            int okCount = 0;
            foreach (string name in ModelNames)
            {
                string srcPath = $"{SourceDir}/{name}.onnx";
                string dstPath = $"{OutDir}/{name}.sentis";

                var srcAsset = AssetDatabase.LoadAssetAtPath<ModelAsset>(srcPath);
                if (srcAsset == null)
                {
                    Debug.LogError($"[NeuralSRPrep] Missing ModelAsset at {srcPath}");
                    continue;
                }

                try
                {
                    Model model = ModelLoader.Load(srcAsset);
                    int layerCount = model.layers != null ? model.layers.Count : 0;

                    // Quantize weights to Float16 to cut APK size & RAM in half with near-identical quality!
                    ModelQuantizer.QuantizeWeights(QuantizationType.Float16, ref model);
                    ModelWriter.Save(dstPath, model);

                    AssetDatabase.ImportAsset(dstPath, ImportAssetOptions.ForceUpdate);
                    var verifyAsset = AssetDatabase.LoadAssetAtPath<ModelAsset>(dstPath);
                    if (verifyAsset == null)
                        throw new Exception($"Re-imported .sentis asset is null: {dstPath}");

                    // Dry-run execution smoke test on dynamic 16x16 -> 64x64 to prove zero unsupported ops!
                    Model verifyModel = ModelLoader.Load(verifyAsset);
                    using (var worker = new Worker(verifyModel, BackendType.CPU))
                    using (var dummyIn = new Tensor<float>(new TensorShape(1, 3, 16, 16)))
                    {
                        worker.Schedule(dummyIn);
                        var dummyOut = worker.PeekOutput() as Tensor<float>;
                        if (dummyOut == null || dummyOut.shape[2] != 64 || dummyOut.shape[3] != 64)
                            throw new Exception($"Unexpected output shape: {dummyOut?.shape}");
                    }

                    long bytes = new FileInfo(dstPath).Length;
                    Debug.Log($"[NeuralSRPrep] OK {name}.sentis | {bytes / (1024f * 1024f):F2} MB (FP16) | layers={layerCount} | 16->64 verified!");
                    okCount++;
                }
                catch (Exception ex)
                {
                    Debug.LogError($"[NeuralSRPrep] FAILED {name}: {ex}");
                }
            }

            if (okCount != ModelNames.Length)
            {
                Debug.LogError($"[NeuralSRPrep] Only {okCount}/{ModelNames.Length} models prepared!");
                if (Application.isBatchMode)
                    EditorApplication.Exit(1);
                return;
            }

            // Also update the Demo Scene with the new AI Input Size HUD button
            FoveatedSRDemoSetup.SetupDemoScene();
            AssetDatabase.SaveAssets();
            Debug.Log($"[NeuralSRPrep] ALL {okCount}/4 FP16 neural models & Demo Scene prepared cleanly!");

            if (Application.isBatchMode)
                EditorApplication.Exit(0);
        }
    }
}
