using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.XR;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

namespace PicoFoveatedSR
{
    public enum GazeSourceType
    {
        OpenXREyeGaze,
        XREyesData,
        EditorMouseSim,
        HeadCenterFallback
    }

    /// <summary>
    /// Reads real-time eye gaze direction on PICO Space Pro (OpenXR XR_EXT_eye_gaze_interaction)
    /// with adaptive saccade-aware smoothing and Editor mouse simulation fallback.
    /// </summary>
    public class EyeGazeProvider : MonoBehaviour
    {
        [Header("References")]
        [Tooltip("XR Origin / Camera Offset parent that converts tracking-space gaze to world space.")]
        public Transform xrOrigin;
        public Camera xrCamera;

        [Header("Saccade-Aware Smoothing (One-Euro Style)")]
        [Tooltip("Smoothing during steady fixation to suppress micro-jitter (lower = smoother).")]
        [Range(0.05f, 1.0f)]
        public float fixationSmoothFactor = 0.28f;

        [Tooltip("Angular velocity (deg/s) above which smoothing drops to zero for instant saccade response.")]
        public float saccadeThresholdDegPerSec = 45f;

        [Header("Editor Simulation")]
        [Tooltip("When in Unity Editor without a headset, move gaze using mouse position in Game view.")]
        public bool simulateWithMouseInEditor = true;
        public float editorMouseMaxAngleDeg = 28f;

        public Vector3 WorldGazeDirection { get; private set; } = Vector3.forward;
        public Vector3 WorldGazeOrigin { get; private set; } = Vector3.zero;
        public GazeSourceType ActiveSource { get; private set; } = GazeSourceType.HeadCenterFallback;
        public bool IsEyeTrackingActive =>
            ActiveSource == GazeSourceType.OpenXREyeGaze || ActiveSource == GazeSourceType.XREyesData;

        private InputAction _eyeGazePositionAction;
        private InputAction _eyeGazeRotationAction;
        private InputAction _eyeGazeTrackedAction;
        private readonly List<UnityEngine.XR.InputDevice> _eyeDevices = new List<UnityEngine.XR.InputDevice>();

        private Vector3 _filteredDir = Vector3.forward;
        private bool _hasInitialDir;

        private void Awake()
        {
            if (xrCamera == null)
                xrCamera = Camera.main;

            if (xrOrigin == null && xrCamera != null && xrCamera.transform.parent != null)
                xrOrigin = xrCamera.transform.parent;

            RequestEyeTrackingPermission();
            SetupOpenXREyeGazeActions();
        }

        private void OnEnable()
        {
            _eyeGazePositionAction?.Enable();
            _eyeGazeRotationAction?.Enable();
            _eyeGazeTrackedAction?.Enable();
        }

        private void OnDisable()
        {
            _eyeGazePositionAction?.Disable();
            _eyeGazeRotationAction?.Disable();
            _eyeGazeTrackedAction?.Disable();
        }

        private void OnDestroy()
        {
            _eyeGazePositionAction?.Dispose();
            _eyeGazeRotationAction?.Dispose();
            _eyeGazeTrackedAction?.Dispose();
        }

        private void RequestEyeTrackingPermission()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            const string picoEyePerm = "com.picovr.permission.EYE_TRACKING";
            const string androidEyePerm = "android.permission.EYE_TRACKING";
            if (!Permission.HasUserAuthorizedPermission(picoEyePerm))
            {
                Permission.RequestUserPermission(picoEyePerm);
            }
            if (!Permission.HasUserAuthorizedPermission(androidEyePerm))
            {
                Permission.RequestUserPermission(androidEyePerm);
            }
#endif
        }

        private void SetupOpenXREyeGazeActions()
        {
            // Standard OpenXR Eye Gaze Interaction Profile paths (XR_EXT_eye_gaze_interaction)
            _eyeGazePositionAction = new InputAction("EyeGazePos", InputActionType.Value, "<EyeGaze>/pose/position");
            _eyeGazeRotationAction = new InputAction("EyeGazeRot", InputActionType.Value, "<EyeGaze>/pose/rotation");
            _eyeGazeTrackedAction = new InputAction("EyeGazeTracked", InputActionType.Value, "<EyeGaze>/pose/isTracked");
        }

        /// <summary>
        /// Updates WorldGazeOrigin and WorldGazeDirection. Call in LateUpdate right before GPU reprojection
        /// to minimize motion-to-photon latency.
        /// </summary>
        public void SampleGaze()
        {
            if (xrCamera == null)
                xrCamera = Camera.main;

            Vector3 rawOrigin = xrCamera != null ? xrCamera.transform.position : transform.position;
            Vector3 rawDir = xrCamera != null ? xrCamera.transform.forward : Vector3.forward;
            GazeSourceType source = GazeSourceType.HeadCenterFallback;

            if (TryReadOpenXREyeGaze(out Vector3 oxrOrigin, out Vector3 oxrDir))
            {
                rawOrigin = oxrOrigin;
                rawDir = oxrDir;
                source = GazeSourceType.OpenXREyeGaze;
            }
            else if (TryReadXREyesData(out Vector3 xrPos, out Vector3 xrDir))
            {
                rawOrigin = xrPos;
                rawDir = xrDir;
                source = GazeSourceType.XREyesData;
            }
            else if (Application.isEditor && simulateWithMouseInEditor && TryReadEditorMouseGaze(out Vector3 simOrigin, out Vector3 simDir))
            {
                rawOrigin = simOrigin;
                rawDir = simDir;
                source = GazeSourceType.EditorMouseSim;
            }

            rawDir.Normalize();
            ActiveSource = source;
            WorldGazeOrigin = rawOrigin;

            if (!_hasInitialDir)
            {
                _filteredDir = rawDir;
                _hasInitialDir = true;
            }
            else
            {
                // Adaptive One-Euro style filter: smooth during fixation, instant during fast saccades
                float dt = Mathf.Max(Time.unscaledDeltaTime, 0.001f);
                float angleDeltaDeg = Vector3.Angle(_filteredDir, rawDir);
                float angularSpeed = angleDeltaDeg / dt;

                float saccadeRatio = Mathf.Clamp01(angularSpeed / Mathf.Max(saccadeThresholdDegPerSec, 1f));
                float alpha = Mathf.Lerp(fixationSmoothFactor, 1.0f, saccadeRatio * saccadeRatio);

                _filteredDir = Vector3.Slerp(_filteredDir, rawDir, alpha).normalized;
            }

            WorldGazeDirection = _filteredDir;
        }

        private bool TryReadOpenXREyeGaze(out Vector3 origin, out Vector3 direction)
        {
            origin = Vector3.zero;
            direction = Vector3.forward;

            if (_eyeGazeRotationAction == null || _eyeGazeTrackedAction == null)
                return false;

            // Check tracking state (OpenXR EyeGazeLayout reports float/bool > 0.5 when tracked)
            bool isTracked = false;
            var trackedVal = _eyeGazeTrackedAction.ReadValueAsObject();
            if (trackedVal is float f) isTracked = f > 0.5f;
            else if (trackedVal is bool b) isTracked = b;

            if (!isTracked)
                return false;

            Vector3 localPos = _eyeGazePositionAction.ReadValue<Vector3>();
            Quaternion localRot = _eyeGazeRotationAction.ReadValue<Quaternion>();

            if (localRot.x == 0f && localRot.y == 0f && localRot.z == 0f && localRot.w == 0f)
                return false;

            Transform trackingSpace = xrOrigin != null ? xrOrigin : (xrCamera != null ? xrCamera.transform.parent : null);
            if (trackingSpace != null)
            {
                origin = trackingSpace.TransformPoint(localPos);
                direction = trackingSpace.TransformDirection(localRot * Vector3.forward);
            }
            else
            {
                origin = localPos;
                direction = localRot * Vector3.forward;
            }

            return direction.sqrMagnitude > 0.001f;
        }

        private bool TryReadXREyesData(out Vector3 origin, out Vector3 direction)
        {
            origin = Vector3.zero;
            direction = Vector3.forward;

            _eyeDevices.Clear();
            InputDevices.GetDevicesWithCharacteristics(InputDeviceCharacteristics.EyeTracking, _eyeDevices);
            if (_eyeDevices.Count == 0)
            {
                InputDevices.GetDevicesAtXRNode(XRNode.CenterEye, _eyeDevices);
            }

            for (int i = 0; i < _eyeDevices.Count; i++)
            {
                var dev = _eyeDevices[i];
                if (!dev.isValid) continue;

                if (dev.TryGetFeatureValue(UnityEngine.XR.CommonUsages.eyesData, out Eyes eyes))
                {
                    if (eyes.TryGetFixationPoint(out Vector3 fixationLocal) && fixationLocal.sqrMagnitude > 0.0001f)
                    {
                        Transform trackingSpace = xrOrigin != null ? xrOrigin : (xrCamera != null ? xrCamera.transform.parent : null);
                        Vector3 headPos = xrCamera != null ? xrCamera.transform.position : Vector3.zero;
                        Vector3 fixationWorld = trackingSpace != null ? trackingSpace.TransformPoint(fixationLocal) : fixationLocal;
                        Vector3 dir = fixationWorld - headPos;
                        if (dir.sqrMagnitude > 0.0001f)
                        {
                            origin = headPos;
                            direction = dir.normalized;
                            return true;
                        }
                    }

                    if (eyes.TryGetLeftEyeRotation(out Quaternion leftRot) && eyes.TryGetRightEyeRotation(out Quaternion rightRot))
                    {
                        Quaternion avgRot = Quaternion.Slerp(leftRot, rightRot, 0.5f);
                        Transform trackingSpace = xrOrigin != null ? xrOrigin : (xrCamera != null ? xrCamera.transform.parent : null);
                        origin = xrCamera != null ? xrCamera.transform.position : Vector3.zero;
                        direction = trackingSpace != null
                            ? trackingSpace.TransformDirection(avgRot * Vector3.forward)
                            : (avgRot * Vector3.forward);
                        if (direction.sqrMagnitude > 0.001f)
                            return true;
                    }
                }
            }

            return false;
        }

        private bool TryReadEditorMouseGaze(out Vector3 origin, out Vector3 direction)
        {
            origin = xrCamera != null ? xrCamera.transform.position : Vector3.zero;
            direction = xrCamera != null ? xrCamera.transform.forward : Vector3.forward;

            if (Mouse.current == null || xrCamera == null || Screen.width <= 0 || Screen.height <= 0)
                return false;

            Vector2 mousePos = Mouse.current.position.ReadValue();
            if (mousePos.x < 0f || mousePos.x > Screen.width || mousePos.y < 0f || mousePos.y > Screen.height)
                return false;

            float nx = Mathf.Clamp((mousePos.x / Screen.width) * 2f - 1f, -1f, 1f);
            float ny = Mathf.Clamp((mousePos.y / Screen.height) * 2f - 1f, -1f, 1f);

            float yaw = nx * editorMouseMaxAngleDeg;
            float pitch = -ny * editorMouseMaxAngleDeg;
            Quaternion offset = Quaternion.Euler(pitch, yaw, 0f);
            direction = (xrCamera.transform.rotation * offset) * Vector3.forward;
            return true;
        }
    }
}
