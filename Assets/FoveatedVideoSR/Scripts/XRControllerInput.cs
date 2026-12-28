using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.XR;

namespace PicoFoveatedSR
{
    /// <summary>
    /// Unified OpenXR + PICO controller input reader using verified PICO4UltraControllerProfile
    /// InputSystem paths (true OpenXR Aim Pose: pointerPosition/pointerRotation + analog trigger + buttons),
    /// with UnityEngine.XR.InputDevices fallback.
    /// </summary>
    public sealed class XRControllerInput
    {
        private static XRControllerInput _instance;
        public static XRControllerInput Instance => _instance ?? (_instance = new XRControllerInput());

        // Right hand InputSystem actions
        private readonly InputAction _rPointerPos;
        private readonly InputAction _rPointerRot;
        private readonly InputAction _rDevicePos;
        private readonly InputAction _rDeviceRot;
        private readonly InputAction _rIsTracked;
        private readonly InputAction _rTrackingState;
        private readonly InputAction _rTriggerAxis;
        private readonly InputAction _rTriggerBtn;
        private readonly InputAction _rPrimaryBtn;
        private readonly InputAction _rSecondaryBtn;
        private readonly InputAction _rGripBtn;
        private readonly InputAction _rStick;
        private readonly InputAction _rStickClick;

        // Idle-pose staleness & startup-rest detector:
        // Never emits a ray until the right controller has actually moved or been pressed since startup!
        private Vector3 _lastRightPos;
        private Quaternion _lastRightRot = Quaternion.identity;
        private float _lastRightActiveTime;
        private bool _hasInitialRightPose;
        private bool _hasRightControllerAwakened;

        // Left hand InputSystem actions
        private readonly InputAction _lTriggerAxis;
        private readonly InputAction _lTriggerBtn;
        private readonly InputAction _lPrimaryBtn;
        private readonly InputAction _lSecondaryBtn;
        private readonly InputAction _lGripBtn;
        private readonly InputAction _lMenuBtn;
        private readonly InputAction _lStick;
        private readonly InputAction _lStickClick;

        private XRControllerInput()
        {
            _rPointerPos = MakeAction("R_PtrPos", "Vector3", "<XRController>{RightHand}/pointerPosition");
            _rPointerRot = MakeAction("R_PtrRot", "Quaternion", "<XRController>{RightHand}/pointerRotation");
            _rDevicePos = MakeAction("R_DevPos", "Vector3", "<XRController>{RightHand}/devicePosition");
            _rDeviceRot = MakeAction("R_DevRot", "Quaternion", "<XRController>{RightHand}/deviceRotation");
            _rIsTracked = MakeAction("R_IsTracked", "Button", "<XRController>{RightHand}/isTracked");
            _rTrackingState = MakeAction("R_TrackState", "Integer", "<XRController>{RightHand}/trackingState");
            _rTriggerAxis = MakeAction("R_TrigAxis", "Axis", "<XRController>{RightHand}/trigger");
            _rTriggerBtn = MakeAction("R_TrigBtn", "Button", "<XRController>{RightHand}/triggerPressed");
            _rPrimaryBtn = MakeAction("R_Primary", "Button", "<XRController>{RightHand}/primaryButton");
            _rSecondaryBtn = MakeAction("R_Secondary", "Button", "<XRController>{RightHand}/secondaryButton");
            _rGripBtn = MakeAction("R_Grip", "Button", "<XRController>{RightHand}/gripPressed");
            _rStick = MakeAction("R_Stick", "Vector2", "<XRController>{RightHand}/thumbstick", "<XRController>{RightHand}/primary2DAxis");
            _rStickClick = MakeAction("R_StickClick", "Button", "<XRController>{RightHand}/thumbstickClicked", "<XRController>{RightHand}/primary2DAxisClick");

            _lTriggerAxis = MakeAction("L_TrigAxis", "Axis", "<XRController>{LeftHand}/trigger");
            _lTriggerBtn = MakeAction("L_TrigBtn", "Button", "<XRController>{LeftHand}/triggerPressed");
            _lPrimaryBtn = MakeAction("L_Primary", "Button", "<XRController>{LeftHand}/primaryButton");
            _lSecondaryBtn = MakeAction("L_Secondary", "Button", "<XRController>{LeftHand}/secondaryButton");
            _lGripBtn = MakeAction("L_Grip", "Button", "<XRController>{LeftHand}/gripPressed");
            _lMenuBtn = MakeAction("L_Menu", "Button", "<XRController>{LeftHand}/menu");
            _lStick = MakeAction("L_Stick", "Vector2", "<XRController>{LeftHand}/thumbstick", "<XRController>{LeftHand}/primary2DAxis");
            _lStickClick = MakeAction("L_StickClick", "Button", "<XRController>{LeftHand}/thumbstickClicked", "<XRController>{LeftHand}/primary2DAxisClick");
        }

        private static InputAction MakeAction(string name, string expectedControlType, params string[] bindings)
        {
            var act = new InputAction(name, InputActionType.PassThrough, expectedControlType: expectedControlType);
            for (int i = 0; i < bindings.Length; i++)
                act.AddBinding(bindings[i]);
            act.Enable();
            return act;
        }

        private static bool ReadBool(InputAction act, XRNode node, InputFeatureUsage<bool> xrUsage)
        {
            if (act != null && act.ReadValue<float>() > 0.5f)
                return true;

            var dev = InputDevices.GetDeviceAtXRNode(node);
            if (dev.isValid && dev.TryGetFeatureValue(xrUsage, out bool val) && val)
                return true;

            return false;
        }

        private static Vector2 ReadVec2(InputAction act, XRNode node, InputFeatureUsage<Vector2> xrUsage)
        {
            if (act != null)
            {
                Vector2 v = act.ReadValue<Vector2>();
                if (v.sqrMagnitude > 0.001f) return v;
            }
            var dev = InputDevices.GetDeviceAtXRNode(node);
            if (dev.isValid && dev.TryGetFeatureValue(xrUsage, out Vector2 xrVal))
                return xrVal;
            return Vector2.zero;
        }

        public bool RightTriggerDown =>
            (_rTriggerAxis != null && _rTriggerAxis.ReadValue<float>() > 0.55f) ||
            ReadBool(_rTriggerBtn, XRNode.RightHand, UnityEngine.XR.CommonUsages.triggerButton);

        public bool RightPrimaryDown => ReadBool(_rPrimaryBtn, XRNode.RightHand, UnityEngine.XR.CommonUsages.primaryButton);
        public bool RightSecondaryDown => ReadBool(_rSecondaryBtn, XRNode.RightHand, UnityEngine.XR.CommonUsages.secondaryButton);
        public bool RightGripDown => ReadBool(_rGripBtn, XRNode.RightHand, UnityEngine.XR.CommonUsages.gripButton);
        public bool RightStickClickDown => ReadBool(_rStickClick, XRNode.RightHand, UnityEngine.XR.CommonUsages.primary2DAxisClick);
        public Vector2 RightStick => ReadVec2(_rStick, XRNode.RightHand, UnityEngine.XR.CommonUsages.primary2DAxis);

        public bool LeftTriggerDown =>
            (_lTriggerAxis != null && _lTriggerAxis.ReadValue<float>() > 0.55f) ||
            ReadBool(_lTriggerBtn, XRNode.LeftHand, UnityEngine.XR.CommonUsages.triggerButton);

        public bool LeftPrimaryDown => ReadBool(_lPrimaryBtn, XRNode.LeftHand, UnityEngine.XR.CommonUsages.primaryButton);
        public bool LeftSecondaryDown => ReadBool(_lSecondaryBtn, XRNode.LeftHand, UnityEngine.XR.CommonUsages.secondaryButton);
        public bool LeftGripDown => ReadBool(_lGripBtn, XRNode.LeftHand, UnityEngine.XR.CommonUsages.gripButton);
        public bool LeftMenuDown => ReadBool(_lMenuBtn, XRNode.LeftHand, UnityEngine.XR.CommonUsages.menuButton);
        public bool LeftStickClickDown => ReadBool(_lStickClick, XRNode.LeftHand, UnityEngine.XR.CommonUsages.primary2DAxisClick);
        public Vector2 LeftStick => ReadVec2(_lStick, XRNode.LeftHand, UnityEngine.XR.CommonUsages.primary2DAxis);

        public bool IsRightControllerTracked()
        {
            // Require true 6DOF tracking (both Position bit 1 and Rotation bit 2) when trackingState is reported!
            if (_rIsTracked != null && _rIsTracked.ReadValue<float>() > 0.5f)
            {
                if (_rTrackingState == null) return true;
                int st = _rTrackingState.ReadValue<int>();
                return st == 0 || (st & 3) == 3;
            }

            var rightHand = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
            if (rightHand.isValid &&
                rightHand.TryGetFeatureValue(UnityEngine.XR.CommonUsages.isTracked, out bool tracked) &&
                tracked)
            {
                return true;
            }
            return false;
        }

        /// <summary>
        /// Returns the right controller's OpenXR Aim Ray in world space (using Camera Offset space,
        /// matching Main Camera's TrackedPoseDriver 1:1).
        /// Strictly rejects untracked, zero-origin, or desk-sleeping controllers so no phantom fixed ray ever appears!
        /// </summary>
        public bool TryGetRightAimRay(Camera xrCamera, out Ray worldRay)
        {
            worldRay = default;
            if (!IsRightControllerTracked())
                return false;

            Vector3 localPos = Vector3.zero;
            Quaternion localRot = Quaternion.identity;
            bool hasPose = false;

            // 1. Prefer OpenXR Aim Pose (pointerPosition / pointerRotation)
            if (_rPointerPos != null && _rPointerRot != null)
            {
                Vector3 p = _rPointerPos.ReadValue<Vector3>();
                Quaternion q = _rPointerRot.ReadValue<Quaternion>();
                if (IsValidQuaternion(q) && p.sqrMagnitude > 0.0004f)
                {
                    localPos = p;
                    localRot = q;
                    hasPose = true;
                }
            }

            // 2. Fallback to InputSystem devicePosition / deviceRotation
            if (!hasPose && _rDevicePos != null && _rDeviceRot != null)
            {
                Vector3 p = _rDevicePos.ReadValue<Vector3>();
                Quaternion q = _rDeviceRot.ReadValue<Quaternion>();
                if (IsValidQuaternion(q) && p.sqrMagnitude > 0.0004f)
                {
                    localPos = p;
                    localRot = q;
                    hasPose = true;
                }
            }

            // 3. Fallback to legacy XR.InputDevices (also strictly requires non-zero tracked position!)
            if (!hasPose)
            {
                var rightHand = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
                if (rightHand.isValid &&
                    rightHand.TryGetFeatureValue(UnityEngine.XR.CommonUsages.isTracked, out bool xTracked) && xTracked &&
                    rightHand.TryGetFeatureValue(UnityEngine.XR.CommonUsages.devicePosition, out Vector3 xp) &&
                    rightHand.TryGetFeatureValue(UnityEngine.XR.CommonUsages.deviceRotation, out Quaternion xq) &&
                    IsValidQuaternion(xq) && xp.sqrMagnitude > 0.0004f)
                {
                    localPos = xp;
                    localRot = xq;
                    hasPose = true;
                }
            }

            if (!hasPose)
                return false;

            // Startup-rest & desk-idle detector:
            // On the very first tracked sample, record baseline pose and stay silent until the user
            // actually moves the right controller (>1.5cm or >3 deg) or presses a button!
            float now = Time.unscaledTime;
            bool anyRightButton = RightTriggerDown || RightPrimaryDown || RightSecondaryDown || RightGripDown || RightStickClickDown || RightStick.sqrMagnitude > 0.04f;
            if (!_hasInitialRightPose)
            {
                _lastRightPos = localPos;
                _lastRightRot = localRot;
                _hasInitialRightPose = true;
                if (!anyRightButton)
                    return false;
                _hasRightControllerAwakened = true;
                _lastRightActiveTime = now;
            }
            else if (!_hasRightControllerAwakened)
            {
                bool woke = (localPos - _lastRightPos).sqrMagnitude > 0.000225f || // > 1.5 cm
                            Quaternion.Angle(localRot, _lastRightRot) > 3.0f ||
                            anyRightButton;
                if (!woke)
                    return false;
                _hasRightControllerAwakened = true;
                _lastRightPos = localPos;
                _lastRightRot = localRot;
                _lastRightActiveTime = now;
            }
            else
            {
                bool moved = (localPos - _lastRightPos).sqrMagnitude > 0.000016f || // > 4 mm
                             Quaternion.Angle(localRot, _lastRightRot) > 1.0f ||
                             anyRightButton;
                if (moved)
                {
                    _lastRightPos = localPos;
                    _lastRightRot = localRot;
                    _lastRightActiveTime = now;
                }
                else if (now - _lastRightActiveTime > 3.5f)
                {
                    // Controller went back to rest on desk -> require clear wakeup motion again
                    _hasRightControllerAwakened = false;
                    return false;
                }
            }

            // Transform by Camera Offset (parent of Main Camera), where OpenXR tracked poses live
            Transform trackingSpace = xrCamera != null ? xrCamera.transform.parent : null;
            Vector3 origin = trackingSpace != null ? trackingSpace.TransformPoint(localPos) : localPos;
            Vector3 dir = trackingSpace != null
                ? trackingSpace.TransformDirection(localRot * Vector3.forward)
                : (localRot * Vector3.forward);

            if (dir.sqrMagnitude < 0.0001f)
                return false;

            worldRay = new Ray(origin, dir.normalized);
            return true;
        }

        private static bool IsValidQuaternion(Quaternion q)
        {
            float mag2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            return mag2 > 0.01f;
        }

        public static Material CreateLaserMaterial(Color color)
        {
            Shader s = Shader.Find("Universal Render Pipeline/Unlit");
            if (s == null) s = Shader.Find("UI/Default");
            if (s == null) s = Shader.Find("Sprites/Default");
            if (s == null) s = Shader.Find("Unlit/Color");

            var mat = new Material(s);
            if (mat.HasProperty("_BaseColor")) mat.SetColor("_BaseColor", color);
            if (mat.HasProperty("_Color")) mat.SetColor("_Color", color);
            return mat;
        }
    }
}
