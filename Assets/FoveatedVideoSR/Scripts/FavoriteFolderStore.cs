using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;

namespace PicoFoveatedSR
{
    [Serializable]
    public class FavoriteFolderRecord
    {
        public string id;
        public string displayName;
        public string savedPath;
        public string relativePath;
        public string volumeLabel;
        public uint volumeSerial;
        public string androidVolumeId;
        public bool isRemovable;
        public long addedUtcTicks;
    }

    [Serializable]
    internal class FavoriteFolderDatabase
    {
        public List<FavoriteFolderRecord> items = new List<FavoriteFolderRecord>();
    }

    public struct MountedVolumeInfo
    {
        public string RootPath;
        public string VolumeLabel;
        public uint VolumeSerial;
        public string AndroidVolumeId;
        public bool IsRemovable;
        public bool IsReady;
    }

    public class ResolvedFavorite
    {
        public FavoriteFolderRecord Record;
        public bool IsOnline;
        public bool DriveLetterRebound;
        public string ResolvedPath;
        public string StatusSubtitle;
    }

    /// <summary>
    /// Persistent, hot-plug resilient Favorite Folders store for both Windows PCVR and Android PICO:
    ///   - Windows: records Volume Serial Number (via kernel32 GetVolumeInformationW) + Volume Label + Relative Path,
    ///     so even USB HDDs/SSDs (which often report DRIVE_FIXED) automatically rebind when drive letters shift (E: -> F:).
    ///   - Android: records /storage/&lt;UUID&gt; volume ID + relative path so USB OTG / SD cards degrade cleanly when unplugged.
    ///   - Zero main-thread blocking disk I/O: all volume queries & Directory.Exists checks run on Task.Run and marshal
    ///     callbacks via PumpMainThreadCallbacks().
    /// </summary>
    public class FavoriteFolderStore
    {
        private readonly string _storePath;
        private readonly object _recordsLock = new object();
        private readonly List<FavoriteFolderRecord> _records = new List<FavoriteFolderRecord>();
        private readonly ConcurrentQueue<Action> _mainThreadQueue = new ConcurrentQueue<Action>();
        private List<ResolvedFavorite> _lastResolved = new List<ResolvedFavorite>();
        private bool _refreshInFlight;

        public int Count
        {
            get { lock (_recordsLock) return _records.Count; }
        }

        public List<ResolvedFavorite> CachedResolved => _lastResolved;

        public FavoriteFolderStore()
        {
            _storePath = Path.Combine(Application.persistentDataPath, "favorite_folders.json");
            LoadFromDisk();
        }

        public void PumpMainThreadCallbacks()
        {
            while (_mainThreadQueue.TryDequeue(out Action cb))
            {
                try { cb?.Invoke(); }
                catch (Exception ex) { Debug.LogWarning($"[Favorites] Callback error: {ex.Message}"); }
            }
        }

        private void EnqueueMainThread(Action action)
        {
            if (action != null)
                _mainThreadQueue.Enqueue(action);
        }

        private void LoadFromDisk()
        {
            try
            {
                if (!File.Exists(_storePath)) return;
                string json = File.ReadAllText(_storePath, Encoding.UTF8);
                var db = JsonUtility.FromJson<FavoriteFolderDatabase>(json);
                if (db != null && db.items != null)
                {
                    lock (_recordsLock)
                    {
                        _records.Clear();
                        for (int i = 0; i < db.items.Count; i++)
                        {
                            var r = db.items[i];
                            if (r != null && !string.IsNullOrEmpty(r.savedPath))
                            {
                                if (string.IsNullOrEmpty(r.id)) r.id = Guid.NewGuid().ToString("N");
                                _records.Add(r);
                            }
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[Favorites] Load failed: {ex.Message}");
            }
        }

        private void SaveSnapshotToDisk(List<FavoriteFolderRecord> snapshot)
        {
            try
            {
                string dir = Path.GetDirectoryName(_storePath);
                if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
                    Directory.CreateDirectory(dir);

                var db = new FavoriteFolderDatabase { items = snapshot };
                string json = JsonUtility.ToJson(db, true);
                string tmp = _storePath + ".tmp";
                File.WriteAllText(tmp, json, Encoding.UTF8);
                if (File.Exists(_storePath))
                    File.Delete(_storePath);
                File.Move(tmp, _storePath);
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[Favorites] Save failed: {ex.Message}");
            }
        }

        private List<FavoriteFolderRecord> CloneRecordsSnapshot()
        {
            lock (_recordsLock)
            {
                var copy = new List<FavoriteFolderRecord>(_records.Count);
                for (int i = 0; i < _records.Count; i++)
                {
                    var r = _records[i];
                    copy.Add(new FavoriteFolderRecord
                    {
                        id = r.id,
                        displayName = r.displayName,
                        savedPath = r.savedPath,
                        relativePath = r.relativePath,
                        volumeLabel = r.volumeLabel,
                        volumeSerial = r.volumeSerial,
                        androidVolumeId = r.androidVolumeId,
                        isRemovable = r.isRemovable,
                        addedUtcTicks = r.addedUtcTicks
                    });
                }
                return copy;
            }
        }

        public static string NormalizePath(string path)
        {
            if (string.IsNullOrEmpty(path)) return "";
            string p = path.Trim();
            if (Application.platform == RuntimePlatform.WindowsPlayer || Application.platform == RuntimePlatform.WindowsEditor)
            {
                p = p.Replace('/', '\\');
                // Preserve drive root like "C:\"
                if (p.Length > 3)
                    p = p.TrimEnd('\\');
                else if (p.Length == 2 && p[1] == ':')
                    p += "\\";
            }
            else
            {
                p = p.Replace('\\', '/');
                if (p.Length > 1)
                    p = p.TrimEnd('/');
            }
            return p;
        }

        private static bool PathsEqual(string a, string b)
        {
            if (string.IsNullOrEmpty(a) || string.IsNullOrEmpty(b)) return false;
            var cmp = (Application.platform == RuntimePlatform.WindowsPlayer || Application.platform == RuntimePlatform.WindowsEditor)
                ? StringComparison.OrdinalIgnoreCase
                : StringComparison.Ordinal;
            return string.Equals(NormalizePath(a), NormalizePath(b), cmp);
        }

        public bool IsFavorited(string fullPath)
        {
            if (string.IsNullOrEmpty(fullPath)) return false;
            lock (_recordsLock)
            {
                for (int i = 0; i < _records.Count; i++)
                {
                    if (PathsEqual(_records[i].savedPath, fullPath))
                        return true;
                }
            }
            var cached = _lastResolved;
            for (int i = 0; i < cached.Count; i++)
            {
                if (cached[i].IsOnline && PathsEqual(cached[i].ResolvedPath, fullPath))
                    return true;
            }
            return false;
        }

        public string FindFavoriteIdByPath(string fullPath)
        {
            if (string.IsNullOrEmpty(fullPath)) return null;
            lock (_recordsLock)
            {
                for (int i = 0; i < _records.Count; i++)
                {
                    if (PathsEqual(_records[i].savedPath, fullPath))
                        return _records[i].id;
                }
            }
            var cached = _lastResolved;
            for (int i = 0; i < cached.Count; i++)
            {
                if (cached[i].IsOnline && PathsEqual(cached[i].ResolvedPath, fullPath))
                    return cached[i].Record.id;
            }
            return null;
        }

        public bool RemoveFavoriteById(string id)
        {
            if (string.IsNullOrEmpty(id)) return false;
            bool removed = false;
            List<FavoriteFolderRecord> snap = null;
            lock (_recordsLock)
            {
                for (int i = _records.Count - 1; i >= 0; i--)
                {
                    if (_records[i].id == id)
                    {
                        _records.RemoveAt(i);
                        removed = true;
                    }
                }
                if (removed)
                    snap = CloneRecordsSnapshot();
            }
            if (removed && snap != null)
            {
                var updated = new List<ResolvedFavorite>(_lastResolved.Count);
                for (int i = 0; i < _lastResolved.Count; i++)
                {
                    if (_lastResolved[i].Record.id != id)
                        updated.Add(_lastResolved[i]);
                }
                _lastResolved = updated;
                Task.Run(() => SaveSnapshotToDisk(snap));
            }
            return removed;
        }

        public void ToggleFavoriteAsync(string fullPath, Action<bool, string> onDone)
        {
            if (string.IsNullOrEmpty(fullPath) || fullPath.StartsWith("PC://") || fullPath.StartsWith("MediaStore://") || fullPath.StartsWith("Favorites://"))
            {
                onDone?.Invoke(false, "当前视图不支持收藏");
                return;
            }

            string existingId = FindFavoriteIdByPath(fullPath);
            if (!string.IsNullOrEmpty(existingId))
            {
                RemoveFavoriteById(existingId);
                onDone?.Invoke(false, "已取消收藏");
                return;
            }

            string normPath = NormalizePath(fullPath);
            bool isWindows = Application.platform == RuntimePlatform.WindowsPlayer || Application.platform == RuntimePlatform.WindowsEditor;

            Task.Run(() =>
            {
                var rec = BuildRecordOffThread(normPath, isWindows);
                List<FavoriteFolderRecord> snap;
                lock (_recordsLock)
                {
                    _records.Add(rec);
                    snap = CloneRecordsSnapshot();
                }
                SaveSnapshotToDisk(snap);

                string note = rec.isRemovable && !string.IsNullOrEmpty(rec.volumeLabel)
                    ? $"已收藏（绑定卷标 {rec.volumeLabel}）"
                    : "已添加到收藏夹";

                EnqueueMainThread(() =>
                {
                    onDone?.Invoke(true, note);
                });
            });
        }

        public void RequestAsyncRefresh(Action<List<ResolvedFavorite>> onDone = null)
        {
            if (_refreshInFlight)
                return;
            _refreshInFlight = true;

            var snapshot = CloneRecordsSnapshot();
            bool isWindows = Application.platform == RuntimePlatform.WindowsPlayer || Application.platform == RuntimePlatform.WindowsEditor;
            bool isAndroid = Application.platform == RuntimePlatform.Android;

            Task.Run(() =>
            {
                try
                {
                    var volumes = GetMountedVolumesOffThread(isWindows, isAndroid);
                    var resolved = new List<ResolvedFavorite>(snapshot.Count);
                    bool anyRebound = false;

                    for (int i = 0; i < snapshot.Count; i++)
                    {
                        var rec = snapshot[i];
                        var item = ResolveSingleFavorite(rec, volumes, isWindows, isAndroid, out bool rebound);
                        if (rebound) anyRebound = true;
                        resolved.Add(item);
                    }

                    if (anyRebound)
                    {
                        lock (_recordsLock)
                        {
                            for (int i = 0; i < resolved.Count; i++)
                            {
                                var rItem = resolved[i];
                                if (!rItem.DriveLetterRebound) continue;
                                for (int j = 0; j < _records.Count; j++)
                                {
                                    if (_records[j].id == rItem.Record.id)
                                    {
                                        _records[j].savedPath = rItem.ResolvedPath;
                                        break;
                                    }
                                }
                            }
                        }
                        SaveSnapshotToDisk(CloneRecordsSnapshot());
                    }

                    EnqueueMainThread(() =>
                    {
                        _lastResolved = resolved;
                        _refreshInFlight = false;
                        onDone?.Invoke(resolved);
                    });
                }
                catch (Exception ex)
                {
                    EnqueueMainThread(() =>
                    {
                        _refreshInFlight = false;
                        Debug.LogWarning($"[Favorites] Refresh error: {ex.Message}");
                        onDone?.Invoke(_lastResolved);
                    });
                }
            });
        }

        public void QueryMountedVolumesAsync(Action<List<MountedVolumeInfo>> onDone)
        {
            bool isWindows = Application.platform == RuntimePlatform.WindowsPlayer || Application.platform == RuntimePlatform.WindowsEditor;
            bool isAndroid = Application.platform == RuntimePlatform.Android;
            Task.Run(() =>
            {
                var list = GetMountedVolumesOffThread(isWindows, isAndroid);
                EnqueueMainThread(() => onDone?.Invoke(list));
            });
        }

        private static FavoriteFolderRecord BuildRecordOffThread(string normPath, bool isWindows)
        {
            string name = normPath;
            try
            {
                string leaf = Path.GetFileName(normPath.TrimEnd('\\', '/'));
                if (!string.IsNullOrEmpty(leaf))
                    name = leaf;
                else if (isWindows)
                    name = $"磁盘 {normPath}";
            }
            catch { }

            var rec = new FavoriteFolderRecord
            {
                id = Guid.NewGuid().ToString("N"),
                displayName = name,
                savedPath = normPath,
                relativePath = "",
                volumeLabel = "",
                volumeSerial = 0,
                androidVolumeId = "",
                isRemovable = false,
                addedUtcTicks = DateTime.UtcNow.Ticks
            };

            if (isWindows)
            {
                string root = Path.GetPathRoot(normPath);
                if (!string.IsNullOrEmpty(root))
                {
                    string rel = normPath.Length > root.Length ? normPath.Substring(root.Length).TrimStart('\\', '/') : "";
                    rec.relativePath = rel;
                    if (TryGetWindowsVolumeInfo(root, out string label, out uint serial, out bool removable))
                    {
                        rec.volumeLabel = label;
                        rec.volumeSerial = serial;
                        // Treat non-C: drives with a serial as potentially hot-pluggable external SSDs/HDDs too
                        rec.isRemovable = removable || !root.StartsWith("C:", StringComparison.OrdinalIgnoreCase);
                        if (string.IsNullOrEmpty(rel) && !string.IsNullOrEmpty(label))
                            rec.displayName = $"{label} ({root.TrimEnd('\\')})";
                    }
                }
            }
            else
            {
                ParseAndroidStoragePath(normPath, out string volId, out string rel, out bool isExternal);
                rec.androidVolumeId = volId;
                rec.relativePath = rel;
                rec.isRemovable = isExternal;
                if (isExternal && !string.IsNullOrEmpty(volId) && string.IsNullOrEmpty(rel))
                    rec.displayName = $"外置存储 ({volId})";
            }

            return rec;
        }

        private static ResolvedFavorite ResolveSingleFavorite(
            FavoriteFolderRecord rec,
            List<MountedVolumeInfo> volumes,
            bool isWindows,
            bool isAndroid,
            out bool rebound)
        {
            rebound = false;
            var res = new ResolvedFavorite
            {
                Record = rec,
                ResolvedPath = rec.savedPath,
                IsOnline = false,
                DriveLetterRebound = false
            };

            if (isWindows)
            {
                string savedRoot = Path.GetPathRoot(rec.savedPath);
                MountedVolumeInfo matchedRoot = default;
                bool foundSavedRoot = false;
                for (int i = 0; i < volumes.Count; i++)
                {
                    if (volumes[i].IsReady && string.Equals(volumes[i].RootPath, savedRoot, StringComparison.OrdinalIgnoreCase))
                    {
                        matchedRoot = volumes[i];
                        foundSavedRoot = true;
                        break;
                    }
                }

                bool serialMatchesSaved = rec.volumeSerial == 0 || (foundSavedRoot && matchedRoot.VolumeSerial == rec.volumeSerial);
                if (foundSavedRoot && serialMatchesSaved && DirectoryExistsSafe(rec.savedPath))
                {
                    res.IsOnline = true;
                    string tag = BuildWindowsVolumeSubtitle(matchedRoot, rec, rebound: false);
                    res.StatusSubtitle = tag;
                    return res;
                }

                // Drive letter may have changed (e.g. E:\ -> F:\) or a different USB drive took E:\!
                // Search all mounted drives by Volume Serial first, then by Volume Label.
                if (rec.volumeSerial != 0)
                {
                    for (int i = 0; i < volumes.Count; i++)
                    {
                        var v = volumes[i];
                        if (!v.IsReady || v.VolumeSerial != rec.volumeSerial) continue;
                        string candidate = CombineRootAndRelative(v.RootPath, rec.relativePath, isWindows: true);
                        if (DirectoryExistsSafe(candidate))
                        {
                            res.IsOnline = true;
                            res.ResolvedPath = candidate;
                            res.DriveLetterRebound = !string.Equals(NormalizePath(candidate), NormalizePath(rec.savedPath), StringComparison.OrdinalIgnoreCase);
                            rebound = res.DriveLetterRebound;
                            rec.savedPath = candidate;
                            res.StatusSubtitle = BuildWindowsVolumeSubtitle(v, rec, res.DriveLetterRebound);
                            return res;
                        }
                    }
                }

                if (!string.IsNullOrEmpty(rec.volumeLabel))
                {
                    for (int i = 0; i < volumes.Count; i++)
                    {
                        var v = volumes[i];
                        if (!v.IsReady || !string.Equals(v.VolumeLabel, rec.volumeLabel, StringComparison.OrdinalIgnoreCase)) continue;
                        string candidate = CombineRootAndRelative(v.RootPath, rec.relativePath, isWindows: true);
                        if (DirectoryExistsSafe(candidate))
                        {
                            res.IsOnline = true;
                            res.ResolvedPath = candidate;
                            res.DriveLetterRebound = !string.Equals(NormalizePath(candidate), NormalizePath(rec.savedPath), StringComparison.OrdinalIgnoreCase);
                            rebound = res.DriveLetterRebound;
                            rec.savedPath = candidate;
                            res.StatusSubtitle = BuildWindowsVolumeSubtitle(v, rec, res.DriveLetterRebound);
                            return res;
                        }
                    }
                }

                string hintLabel = !string.IsNullOrEmpty(rec.volumeLabel) ? $" {rec.volumeLabel}" : "";
                res.StatusSubtitle = rec.isRemovable
                    ? $"已断开 · 外置存储{hintLabel}"
                    : $"路径不可用 · {ShortenRoot(savedRoot)}";
                return res;
            }

            // Android / Unix
            if (DirectoryExistsSafe(rec.savedPath))
            {
                res.IsOnline = true;
                res.StatusSubtitle = rec.isRemovable
                    ? $"外置存储 · {rec.androidVolumeId}"
                    : "本机存储";
                return res;
            }

            if (isAndroid && !string.IsNullOrEmpty(rec.androidVolumeId))
            {
                for (int i = 0; i < volumes.Count; i++)
                {
                    var v = volumes[i];
                    if (!v.IsReady || string.IsNullOrEmpty(v.AndroidVolumeId)) continue;
                    if (!string.Equals(v.AndroidVolumeId, rec.androidVolumeId, StringComparison.Ordinal)) continue;
                    string candidate = CombineRootAndRelative(v.RootPath, rec.relativePath, isWindows: false);
                    if (DirectoryExistsSafe(candidate))
                    {
                        res.IsOnline = true;
                        res.ResolvedPath = candidate;
                        res.StatusSubtitle = $"外置存储 · {v.AndroidVolumeId}";
                        return res;
                    }
                }
            }

            res.StatusSubtitle = rec.isRemovable
                ? $"已断开 · 外置存储 {rec.androidVolumeId}"
                : "文件夹不存在或无权限";
            return res;
        }

        private static string BuildWindowsVolumeSubtitle(MountedVolumeInfo v, FavoriteFolderRecord rec, bool rebound)
        {
            string drv = v.RootPath.TrimEnd('\\');
            string lbl = !string.IsNullOrEmpty(v.VolumeLabel) ? v.VolumeLabel : rec.volumeLabel;
            string prefix = v.IsRemovable ? "可移动" : (drv.Equals("C:", StringComparison.OrdinalIgnoreCase) ? "系统盘" : "磁盘");
            string name = string.IsNullOrEmpty(lbl) ? drv : $"{lbl} ({drv})";
            return rebound ? $"{prefix} · {name} · 已重连" : $"{prefix} · {name}";
        }

        private static string ShortenRoot(string root) => string.IsNullOrEmpty(root) ? "" : root.TrimEnd('\\', '/');

        private static string CombineRootAndRelative(string root, string rel, bool isWindows)
        {
            if (string.IsNullOrEmpty(rel)) return root;
            if (isWindows) return Path.Combine(root, rel.Replace('/', '\\'));
            return root.TrimEnd('/') + "/" + rel.TrimStart('/');
        }

        private static bool DirectoryExistsSafe(string path)
        {
            try { return !string.IsNullOrEmpty(path) && Directory.Exists(path); }
            catch { return false; }
        }

        private static void ParseAndroidStoragePath(string normPath, out string volId, out string rel, out bool isExternal)
        {
            volId = "";
            rel = normPath;
            isExternal = false;
            if (string.IsNullOrEmpty(normPath)) return;

            if (normPath.StartsWith("/sdcard", StringComparison.Ordinal))
            {
                volId = "emulated";
                rel = normPath.Length > 7 ? normPath.Substring(7).TrimStart('/') : "";
                return;
            }
            if (normPath.StartsWith("/storage/emulated/0", StringComparison.Ordinal))
            {
                volId = "emulated";
                rel = normPath.Length > 19 ? normPath.Substring(19).TrimStart('/') : "";
                return;
            }
            if (normPath.StartsWith("/storage/", StringComparison.Ordinal))
            {
                string rest = normPath.Substring(9);
                int slash = rest.IndexOf('/');
                string candidate = slash >= 0 ? rest.Substring(0, slash) : rest;
                if (!string.IsNullOrEmpty(candidate) && candidate != "emulated" && candidate != "self")
                {
                    volId = candidate;
                    rel = slash >= 0 ? rest.Substring(slash + 1).TrimStart('/') : "";
                    isExternal = true;
                }
            }
        }

        private static List<MountedVolumeInfo> GetMountedVolumesOffThread(bool isWindows, bool isAndroid)
        {
            var result = new List<MountedVolumeInfo>();
            if (isWindows)
            {
                string[] drives = null;
                try { drives = Environment.GetLogicalDrives(); }
                catch { return result; }
                if (drives == null) return result;
                Array.Sort(drives, StringComparer.OrdinalIgnoreCase);

                foreach (string d in drives)
                {
                    if (string.IsNullOrEmpty(d)) continue;
                    bool ok = TryGetWindowsVolumeInfo(d, out string label, out uint serial, out bool removable);
                    result.Add(new MountedVolumeInfo
                    {
                        RootPath = d,
                        VolumeLabel = label,
                        VolumeSerial = serial,
                        AndroidVolumeId = "",
                        IsRemovable = removable,
                        IsReady = ok
                    });
                }
            }
            else if (isAndroid)
            {
                try
                {
                    if (Directory.Exists("/storage"))
                    {
                        string[] dirs = Directory.GetDirectories("/storage");
                        Array.Sort(dirs, StringComparer.Ordinal);
                        foreach (string d in dirs)
                        {
                            string name = Path.GetFileName(d);
                            if (string.IsNullOrEmpty(name) || name == "emulated" || name == "self") continue;
                            bool readable = false;
                            try
                            {
                                string[] probe = Directory.GetFileSystemEntries(d);
                                readable = probe != null;
                            }
                            catch { readable = false; }
                            if (!readable) continue;

                            result.Add(new MountedVolumeInfo
                            {
                                RootPath = d,
                                VolumeLabel = $"外置存储 ({name})",
                                VolumeSerial = 0,
                                AndroidVolumeId = name,
                                IsRemovable = true,
                                IsReady = true
                            });
                        }
                    }
                }
                catch { }
            }
            return result;
        }

#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
        private const uint SEM_FAILCRITICALERRORS = 0x0001;
        private const uint SEM_NOOPENFILEERRORBOX = 0x8000;
        private const uint DRIVE_REMOVABLE = 2;

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetThreadErrorMode(uint dwNewMode, out uint lpOldMode);

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern uint GetDriveTypeW(string lpRootPathName);

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern bool GetVolumeInformationW(
            string lpRootPathName,
            StringBuilder lpVolumeNameBuffer,
            int nVolumeNameSize,
            out uint lpVolumeSerialNumber,
            out uint lpMaximumComponentLength,
            out uint lpFileSystemFlags,
            StringBuilder lpFileSystemNameBuffer,
            int nFileSystemNameSize);

        private static bool TryGetWindowsVolumeInfo(string rootPath, out string volumeLabel, out uint volumeSerial, out bool isRemovable)
        {
            volumeLabel = "";
            volumeSerial = 0;
            isRemovable = false;
            uint oldMode = 0;
            bool changedMode = false;
            try
            {
                changedMode = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, out oldMode);
                uint dtype = GetDriveTypeW(rootPath);
                isRemovable = (dtype == DRIVE_REMOVABLE);

                var labelBuf = new StringBuilder(261);
                var fsBuf = new StringBuilder(64);
                bool ok = GetVolumeInformationW(
                    rootPath,
                    labelBuf, labelBuf.Capacity,
                    out volumeSerial,
                    out _, out _,
                    fsBuf, fsBuf.Capacity);
                if (ok)
                    volumeLabel = labelBuf.ToString().Trim();
                return ok;
            }
            catch
            {
                return false;
            }
            finally
            {
                if (changedMode)
                    SetThreadErrorMode(oldMode, out _);
            }
        }
#else
        private static bool TryGetWindowsVolumeInfo(string rootPath, out string volumeLabel, out uint volumeSerial, out bool isRemovable)
        {
            volumeLabel = "";
            volumeSerial = 0;
            isRemovable = false;
            return false;
        }
#endif
    }
}
