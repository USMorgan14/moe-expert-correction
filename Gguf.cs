using System;
using System.Collections.Generic;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Text;

namespace KillTests;

sealed class GgufTensor
{
    public string Name;
    public int Type;
    public int NDims;
    public long[] Ne = { 1, 1, 1, 1 };
    public long Offset;  // absolute file offset of the tensor data
}

/// <summary>Reads GGUF metadata and tensor locations; maps the file read-only for weight access.</summary>
sealed unsafe class GgufFile : IDisposable
{
    public readonly string Path;
    public readonly Dictionary<string, object> Kv = new();
    public readonly Dictionary<string, GgufTensor> Tensors = new();
    public readonly List<GgufTensor> Order = new();  // file order
    public uint Version;
    public long NKv, KvEnd;  // the metadata section spans bytes [24, KvEnd)
    public long Alignment = 32;
    public long DataStart;
    MemoryMappedFile _mmf;
    MemoryMappedViewAccessor _view;
    byte* _base;

    GgufFile(string path) { Path = path; }

    public static GgufFile Open(string path)
    {
        var g = new GgufFile(path);
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20);
        using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);
        if (br.ReadUInt32() != 0x46554747) throw new InvalidDataException(path + " is not a GGUF file");
        uint version = br.ReadUInt32();
        if (version < 2) throw new InvalidDataException("GGUF version " + version + " is not supported");
        g.Version = version;
        long nTensors = (long)br.ReadUInt64(), nKv = (long)br.ReadUInt64();
        g.NKv = nKv;
        for (long i = 0; i < nKv; i++)
        {
            string key = ReadStr(br);
            uint vt = br.ReadUInt32();
            g.Kv[key] = ReadValue(br, vt);
        }
        g.KvEnd = fs.Position;
        var rel = new List<(GgufTensor t, long off)>();
        for (long i = 0; i < nTensors; i++)
        {
            var t = new GgufTensor { Name = ReadStr(br) };
            uint nd = br.ReadUInt32();
            t.NDims = (int)nd;
            for (int d = 0; d < nd; d++) t.Ne[d] = (long)br.ReadUInt64();
            t.Type = (int)br.ReadUInt32();
            rel.Add((t, (long)br.ReadUInt64()));
        }
        long align = g.Kv.TryGetValue("general.alignment", out var a) ? Convert.ToInt64(a) : 32;
        g.Alignment = align;
        g.DataStart = (fs.Position + align - 1) / align * align;
        foreach (var (t, off) in rel)
        {
            t.Offset = g.DataStart + off;
            g.Tensors[t.Name] = t;
            g.Order.Add(t);
        }
        return g;
    }

    /// <summary>
    /// Writes a GGUF with the metadata and tensor order of <paramref name="baseFile"/>, taking each tensor's
    /// type and data from <paramref name="other"/> when <paramref name="useOther"/> says so, else from the base.
    /// Shapes must match. Used to put one file's expert tensors into another file's model.
    /// </summary>
    public static void WriteHybrid(GgufFile baseFile, GgufFile other, Func<string, bool> useOther, Func<GgufTensor, long> bytesOf, string outPath, Action<string> log)
    {
        long align = baseFile.Alignment;
        long Pad(long x) => (x + align - 1) / align * align;
        var plan = new List<(GgufTensor info, GgufFile from, GgufTensor src, long rel, long size)>();
        long rel = 0;
        foreach (var t in baseFile.Order)
        {
            var from = useOther(t.Name) ? other : baseFile;
            var src = from.Tensor(t.Name);
            for (int d = 0; d < 4; d++)
                if (src.Ne[d] != t.Ne[d]) throw new InvalidDataException($"{t.Name}: shapes differ between the files");
            long size = bytesOf(src);
            plan.Add((t, from, src, rel, size));
            rel = Pad(rel + size);
        }
        string tmp = outPath + ".partial";
        using (var outFs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 22))
        {
            var bw = new BinaryWriter(outFs, Encoding.UTF8, leaveOpen: true);
            bw.Write(0x46554747u);
            bw.Write(baseFile.Version);
            bw.Write((ulong)plan.Count);
            bw.Write((ulong)baseFile.NKv);
            bw.Flush();
            using (var inFs = new FileStream(baseFile.Path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20))
            {
                inFs.Position = 24;
                CopyBytes(inFs, outFs, baseFile.KvEnd - 24);
            }
            foreach (var p in plan)
            {
                byte[] name = Encoding.UTF8.GetBytes(p.info.Name);
                bw.Write((ulong)name.Length);
                bw.Write(name);
                bw.Write((uint)p.info.NDims);
                for (int d = 0; d < p.info.NDims; d++) bw.Write((ulong)p.info.Ne[d]);
                bw.Write((uint)p.src.Type);
                bw.Write((ulong)p.rel);
            }
            bw.Flush();
            ZeroPad(outFs, Pad(outFs.Position) - outFs.Position);
            long dataStart = outFs.Position;
            var streams = new Dictionary<GgufFile, FileStream>();
            try
            {
                long done = 0, total = rel;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                foreach (var p in plan)
                {
                    if (!streams.TryGetValue(p.from, out var s))
                        streams[p.from] = s = new FileStream(p.from.Path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20, FileOptions.SequentialScan);
                    if (outFs.Position != dataStart + p.rel) throw new InvalidOperationException("tensor data out of place: " + p.info.Name);
                    s.Position = p.src.Offset;
                    CopyBytes(s, outFs, p.size);
                    ZeroPad(outFs, Pad(p.size) - p.size);
                    done += Pad(p.size);
                    if (sw.Elapsed.TotalSeconds > 20) { log($"  {done / 1e9:F1} of {total / 1e9:F1} GB written"); sw.Restart(); }
                }
            }
            finally { foreach (var s in streams.Values) s.Dispose(); }
        }
        File.Move(tmp, outPath, overwrite: true);
    }

    static void CopyBytes(Stream src, Stream dst, long n)
    {
        var buf = new byte[8 << 20];
        while (n > 0)
        {
            int k = src.Read(buf, 0, (int)Math.Min(buf.Length, n));
            if (k <= 0) throw new EndOfStreamException();
            dst.Write(buf, 0, k);
            n -= k;
        }
    }

    static void ZeroPad(Stream s, long n)
    {
        if (n > 0) s.Write(new byte[n], 0, (int)n);
    }

    static string ReadStr(BinaryReader br)
    {
        long n = (long)br.ReadUInt64();
        return Encoding.UTF8.GetString(br.ReadBytes(checked((int)n)));
    }

    static object ReadValue(BinaryReader br, uint vt)
    {
        switch (vt)
        {
            case 0: return br.ReadByte();
            case 1: return br.ReadSByte();
            case 2: return br.ReadUInt16();
            case 3: return br.ReadInt16();
            case 4: return br.ReadUInt32();
            case 5: return br.ReadInt32();
            case 6: return br.ReadSingle();
            case 7: return br.ReadByte() != 0;
            case 8: return ReadStr(br);
            case 10: return br.ReadUInt64();
            case 11: return br.ReadInt64();
            case 12: return br.ReadDouble();
            case 9:
            {
                uint et = br.ReadUInt32();
                long n = (long)br.ReadUInt64();
                // Only the length of arrays is kept (vocabularies are large and not needed here).
                for (long i = 0; i < n; i++) ReadValue(br, et);
                return n;
            }
            default: throw new InvalidDataException("unknown GGUF value type " + vt);
        }
    }

    public string Arch => Kv.TryGetValue("general.architecture", out var a) ? (string)a : "";

    public double Num(string key, double fallback)
    {
        if (!Kv.TryGetValue(key, out var v)) return fallback;
        return v switch { bool b => b ? 1 : 0, string => fallback, _ => Convert.ToDouble(v) };
    }

    public GgufTensor Tensor(string name) =>
        Tensors.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException(name + " not found in " + System.IO.Path.GetFileName(Path));

    public byte* Base
    {
        get
        {
            if (_base == null)
            {
                _mmf = MemoryMappedFile.CreateFromFile(Path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
                _view = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
                byte* p = null;
                _view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
                _base = p + _view.PointerOffset;
            }
            return _base;
        }
    }

    public void Dispose()
    {
        if (_base != null)
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
            _mmf.Dispose();
            _base = null;
        }
    }
}
