using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

namespace KillTests;

/// <summary>
/// llama.cpp's C API, called through function pointers resolved at run time from a build's DLLs
/// (by default LM Studio's newest Vulkan engine, which ships llama.dll, ggml-base.dll and the
/// backend DLLs). Struct offsets follow include/llama.h and ggml/include/ggml.h at commit 33aeb17;
/// the Check* methods compare them with the defaults the DLL itself returns before anything runs.
/// Structs larger than 8 bytes travel by hidden pointer under the Windows x64 calling convention,
/// which is how they are passed and returned here.
/// </summary>
unsafe sealed class LlamaLib
{
    // llama_model_params: 80 bytes
    const int MpSize = 80, MpDevices = 0, MpBuftOverrides = 8, MpNGpuLayers = 16, MpSplitMode = 20, MpLoadMode = 24, MpMainGpu = 32,
        MpTensorSplit = 40, MpVocabOnly = 72, MpUseExtraBufts = 74;
    /// <summary>llama_load_mode for LoadModel, or null for the default: 0 none (read into memory), 1 mmap, 4 direct I/O.</summary>
    public int? LoadMode;
    // llama_context_params: 176 bytes
    const int CpSize = 176, CpNCtx = 0, CpNBatch = 4, CpNUbatch = 8, CpNSeqMax = 12, CpNThreads = 28, CpNThreadsBatch = 32,
        CpCbEval = 88, CpCbEvalUserData = 96, CpTypeK = 104, CpTypeV = 108, CpOffloadKqv = 145, CpNoPerf = 146,
        CpOpOffload = 147, CpSamplers = 152, CpCtxOther = 168;
    // ggml_tensor
    const int TType = 0, TNe = 16, TNb = 48;
    const int ProcessDecode = 1;  // LLAMA_PROCESS_TYPE_DECODE
    public const int TypeF32 = 0, TypeF16 = 1, TypeI32 = 26;

    public readonly string Dir;
    readonly List<IntPtr> _libs = new();
    static readonly IntPtr* EmptyDeviceList = (IntPtr*)NativeMemory.AllocZeroed(16);

    delegate* unmanaged<void> _backend_init;
    delegate* unmanaged<IntPtr, IntPtr, void> _log_set;
    delegate* unmanaged<byte*, byte*> _model_default_params;
    delegate* unmanaged<byte*, byte*> _context_default_params;
    delegate* unmanaged<byte*, byte*, IntPtr> _model_load_from_file;
    delegate* unmanaged<IntPtr, void> _model_free;
    delegate* unmanaged<IntPtr, byte*, IntPtr> _init_from_model;
    delegate* unmanaged<IntPtr, void> _free;
    delegate* unmanaged<IntPtr, IntPtr> _model_get_vocab;
    delegate* unmanaged<IntPtr, int> _vocab_n_tokens;
    delegate* unmanaged<IntPtr, int> _model_n_layer;
    delegate* unmanaged<IntPtr, int> _model_n_embd;
    delegate* unmanaged<IntPtr, byte*, int, int*, int, byte, byte, int> _tokenize;
    delegate* unmanaged<IntPtr, int, byte*, int, int, byte, int> _token_to_piece;
    delegate* unmanaged<IntPtr, int, byte> _vocab_is_eog;
    delegate* unmanaged<IntPtr, IntPtr> _get_memory;
    delegate* unmanaged<IntPtr, byte, void> _memory_clear;
    delegate* unmanaged<IntPtr, IntPtr> _batch_ext_init;
    delegate* unmanaged<IntPtr, void> _batch_ext_free;
    delegate* unmanaged<IntPtr, void> _batch_ext_clear;
    delegate* unmanaged<IntPtr, int, int, int> _batch_ext_add_token;
    delegate* unmanaged<IntPtr, int, int*, byte> _batch_ext_set_pos;
    delegate* unmanaged<IntPtr, int, byte, byte> _batch_ext_set_output_logits;
    delegate* unmanaged<IntPtr, int, IntPtr, int> _process;
    delegate* unmanaged<IntPtr, int, float*> _get_logits_ith;
    delegate* unmanaged<byte*> _print_system_info;
    delegate* unmanaged<IntPtr, byte*> _ggml_get_name;
    delegate* unmanaged<IntPtr, void*, nuint, nuint, void> _tensor_get;
    delegate* unmanaged<IntPtr, void*, nuint, nuint, void> _tensor_set;
    delegate* unmanaged<int, byte*> _get_type_traits;
    delegate* unmanaged<int, long, nuint> _row_size;
    delegate* unmanaged<nuint> _dev_count;
    delegate* unmanaged<nuint, IntPtr> _dev_get;
    delegate* unmanaged<IntPtr, byte*> _dev_name;
    delegate* unmanaged<IntPtr, byte*> _dev_description;
    delegate* unmanaged<byte*, IntPtr> _backend_load;
    delegate* unmanaged<byte*, void> _backend_load_all_from_path;
    delegate* unmanaged<int, IntPtr> _dev_by_type;
    delegate* unmanaged<IntPtr, IntPtr> _dev_buffer_type;

    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool SetDllDirectoryW(string path);

    LlamaLib(string dir) { Dir = dir; }

    /// <summary>Newest LM Studio Vulkan engine folder, or null.</summary>
    public static string FindEngineDir()
    {
        string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".lmstudio", "extensions", "backends");
        if (!Directory.Exists(root)) return null;
        return Directory.GetDirectories(root, "llama.cpp-win-x86_64-vulkan-*")
            .Where(d => File.Exists(Path.Combine(d, "llama.dll")))
            .OrderByDescending(d => { var m = Regex.Match(Path.GetFileName(d), @"(\d+\.\d+\.\d+)$"); return m.Success ? Version.Parse(m.Groups[1].Value) : new Version(0, 0); })
            .FirstOrDefault();
    }

    public static LlamaLib Load(string dir)
    {
        dir ??= FindEngineDir() ?? throw new DirectoryNotFoundException("No llama.cpp engine found; pass --engine <folder with llama.dll>");
        dir = Path.GetFullPath(dir);
        SetDllDirectoryW(dir);  // so llama.dll's own dependencies resolve from the engine folder
        var lib = new LlamaLib(dir);
        foreach (string n in new[] { "ggml-base.dll", "ggml_llamacpp.dll", "ggml.dll", "llama.dll" })
        {
            string p = Path.Combine(dir, n);
            if (File.Exists(p)) lib._libs.Add(NativeLibrary.Load(p));
        }
        lib.Bind();
        return lib;
    }

    IntPtr Sym(string name)
    {
        foreach (var h in _libs)
            if (NativeLibrary.TryGetExport(h, name, out var a)) return a;
        throw new EntryPointNotFoundException(name + " is not exported by the llama.cpp DLLs in " + Dir);
    }

    void Bind()
    {
        _backend_init = (delegate* unmanaged<void>)Sym("llama_backend_init");
        _log_set = (delegate* unmanaged<IntPtr, IntPtr, void>)Sym("llama_log_set");
        _model_default_params = (delegate* unmanaged<byte*, byte*>)Sym("llama_model_default_params");
        _context_default_params = (delegate* unmanaged<byte*, byte*>)Sym("llama_context_default_params");
        _model_load_from_file = (delegate* unmanaged<byte*, byte*, IntPtr>)Sym("llama_model_load_from_file");
        _model_free = (delegate* unmanaged<IntPtr, void>)Sym("llama_model_free");
        _init_from_model = (delegate* unmanaged<IntPtr, byte*, IntPtr>)Sym("llama_init_from_model");
        _free = (delegate* unmanaged<IntPtr, void>)Sym("llama_free");
        _model_get_vocab = (delegate* unmanaged<IntPtr, IntPtr>)Sym("llama_model_get_vocab");
        _vocab_n_tokens = (delegate* unmanaged<IntPtr, int>)Sym("llama_vocab_n_tokens");
        _model_n_layer = (delegate* unmanaged<IntPtr, int>)Sym("llama_model_n_layer");
        _model_n_embd = (delegate* unmanaged<IntPtr, int>)Sym("llama_model_n_embd");
        _tokenize = (delegate* unmanaged<IntPtr, byte*, int, int*, int, byte, byte, int>)Sym("llama_tokenize");
        _token_to_piece = (delegate* unmanaged<IntPtr, int, byte*, int, int, byte, int>)Sym("llama_token_to_piece");
        _vocab_is_eog = (delegate* unmanaged<IntPtr, int, byte>)Sym("llama_vocab_is_eog");
        _get_memory = (delegate* unmanaged<IntPtr, IntPtr>)Sym("llama_get_memory");
        _memory_clear = (delegate* unmanaged<IntPtr, byte, void>)Sym("llama_memory_clear");
        _batch_ext_init = (delegate* unmanaged<IntPtr, IntPtr>)Sym("llama_batch_ext_init");
        _batch_ext_free = (delegate* unmanaged<IntPtr, void>)Sym("llama_batch_ext_free");
        _batch_ext_clear = (delegate* unmanaged<IntPtr, void>)Sym("llama_batch_ext_clear");
        _batch_ext_add_token = (delegate* unmanaged<IntPtr, int, int, int>)Sym("llama_batch_ext_add_token");
        _batch_ext_set_pos = (delegate* unmanaged<IntPtr, int, int*, byte>)Sym("llama_batch_ext_set_pos");
        _batch_ext_set_output_logits = (delegate* unmanaged<IntPtr, int, byte, byte>)Sym("llama_batch_ext_set_output_logits");
        _process = (delegate* unmanaged<IntPtr, int, IntPtr, int>)Sym("llama_process");
        _get_logits_ith = (delegate* unmanaged<IntPtr, int, float*>)Sym("llama_get_logits_ith");
        _print_system_info = (delegate* unmanaged<byte*>)Sym("llama_print_system_info");
        _ggml_get_name = (delegate* unmanaged<IntPtr, byte*>)Sym("ggml_get_name");
        _tensor_get = (delegate* unmanaged<IntPtr, void*, nuint, nuint, void>)Sym("ggml_backend_tensor_get");
        _tensor_set = (delegate* unmanaged<IntPtr, void*, nuint, nuint, void>)Sym("ggml_backend_tensor_set");
        _get_type_traits = (delegate* unmanaged<int, byte*>)Sym("ggml_get_type_traits");
        _row_size = (delegate* unmanaged<int, long, nuint>)Sym("ggml_row_size");
        _dev_count = (delegate* unmanaged<nuint>)Sym("ggml_backend_dev_count");
        _dev_get = (delegate* unmanaged<nuint, IntPtr>)Sym("ggml_backend_dev_get");
        _dev_name = (delegate* unmanaged<IntPtr, byte*>)Sym("ggml_backend_dev_name");
        _dev_description = (delegate* unmanaged<IntPtr, byte*>)Sym("ggml_backend_dev_description");
        _backend_load = (delegate* unmanaged<byte*, IntPtr>)Sym("ggml_backend_load");
        _backend_load_all_from_path = (delegate* unmanaged<byte*, void>)Sym("ggml_backend_load_all_from_path");
        _dev_by_type = (delegate* unmanaged<int, IntPtr>)Sym("ggml_backend_dev_by_type");
        _dev_buffer_type = (delegate* unmanaged<IntPtr, IntPtr>)Sym("ggml_backend_dev_buffer_type");
    }

    static byte[] Utf8Z(string s) => Encoding.UTF8.GetBytes(s + "\0");
    public static string Str(byte* p) => p == null ? "" : Marshal.PtrToStringUTF8((IntPtr)p) ?? "";

    // ---- logging and the graph evaluation callback ----

    public static TextWriter LogFile;
    [UnmanagedCallersOnly]
    static void LogThunk(int level, byte* text, IntPtr ud)
    {
        try
        {
            string s = Str(text);
            LogFile?.Write(s);
            if (level == 4) Console.Error.Write(s);  // GGML_LOG_LEVEL_ERROR
        }
        catch { /* never throw into native code */ }
    }

    /// <summary>Called for every graph node: (tensor, ask) -> wanted (ask) or continue (!ask).</summary>
    public static Func<IntPtr, bool, bool> EvalHandler;
    public static Exception CallbackError;
    [UnmanagedCallersOnly]
    static byte EvalThunk(IntPtr t, byte ask, IntPtr ud)
    {
        try
        {
            var h = EvalHandler;
            if (h == null) return ask != 0 ? (byte)0 : (byte)1;
            return h(t, ask != 0) ? (byte)1 : (byte)0;
        }
        catch (Exception e)
        {
            CallbackError ??= e;
            return 0;
        }
    }
    public static IntPtr EvalCallback => (IntPtr)(delegate* unmanaged<IntPtr, byte, IntPtr, byte>)&EvalThunk;

    // ---- setup ----

    public void Init(TextWriter log)
    {
        LogFile = log;
        _log_set((IntPtr)(delegate* unmanaged<int, byte*, IntPtr, void>)&LogThunk, IntPtr.Zero);
        _backend_init();
    }

    public string SystemInfo => Str(_print_system_info());

    /// <summary>Loads backends if the build keeps them in separate DLLs. CPU-only skips the GPU backends entirely.</summary>
    public List<string> LoadBackends(bool cpuOnly)
    {
        if (_dev_count() == 0)
        {
            if (cpuOnly) { fixed (byte* p = Utf8Z(Path.Combine(Dir, "ggml-cpu.dll"))) _backend_load(p); }
            else { fixed (byte* p = Utf8Z(Dir)) _backend_load_all_from_path(p); }
        }
        var devs = new List<string>();
        for (nuint i = 0; i < _dev_count(); i++)
        {
            IntPtr d = _dev_get(i);
            devs.Add(Str(_dev_name(d)) + " (" + Str(_dev_description(d)) + ")");
        }
        if (devs.Count == 0) throw new InvalidOperationException("No ggml backend could be loaded from " + Dir);
        return devs;
    }

    static string Hex(byte[] b, int n) => string.Join(" ", b.Take(n).Select(x => x.ToString("x2")));

    /// <summary>
    /// Loads a model; with nCpuMoe the routed experts of the first N layers stay in CPU memory, like llama.cpp's
    /// --n-cpu-moe (same override patterns). The override list lives for the process: the model refers to it.
    /// </summary>
    public IntPtr LoadModel(string path, bool cpuOnly, int nCpuMoe)
    {
        if (nCpuMoe <= 0 || cpuOnly) return LoadModel(path, cpuOnly);
        IntPtr cpuDev = _dev_by_type(0);  // GGML_BACKEND_DEVICE_TYPE_CPU
        if (cpuDev == IntPtr.Zero) throw new InvalidOperationException("no CPU backend device");
        IntPtr cpuBuft = _dev_buffer_type(cpuDev);
        var ov = (IntPtr*)NativeMemory.AllocZeroed((nuint)(16 * (nCpuMoe + 1)));
        for (int i = 0; i < nCpuMoe; i++)
        {
            ov[2 * i] = Marshal.StringToHGlobalAnsi($@"blk\.{i}\.ffn_(up|down|gate|gate_up)_(ch|)exps");
            ov[2 * i + 1] = cpuBuft;
        }
        return LoadModel(path, cpuOnly, (IntPtr)ov);
    }

    public IntPtr LoadModel(string path, bool cpuOnly) => LoadModel(path, cpuOnly, IntPtr.Zero);

    IntPtr LoadModel(string path, bool cpuOnly, IntPtr overrides)
    {
        var mp = new byte[512];
        fixed (byte* b = mp)
        {
            _model_default_params(b);
            // Layout check against the documented defaults: no devices/overrides/tensor split, layer split, GPU 0, repacking on.
            bool ok = *(IntPtr*)(b + MpDevices) == IntPtr.Zero && *(IntPtr*)(b + MpBuftOverrides) == IntPtr.Zero
                && *(int*)(b + MpSplitMode) == 1 && *(int*)(b + MpMainGpu) == 0 && *(IntPtr*)(b + MpTensorSplit) == IntPtr.Zero
                && b[MpVocabOnly] == 0 && b[MpUseExtraBufts] == 1;
            if (!ok) throw new InvalidOperationException("llama_model_params layout differs from llama.h at 33aeb17: " + Hex(mp, MpSize));
            if (cpuOnly)
            {
                *(IntPtr*)(b + MpDevices) = (IntPtr)EmptyDeviceList;  // an empty NULL-terminated list: no GPU devices
                *(int*)(b + MpNGpuLayers) = 0;
            }
            else *(int*)(b + MpNGpuLayers) = -1;  // all layers
            *(IntPtr*)(b + MpBuftOverrides) = overrides;
            if (LoadMode is int lm) *(int*)(b + MpLoadMode) = lm;
            b[MpUseExtraBufts] = 0;  // no CPU weight repacking, so the weights stay in the file mapping
            IntPtr m;
            fixed (byte* p = Utf8Z(path)) m = _model_load_from_file(p, b);
            if (m == IntPtr.Zero) throw new InvalidOperationException("llama_model_load_from_file failed for " + path + " (see the llama log)");
            return m;
        }
    }

    public IntPtr NewContext(IntPtr model, int nCtx, int nBatch, int threads, bool withCallback, int nSeqMax = 1)
    {
        var cp = new byte[512];
        fixed (byte* b = cp)
        {
            _context_default_params(b);
            bool ok = *(uint*)(b + CpNUbatch) == 512 && *(uint*)(b + CpNSeqMax) == 1
                && *(IntPtr*)(b + CpCbEval) == IntPtr.Zero && *(IntPtr*)(b + CpCbEvalUserData) == IntPtr.Zero
                && *(int*)(b + CpTypeK) == TypeF16 && *(int*)(b + CpTypeV) == TypeF16
                && b[CpOffloadKqv] == 1 && b[CpOpOffload] == 1
                && *(IntPtr*)(b + CpSamplers) == IntPtr.Zero && *(IntPtr*)(b + CpCtxOther) == IntPtr.Zero;
            if (!ok) throw new InvalidOperationException("llama_context_params layout differs from llama.h at 33aeb17: " + Hex(cp, CpSize));
            *(uint*)(b + CpNCtx) = (uint)nCtx;
            *(uint*)(b + CpNBatch) = (uint)nBatch;
            *(uint*)(b + CpNUbatch) = (uint)nBatch;  // one ubatch per call, so callback tensors map 1:1 to the batch
            *(uint*)(b + CpNSeqMax) = (uint)nSeqMax;
            *(int*)(b + CpNThreads) = threads;
            *(int*)(b + CpNThreadsBatch) = threads;
            *(IntPtr*)(b + CpCbEval) = withCallback ? EvalCallback : IntPtr.Zero;
            // op offload stays off unless KILLTESTS_OP_OFFLOAD=1: prompt runs with host-resident Q4 experts
            // (LLAMA_KT_PREFILL) need it to compute them on the GPU, as llama-server does by default
            b[CpOpOffload] = (byte)(Environment.GetEnvironmentVariable("KILLTESTS_OP_OFFLOAD") == "1" ? 1 : 0);
            b[CpNoPerf] = 1;
            IntPtr c = _init_from_model(model, b);
            if (c == IntPtr.Zero) throw new InvalidOperationException("llama_init_from_model failed (see the llama log)");
            return c;
        }
    }

    public void FreeContext(IntPtr ctx) => _free(ctx);
    public void FreeModel(IntPtr model) => _model_free(model);
    public IntPtr Vocab(IntPtr model) => _model_get_vocab(model);
    public int VocabSize(IntPtr vocab) => _vocab_n_tokens(vocab);
    public int NLayer(IntPtr model) => _model_n_layer(model);
    public int NEmbd(IntPtr model) => _model_n_embd(model);
    public bool IsEog(IntPtr vocab, int tok) => _vocab_is_eog(vocab, tok) != 0;
    public void ClearMemory(IntPtr ctx) => _memory_clear(_get_memory(ctx), 1);
    public IntPtr NewBatch(IntPtr ctx) => _batch_ext_init(ctx);
    public void FreeBatch(IntPtr batch) => _batch_ext_free(batch);
    public float* Logits(IntPtr ctx, int i) => _get_logits_ith(ctx, i);

    public int[] Tokenize(IntPtr vocab, string text, bool parseSpecial)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(text);
        var toks = new int[utf8.Length + 16];
        int n;
        fixed (byte* t = utf8) fixed (int* o = toks)
            n = _tokenize(vocab, t, utf8.Length, o, toks.Length, 0, (byte)(parseSpecial ? 1 : 0));
        if (n < 0) throw new InvalidOperationException("llama_tokenize failed: " + n);
        Array.Resize(ref toks, n);
        return toks;
    }

    public string Piece(IntPtr vocab, int tok)
    {
        var buf = new byte[256];
        int n;
        fixed (byte* b = buf) n = _token_to_piece(vocab, tok, b, buf.Length, 0, 1);
        return n > 0 ? Encoding.UTF8.GetString(buf, 0, n) : "";
    }

    /// <summary>Runs one batch of tokens at positions pos0.. on sequence 0.</summary>
    public void Decode(IntPtr ctx, IntPtr batch, ReadOnlySpan<int> tokens, int pos0, bool allLogits)
    {
        _batch_ext_clear(batch);
        for (int i = 0; i < tokens.Length; i++)
        {
            int idx = _batch_ext_add_token(batch, 0, tokens[i]);
            if (idx != i) throw new InvalidOperationException("llama_batch_ext_add_token returned " + idx);
            int pos = pos0 + i;
            if (_batch_ext_set_pos(batch, idx, &pos) == 0) throw new InvalidOperationException("llama_batch_ext_set_pos failed");
            if (allLogits || i == tokens.Length - 1) _batch_ext_set_output_logits(batch, idx, 1);
        }
        int rc = _process(ctx, ProcessDecode, batch);
        if (CallbackError != null) throw new InvalidOperationException("eval callback failed", CallbackError);
        if (rc != 0) throw new InvalidOperationException("llama_process returned " + rc);
    }

    /// <summary>Runs one batch holding several sequences; every token gets logits.</summary>
    public void DecodeSeqs(IntPtr ctx, IntPtr batch, int[] tokens, int[] seqs, int[] positions)
    {
        _batch_ext_clear(batch);
        for (int i = 0; i < tokens.Length; i++)
        {
            int idx = _batch_ext_add_token(batch, seqs[i], tokens[i]);
            if (idx != i) throw new InvalidOperationException("llama_batch_ext_add_token returned " + idx);
            int pos = positions[i];
            if (_batch_ext_set_pos(batch, idx, &pos) == 0) throw new InvalidOperationException("llama_batch_ext_set_pos failed");
            _batch_ext_set_output_logits(batch, idx, 1);
        }
        int rc = _process(ctx, ProcessDecode, batch);
        if (CallbackError != null) throw new InvalidOperationException("eval callback failed", CallbackError);
        if (rc != 0) throw new InvalidOperationException("llama_process returned " + rc);
    }

    // ---- tensors ----

    /// <summary>Overwrites a contiguous tensor's data; from the eval callback this changes what later graph nodes read.</summary>
    public void Write4(IntPtr t, void* src)
    {
        long ne0 = Ne(t, 0), ne1 = Ne(t, 1), ne2 = Ne(t, 2);
        if (Nb(t, 0) != 4 || Nb(t, 1) != (ulong)ne0 * 4 || (ne2 > 1 && Nb(t, 2) != (ulong)(ne0 * ne1) * 4))
            throw new InvalidOperationException($"{Name(t)} is not contiguous");
        _tensor_set(t, src, 0, (nuint)(ne0 * ne1 * ne2 * 4));
    }

    public string Name(IntPtr t) => Str(_ggml_get_name(t));
    public byte* NamePtr(IntPtr t) => _ggml_get_name(t);
    public static int Type(IntPtr t) => *(int*)((byte*)t + TType);
    public static long Ne(IntPtr t, int i) => *(long*)((byte*)t + TNe + 8 * i);
    public static ulong Nb(IntPtr t, int i) => *(ulong*)((byte*)t + TNb + 8 * i);

    /// <summary>Copies a tensor of 4-byte elements to dst as [ne2][ne1][ne0], following the strides of views.</summary>
    public void Read4(IntPtr t, void* dst)
    {
        long ne0 = Ne(t, 0), ne1 = Ne(t, 1), ne2 = Ne(t, 2);
        ulong nb0 = Nb(t, 0), nb1 = Nb(t, 1), nb2 = Nb(t, 2);
        if (nb0 != 4 || Ne(t, 3) != 1) throw new InvalidOperationException($"unexpected layout for {Name(t)}: nb0={nb0}, ne3={Ne(t, 3)}");
        ulong row = (ulong)ne0 * 4;
        if (nb1 == row && (ne2 == 1 || nb2 == row * (ulong)ne1))
        {
            _tensor_get(t, dst, 0, (nuint)(row * (ulong)ne1 * (ulong)ne2));
            return;
        }
        byte* d = (byte*)dst;
        for (long i2 = 0; i2 < ne2; i2++)
            for (long i1 = 0; i1 < ne1; i1++, d += row)
                _tensor_get(t, d, (nuint)((ulong)i1 * nb1 + (ulong)i2 * nb2), (nuint)row);
    }

    // ---- quantized weights ----

    public nuint RowSize(int type, long ne0) => _row_size(type, ne0);

    public string TypeName(int type) => Str(*(byte**)_get_type_traits(type));

    /// <summary>The reference dequantizer for a ggml type: (src, dst, count).</summary>
    public delegate* unmanaged<void*, float*, long, void> ToFloat(int type)
    {
        byte* tt = _get_type_traits(type);
        var f = *(delegate* unmanaged<void*, float*, long, void>*)(tt + 40);
        if (f == null && type != TypeF32) throw new NotSupportedException("no dequantizer for type " + TypeName(type));
        return f;
    }
}
