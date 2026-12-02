// Gate-mass and correction-norm tests (K4, K5) plus a coarse-tier quality check (KL), on a real MoE model.
//
//   capture  Runs the Q4 reference model on the CPU through llama.cpp with an eval callback and keeps, per MoE
//            layer and token: the expert input x (attn_post_norm), the router probabilities, the selected experts
//            and their normalized gates, and norms of the layer's outputs. Also keeps the reference logits.
//   analyze  Recomputes every selected expert on the captured x twice, from the Q4 and the coarse GGUF (weights
//            dequantized by ggml's own reference code), and measures how much of the coarse error the top-r
//            experts carry, and how large the correction is next to the expert output and the residual stream.
//   kl       Runs the coarse model on the same tokens and compares its next-token distribution with the reference.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace KillTests;

sealed class MoeOptions
{
    public string Engine;       // folder with llama.dll (default: newest LM Studio Vulkan engine)
    public string Model;        // reference GGUF (Q4_K_M)
    public string Coarse;       // coarse-tier GGUF (IQ2_XXS)
    public string Work;         // folder for the capture (~1 GB)
    public string Out = "results";
    public List<string> Corpus = new();  // text files; a file whose name starts with "chat" holds a user prompt
    public int MaxDocTokens = 1024;
    public int ChatTokens = 512;
    public int Threads = 8;
    public int Batch = 512;
    public int Validate = 64;
    public int TopK = 40;
    public string HybridOut;    // moe-hybrid: output GGUF
    public string Configs;      // moe-emulate: r:L pairs, e.g. "0:0,2:0,2:1"; moe-proto: r values, e.g. "0,2,8"
    public int NCpuMoe;         // moe-proto: routed experts of the first N layers on the CPU (llama.cpp's --n-cpu-moe)
    public int KtThreads = 8;   // moe-proto: CPU threads of the correction worker
    public int Steps;           // moe-proto: positions per document to score (0: all)
    public int Docs;            // moe-proto: documents decoded (0: all)
    public int? LoadMode;       // moe-proto: llama_load_mode (0 none, 1 mmap, 4 direct I/O); default llama.cpp's
    public string Sweep;        // moe-kt-bench: "pf:fuse:affinity:threads" tunings, comma-separated
    public int Prefix;          // moe-proto: first N tokens of each document run as a prompt and are not scored
    public int PrefixChunk;     // moe-proto: prompt batch size (0: the whole prefix in one batch); the prototype corrects batches of <= 16 tokens
    public bool LogitsOnly;     // moe-capture: reference logits only, no per-layer capture (capture.bin), for long documents
    public List<int> ScoreAt = new();  // moe-capture --logits-only: windows [a, a + ScoreLen) per document get reference logits (none: all)
    public int ScoreLen = 512;
}

sealed class CapDoc
{
    public string Name { get; set; }
    public string Source { get; set; }
    public int Start { get; set; }
    public int[] Tokens { get; set; }
}

sealed class CaptureMeta
{
    public string Model { get; set; }
    public string Engine { get; set; }
    public string Timestamp { get; set; }
    public List<string> Devices { get; set; } = new();
    public int NLayer { get; set; }
    public int NEmbd { get; set; }
    public int NExpert { get; set; }
    public int NUsed { get; set; }
    public int NFf { get; set; }
    public int NVocab { get; set; }
    public int NTokens { get; set; }
    public int NValidate { get; set; }
    public int TopK { get; set; }
    public int Threads { get; set; }
    public double ExpertWeightsScale { get; set; }
    public double PrefillTokPerSec { get; set; }
    public double GenerateTokPerSec { get; set; }
    public bool HaveTopK { get; set; }
    public bool HaveWeights { get; set; }
    public string ChatText { get; set; }
    public List<CapDoc> Docs { get; set; } = new();
}

/// <summary>Per-layer arrays captured from the reference run; saved as one binary file.</summary>
sealed class CaptureData
{
    public int NLayer, NEmbd, NExpert, NUsed, NTok, NVal;
    public Half[][] X;          // [layer][token * nEmbd]   expert input (attn_post_norm)
    public float[][] P;         // [layer][token * nExpert] router probabilities
    public int[][] Ids;         // [layer][token * nUsed]   selected experts
    public float[][] W;         // [layer][token * nUsed]   normalized gates
    public float[][] HNorm;     // [layer][token]           ||l_out||, the residual stream after the layer
    public float[][] FNorm;     // [layer][token]           ||ffn_out||, routed + shared expert output
    public float[][] MNorm;     // [layer][token]           ||ffn_moe_out||, routed output
    public float[][] ValDown;   // [layer][token * nUsed * nEmbd] llama.cpp's own per-expert outputs, first NVal tokens
    public float[][] ValMoe;    // [layer][token * nEmbd]   llama.cpp's routed output, first NVal tokens

    public CaptureData(int nLayer, int nEmbd, int nExpert, int nUsed, int nTok, int nVal)
    {
        NLayer = nLayer; NEmbd = nEmbd; NExpert = nExpert; NUsed = nUsed; NTok = nTok; NVal = nVal;
        X = new Half[nLayer][]; P = new float[nLayer][]; Ids = new int[nLayer][]; W = new float[nLayer][];
        HNorm = new float[nLayer][]; FNorm = new float[nLayer][]; MNorm = new float[nLayer][];
        ValDown = new float[nLayer][]; ValMoe = new float[nLayer][];
        for (int l = 0; l < nLayer; l++)
        {
            X[l] = new Half[(long)nTok * nEmbd]; P[l] = new float[(long)nTok * nExpert];
            Ids[l] = new int[nTok * nUsed]; W[l] = new float[nTok * nUsed];
            HNorm[l] = new float[nTok]; FNorm[l] = new float[nTok]; MNorm[l] = new float[nTok];
            ValDown[l] = new float[(long)nVal * nUsed * nEmbd]; ValMoe[l] = new float[(long)nVal * nEmbd];
        }
    }

    public void Save(string path)
    {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 22);
        using var bw = new BinaryWriter(fs);
        bw.Write(0x50414345u); // "ECAP"
        foreach (int v in new[] { NLayer, NEmbd, NExpert, NUsed, NTok, NVal }) bw.Write(v);
        for (int l = 0; l < NLayer; l++)
        {
            fs.Write(MemoryMarshal.AsBytes(X[l].AsSpan())); fs.Write(MemoryMarshal.AsBytes(P[l].AsSpan()));
            fs.Write(MemoryMarshal.AsBytes(Ids[l].AsSpan())); fs.Write(MemoryMarshal.AsBytes(W[l].AsSpan()));
            fs.Write(MemoryMarshal.AsBytes(HNorm[l].AsSpan())); fs.Write(MemoryMarshal.AsBytes(FNorm[l].AsSpan()));
            fs.Write(MemoryMarshal.AsBytes(MNorm[l].AsSpan()));
            fs.Write(MemoryMarshal.AsBytes(ValDown[l].AsSpan())); fs.Write(MemoryMarshal.AsBytes(ValMoe[l].AsSpan()));
        }
    }

    public static CaptureData Load(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 22);
        using var br = new BinaryReader(fs);
        if (br.ReadUInt32() != 0x50414345u) throw new InvalidDataException(path + " is not a capture file");
        var d = new CaptureData(br.ReadInt32(), br.ReadInt32(), br.ReadInt32(), br.ReadInt32(), br.ReadInt32(), br.ReadInt32());
        for (int l = 0; l < d.NLayer; l++)
        {
            fs.ReadExactly(MemoryMarshal.AsBytes(d.X[l].AsSpan())); fs.ReadExactly(MemoryMarshal.AsBytes(d.P[l].AsSpan()));
            fs.ReadExactly(MemoryMarshal.AsBytes(d.Ids[l].AsSpan())); fs.ReadExactly(MemoryMarshal.AsBytes(d.W[l].AsSpan()));
            fs.ReadExactly(MemoryMarshal.AsBytes(d.HNorm[l].AsSpan())); fs.ReadExactly(MemoryMarshal.AsBytes(d.FNorm[l].AsSpan()));
            fs.ReadExactly(MemoryMarshal.AsBytes(d.MNorm[l].AsSpan()));
            fs.ReadExactly(MemoryMarshal.AsBytes(d.ValDown[l].AsSpan())); fs.ReadExactly(MemoryMarshal.AsBytes(d.ValMoe[l].AsSpan()));
        }
        return d;
    }
}

/// <summary>Receives graph tensors from the eval callback during capture.</summary>
sealed unsafe class CaptureSink
{
    public enum Kind { None = -1, X, Probs, TopK, Weights, Down, MoeOut, FfnOut, LOut, Count }

    readonly LlamaLib L;
    readonly CaptureData D;
    public int Base, NTok;
    public bool On;
    public readonly int[,] Seen;
    public readonly HashSet<string> Layer0Names = new();
    float[] _tmp = new float[1 << 20];

    public CaptureSink(LlamaLib l, CaptureData d) { L = l; D = d; Seen = new int[d.NLayer, (int)Kind.Count]; }

    public bool Handle(IntPtr t, bool ask)
    {
        if (!On) return !ask;
        byte* np = L.NamePtr(t);
        if (np == null) return !ask;
        int len = 0;
        while (len < 64 && np[len] != 0) len++;
        var name = new ReadOnlySpan<byte>(np, len);
        int dash = name.LastIndexOf((byte)'-');
        if (dash <= 0 || dash == len - 1) return !ask;
        int il = 0;
        for (int i = dash + 1; i < len; i++)
        {
            byte c = name[i];
            if (c < (byte)'0' || c > (byte)'9') return !ask;
            il = il * 10 + (c - '0');
        }
        if (il >= D.NLayer) return !ask;
        if (ask && il == 0 && Base == 0) Layer0Names.Add(Encoding.ASCII.GetString(name));
        Kind k = Classify(name[..dash]);
        if (k == Kind.None || (k == Kind.Down && Base >= D.NVal)) return !ask;
        if (ask) return true;
        Store(t, k, il);
        return true;
    }

    static Kind Classify(ReadOnlySpan<byte> n)
    {
        if (n.SequenceEqual("attn_post_norm"u8) || n.SequenceEqual("ffn_norm"u8)) return Kind.X;   // qwen35moe, qwen3moe
        if (n.SequenceEqual("ffn_moe_probs"u8)) return Kind.Probs;
        if (n.SequenceEqual("ffn_moe_topk"u8)) return Kind.TopK;
        if (n.SequenceEqual("ffn_moe_weights_norm"u8)) return Kind.Weights;
        if (n.SequenceEqual("ffn_moe_down"u8)) return Kind.Down;
        if (n.SequenceEqual("ffn_moe_out"u8)) return Kind.MoeOut;
        if (n.SequenceEqual("ffn_out"u8)) return Kind.FfnOut;
        if (n.SequenceEqual("l_out"u8)) return Kind.LOut;
        return Kind.None;
    }

    void Expect(IntPtr t, long ne0, long ne1, long ne2)
    {
        if (LlamaLib.Ne(t, 0) != ne0 || LlamaLib.Ne(t, 1) != ne1 || LlamaLib.Ne(t, 2) != ne2)
            throw new InvalidOperationException($"{L.Name(t)}: shape [{LlamaLib.Ne(t, 0)}, {LlamaLib.Ne(t, 1)}, {LlamaLib.Ne(t, 2)}], expected [{ne0}, {ne1}, {ne2}]");
    }

    static void Norms(float[] src, int dim, int n, float[] dst, int at)
    {
        for (int i = 0; i < n; i++)
        {
            double s = 0;
            for (int j = 0; j < dim; j++) { double v = src[i * dim + j]; s += v * v; }
            dst[at + i] = (float)Math.Sqrt(s);
        }
    }

    void Store(IntPtr t, Kind k, int il)
    {
        int type = LlamaLib.Type(t);
        int want = k == Kind.TopK ? LlamaLib.TypeI32 : LlamaLib.TypeF32;
        if (type != want) throw new InvalidOperationException($"{L.Name(t)} has ggml type {type}, expected {want}");
        long count = LlamaLib.Ne(t, 0) * LlamaLib.Ne(t, 1) * LlamaLib.Ne(t, 2);
        if (_tmp.Length < count) _tmp = new float[count];
        fixed (float* tp = _tmp) L.Read4(t, tp);
        int n = NTok, e = D.NEmbd;
        switch (k)
        {
            case Kind.X:
                Expect(t, e, n, 1);
                for (int i = 0; i < n * e; i++) D.X[il][(long)Base * e + i] = (Half)_tmp[i];
                break;
            case Kind.Probs:
                Expect(t, D.NExpert, n, 1);
                Array.Copy(_tmp, 0, D.P[il], (long)Base * D.NExpert, (long)n * D.NExpert);
                break;
            case Kind.TopK:
                Expect(t, D.NUsed, n, 1);
                MemoryMarshal.Cast<float, int>(_tmp.AsSpan(0, n * D.NUsed)).CopyTo(D.Ids[il].AsSpan(Base * D.NUsed));
                break;
            case Kind.Weights:
                Expect(t, D.NUsed, n, 1);
                Array.Copy(_tmp, 0, D.W[il], Base * D.NUsed, n * D.NUsed);
                break;
            case Kind.Down:
            {
                Expect(t, e, D.NUsed, n);
                int m = Math.Min(n, D.NVal - Base);
                Array.Copy(_tmp, 0, D.ValDown[il], (long)Base * D.NUsed * e, (long)m * D.NUsed * e);
                break;
            }
            case Kind.MoeOut:
            {
                Expect(t, e, n, 1);
                Norms(_tmp, e, n, D.MNorm[il], Base);
                int m = Math.Min(n, D.NVal - Base);
                if (m > 0) Array.Copy(_tmp, 0, D.ValMoe[il], (long)Base * e, (long)m * e);
                break;
            }
            case Kind.FfnOut:
                Expect(t, e, n, 1);
                Norms(_tmp, e, n, D.FNorm[il], Base);
                break;
            case Kind.LOut:
                Expect(t, e, n, 1);
                Norms(_tmp, e, n, D.HNorm[il], Base);
                break;
        }
        Seen[il, (int)k]++;
    }
}

/// <summary>Reference next-token distributions, kept as top-K logits plus log-sum-exp.</summary>
sealed class RefLogits
{
    public int N, K;
    public float[] Lse, Next, Lg;
    public int[] Top1, Ids;

    public RefLogits(int n, int k)
    {
        N = n; K = k;
        Lse = new float[n]; Next = new float[n]; Top1 = new int[n];
        Ids = new int[n * k]; Lg = new float[n * k];
    }

    public static unsafe (float lse, int top1) Summarize(float* lg, int nVocab, int k, int[] ids, float[] vals, int at)
    {
        float max = float.NegativeInfinity;
        int arg = 0;
        for (int v = 0; v < nVocab; v++) if (lg[v] > max) { max = lg[v]; arg = v; }
        double s = 0;
        for (int v = 0; v < nVocab; v++) s += Math.Exp(lg[v] - max);
        float lse = max + (float)Math.Log(s);
        if (ids != null)
        {
            // keep the k largest logits, sorted descending
            var bi = new int[k];
            var bv = new float[k];
            int filled = 0;
            for (int v = 0; v < nVocab; v++)
            {
                float x = lg[v];
                if (filled == k && x <= bv[k - 1]) continue;
                int p = filled < k ? filled++ : k - 1;
                while (p > 0 && bv[p - 1] < x) { bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; p--; }
                bv[p] = x; bi[p] = v;
            }
            Array.Copy(bi, 0, ids, at, k);
            Array.Copy(bv, 0, vals, at, k);
        }
        return (lse, arg);
    }

    public void Save(string path)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs);
        bw.Write(N); bw.Write(K);
        fs.Write(MemoryMarshal.AsBytes(Lse.AsSpan())); fs.Write(MemoryMarshal.AsBytes(Next.AsSpan()));
        fs.Write(MemoryMarshal.AsBytes(Top1.AsSpan())); fs.Write(MemoryMarshal.AsBytes(Ids.AsSpan()));
        fs.Write(MemoryMarshal.AsBytes(Lg.AsSpan()));
    }

    public static RefLogits Load(string path)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs);
        var r = new RefLogits(br.ReadInt32(), br.ReadInt32());
        fs.ReadExactly(MemoryMarshal.AsBytes(r.Lse.AsSpan())); fs.ReadExactly(MemoryMarshal.AsBytes(r.Next.AsSpan()));
        fs.ReadExactly(MemoryMarshal.AsBytes(r.Top1.AsSpan())); fs.ReadExactly(MemoryMarshal.AsBytes(r.Ids.AsSpan()));
        fs.ReadExactly(MemoryMarshal.AsBytes(r.Lg.AsSpan()));
        return r;
    }
}

// ---------------- results ----------------

sealed class MoeLayerStats
{
    public int Layer { get; set; }
    public bool FullAttention { get; set; }
    public string Q4Types { get; set; }
    public string CoarseTypes { get; set; }
    public double[] GateMassTopR { get; set; }        // mean share of the gate weight in the top r experts, r = 1..4
    public double GateMassTop2Median { get; set; }
    public double GateMassTop2P10 { get; set; }
    public double ExpertRelErr { get; set; }         // mean ||E_Q4(x) - E_coarse(x)|| / ||E_Q4(x)|| over selected experts
    public double ExpertRelErrTop2 { get; set; }
    public double ExpertRelErrRest { get; set; }
    public double CoarseRelErr { get; set; }         // mean ||routed error|| / ||routed output|| with no correction
    public double[] RelErrAfterTopR { get; set; }    // same after correcting the top r experts, r = 1..4
    public double[] ErrEnergyCapturedTopR { get; set; }  // 1 - sum ||remaining error||^2 / sum ||error||^2
    public double ErrEnergyCapturedTop2IfUniform { get; set; } // what top 2 would capture if every expert's error had the same size
    public double CorrToExpertOutput { get; set; }   // mean ||top-2 correction|| / ||routed output||
    public double CorrToResidual { get; set; }       // mean ||top-2 correction|| / ||residual stream after the layer||
    public double CoarseErrToResidual { get; set; }  // mean ||uncorrected error|| / ||residual stream||
    public double RoutedToResidual { get; set; }     // mean ||routed output|| / ||residual stream||
    public double ValidationExpertRelErr { get; set; }  // this tool's Q4 expert outputs vs llama.cpp's own
    public double ValidationRoutedRelErr { get; set; }
    public double RoutedNormRatio { get; set; }      // this tool's ||routed output|| / llama.cpp's, all tokens
}

sealed class MoeDocStats
{
    public string Name { get; set; }
    public int Tokens { get; set; }
    public double GateMassTop2 { get; set; }
    public double ErrEnergyCapturedTop2 { get; set; }
    public double CoarseRelErr { get; set; }
    public double RelErrAfterTop2 { get; set; }
}

sealed class MoeKlDoc
{
    public string Name { get; set; }
    public int Positions { get; set; }
    public double MeanKl { get; set; }
    public double Top1Agreement { get; set; }
    public double PplRef { get; set; }
    public double PplCoarse { get; set; }
}

sealed class MoeKl
{
    public string CoarseModel { get; set; }
    public int Positions { get; set; }
    public int TopK { get; set; }
    public double MeanKl { get; set; }
    public double MedianKl { get; set; }
    public double P99Kl { get; set; }
    public double Top1Agreement { get; set; }
    public double PplRef { get; set; }
    public double PplCoarse { get; set; }
    public double Seconds { get; set; }
    public List<MoeKlDoc> Docs { get; set; } = new();
}

sealed class MoeResults
{
    public string Timestamp { get; set; }
    public string Model { get; set; }
    public string CoarseModel { get; set; }
    public string Engine { get; set; }
    public int NLayer { get; set; }
    public int NExpert { get; set; }
    public int NUsed { get; set; }
    public int NTokens { get; set; }
    public int R { get; set; } = 2;
    public double CaptureSeconds { get; set; }
    public double AnalyzeSeconds { get; set; }
    public double PrefillTokPerSec { get; set; }
    public List<CapDoc> Docs { get; set; } = new();
    public List<MoeLayerStats> Layers { get; set; } = new();
    public List<MoeDocStats> DocStats { get; set; } = new();
    public MoeLayerStats Mean { get; set; }
    public double[] PooledErrEnergyCapturedTopR { get; set; }
    public MoeKl Kl { get; set; }
}

static unsafe class MoeProbe
{
    public static readonly JsonSerializerOptions Json = new()
    {
        WriteIndented = true, IncludeFields = true, PropertyNameCaseInsensitive = true,
        NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    static string Hms(double s) => s < 90 ? $"{s:F0} s" : $"{s / 60:F1} min";

    // ---------------- capture ----------------

    public static int Capture(MoeOptions o, Action<string> log)
    {
        if (o.Model == null) throw new ArgumentException("--model is required");
        if (o.Corpus.Count == 0) throw new ArgumentException("--corpus needs at least one text file");
        Directory.CreateDirectory(o.Out);
        Directory.CreateDirectory(o.Work);
        var L = LlamaLib.Load(o.Engine);
        using var llog = new StreamWriter(Path.Combine(o.Out, "moe-capture-llama.log")) { AutoFlush = true };
        L.Init(llog);
        var devs = L.LoadBackends(cpuOnly: true);
        log("llama.cpp engine: " + L.Dir);
        log("devices: " + string.Join("; ", devs));

        using var gg = GgufFile.Open(o.Model);
        string arch = gg.Arch;
        int nExpert = (int)gg.Num(arch + ".expert_count", 0), nUsed = (int)gg.Num(arch + ".expert_used_count", 0);
        int nFf = (int)gg.Num(arch + ".expert_feed_forward_length", 0);
        double wScale = gg.Num(arch + ".expert_weights_scale", 1.0);
        if (nExpert == 0 || nUsed == 0) throw new InvalidOperationException(o.Model + " is not a mixture-of-experts model");

        var sw = Stopwatch.StartNew();
        log($"loading {Path.GetFileName(o.Model)} on the CPU ...");
        IntPtr model = L.LoadModel(o.Model, cpuOnly: true);
        IntPtr vocab = L.Vocab(model);
        int nLayer = L.NLayer(model), nEmbd = L.NEmbd(model), nVocab = L.VocabSize(vocab);
        log($"  loaded in {Hms(sw.Elapsed.TotalSeconds)}: {nLayer} layers, n_embd {nEmbd}, {nExpert} experts (top {nUsed}), expert FFN {nFf}, vocab {nVocab}");

        int nCtx = Math.Max(o.MaxDocTokens, 64) + o.ChatTokens + 512;
        IntPtr ctx = L.NewContext(model, nCtx, o.Batch, o.Threads, withCallback: !o.LogitsOnly);
        IntPtr batch = L.NewBatch(ctx);
        var meta = new CaptureMeta
        {
            Model = o.Model, Engine = L.Dir, Devices = devs, NLayer = nLayer, NEmbd = nEmbd, NExpert = nExpert, NUsed = nUsed,
            NFf = nFf, NVocab = nVocab, TopK = o.TopK, Threads = o.Threads, ExpertWeightsScale = wScale,
            Timestamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"),
        };

        // Documents: plain text is tokenized; a chat prompt is answered greedily by the reference model first.
        foreach (string file in o.Corpus)
        {
            string name = Path.GetFileNameWithoutExtension(file);
            string text = File.ReadAllText(file);
            int[] toks;
            if (name.StartsWith("chat", StringComparison.OrdinalIgnoreCase))
            {
                string prompt = "<|im_start|>user\n" + text.Trim() + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
                var gsw = Stopwatch.StartNew();
                toks = Generate(L, ctx, batch, vocab, nVocab, L.Tokenize(vocab, prompt, parseSpecial: true), o.ChatTokens, out string answer, out int generated);
                meta.GenerateTokPerSec = generated / gsw.Elapsed.TotalSeconds;
                meta.ChatText = answer;
                File.WriteAllText(Path.Combine(o.Out, name + "-generated.txt"), answer);
                log($"  {name}: generated {generated} tokens at {meta.GenerateTokPerSec:F1} tokens/s");
            }
            else toks = L.Tokenize(vocab, text, parseSpecial: false);
            if (toks.Length > o.MaxDocTokens) toks = toks[..o.MaxDocTokens];
            meta.Docs.Add(new CapDoc { Name = name, Source = Path.GetFullPath(file), Tokens = toks });
        }
        int nTok = meta.Docs.Sum(d => d.Tokens.Length);
        int nVal = o.LogitsOnly ? 0 : Math.Min(o.Validate, meta.Docs[0].Tokens.Length);
        meta.NTokens = nTok;
        meta.NValidate = nVal;
        log($"corpus: {nTok} tokens in {meta.Docs.Count} documents ({string.Join(", ", meta.Docs.Select(d => $"{d.Name} {d.Tokens.Length}"))})");

        // --logits-only: the reference logits alone, for documents too long to capture layer by layer. With --score-at only
        // those windows get logits; the rest of each document runs as a prompt, in batches that end at the window edges.
        bool Scored(int p) => !o.LogitsOnly || o.ScoreAt.Count == 0 || o.ScoreAt.Any(a => p >= a && p < a + o.ScoreLen);
        int NextEdge(int p, int len)
        {
            int e = len;
            foreach (int a in o.ScoreAt)
                foreach (int x in new[] { a, a + o.ScoreLen })
                    if (x > p && x < e) e = x;
            return e;
        }
        var data = o.LogitsOnly ? null : new CaptureData(nLayer, nEmbd, nExpert, nUsed, nTok, nVal);
        var sink = data == null ? null : new CaptureSink(L, data);
        var refl = new RefLogits(nTok, o.TopK);
        Array.Fill(refl.Lse, float.NaN);
        Array.Fill(refl.Next, float.NaN);
        Array.Fill(refl.Top1, -1);
        LlamaLib.EvalHandler = sink == null ? null : sink.Handle;
        var psw = Stopwatch.StartNew();
        int g0 = 0, nScored = 0;
        var ptrs = new IntPtr[o.Batch];
        foreach (var d in meta.Docs)
        {
            L.ClearMemory(ctx);
            d.Start = g0;
            int len = d.Tokens.Length;
            for (int s = 0; s < len; )
            {
                bool want = Scored(s);
                int n = Math.Min(o.Batch, len - s);
                if (o.LogitsOnly && o.ScoreAt.Count > 0) n = Math.Min(n, NextEdge(s, len) - s);
                if (sink != null)
                {
                    Array.Clear(sink.Seen);
                    sink.Base = g0 + s;
                    sink.NTok = n;
                    sink.On = true;
                }
                var bsw = Stopwatch.StartNew();
                L.Decode(ctx, batch, d.Tokens.AsSpan(s, n), s, allLogits: want);
                if (sink != null)
                {
                    sink.On = false;
                    CheckSeen(sink, nLayer, nVal > sink.Base);
                }
                if (want)
                {
                    for (int i = 0; i < n; i++) ptrs[i] = (IntPtr)L.Logits(ctx, i);
                    int gs = g0 + s, ds = s;
                    var toks = d.Tokens;
                    Parallel.For(0, n, i =>
                    {
                        float* lg = (float*)ptrs[i];
                        var (lse, top1) = RefLogits.Summarize(lg, nVocab, refl.K, refl.Ids, refl.Lg, (gs + i) * refl.K);
                        refl.Lse[gs + i] = lse;
                        refl.Top1[gs + i] = top1;
                        refl.Next[gs + i] = ds + i + 1 < toks.Length ? lg[toks[ds + i + 1]] : float.NaN;
                    });
                    nScored += n;
                }
                log($"  {d.Name}: tokens {s}-{s + n - 1} in {bsw.Elapsed.TotalSeconds:F1} s{(want ? "" : " (prompt, no logits)")}");
                s += n;
            }
            g0 += len;
        }
        LlamaLib.EvalHandler = null;
        meta.PrefillTokPerSec = nTok / psw.Elapsed.TotalSeconds;
        meta.HaveTopK = true;
        meta.HaveWeights = data != null;
        log(data != null
            ? $"captured {nTok} tokens x {nLayer} layers in {Hms(psw.Elapsed.TotalSeconds)} ({meta.PrefillTokPerSec:F1} tokens/s with the callback)"
            : $"reference logits for {nScored} of {nTok} positions in {Hms(psw.Elapsed.TotalSeconds)} ({meta.PrefillTokPerSec:F1} tokens/s)");

        L.FreeBatch(batch);
        L.FreeContext(ctx);
        L.FreeModel(model);

        data?.Save(Path.Combine(o.Work, "capture.bin"));
        refl.Save(Path.Combine(o.Work, "ref-logits.bin"));
        File.WriteAllText(Path.Combine(o.Work, "capture.json"), JsonSerializer.Serialize(meta, Json));
        log("wrote the capture to " + o.Work);
        return 0;
    }

    static void CheckSeen(CaptureSink sink, int nLayer, bool wantDown)
    {
        var missing = new List<string>();
        for (int l = 0; l < nLayer; l++)
            for (int k = 0; k < (int)CaptureSink.Kind.Count; k++)
            {
                if (k == (int)CaptureSink.Kind.Down && !wantDown) continue;
                if (sink.Seen[l, k] != 1) missing.Add($"{(CaptureSink.Kind)k}-{l} seen {sink.Seen[l, k]}x");
            }
        if (missing.Count > 0)
            throw new InvalidOperationException("graph tensors not captured as expected: " + string.Join(", ", missing.Take(12))
                + "\nlayer-0 tensors in the graph: " + string.Join(", ", sink.Layer0Names.OrderBy(x => x)));
    }

    static int[] Generate(LlamaLib L, IntPtr ctx, IntPtr batch, IntPtr vocab, int nVocab, int[] prompt, int maxNew, out string answer, out int generated)
    {
        LlamaLib.EvalHandler = null;
        L.ClearMemory(ctx);
        var toks = new List<int>(prompt);
        var sb = new StringBuilder();
        L.Decode(ctx, batch, prompt, 0, allLogits: false);
        generated = 0;
        for (int i = 0; i < maxNew; i++)
        {
            float* lg = L.Logits(ctx, -1);
            int next = 0;
            float best = float.NegativeInfinity;
            for (int v = 0; v < nVocab; v++) if (lg[v] > best) { best = lg[v]; next = v; }
            if (L.IsEog(vocab, next)) break;
            toks.Add(next);
            sb.Append(L.Piece(vocab, next));
            generated++;
            L.Decode(ctx, batch, new[] { next }, toks.Count - 1, allLogits: false);
        }
        answer = sb.ToString();
        return toks.ToArray();
    }

    // ---------------- analyze ----------------

    /// <summary>Per-worker buffers: one expert's dequantized matrices and its token batch.</summary>
    internal sealed class Scratch
    {
        public readonly float[] Wg, Wu, Wd;
        public float[] Xs = Array.Empty<float>(), G = Array.Empty<float>(), U = Array.Empty<float>(), Yq = Array.Empty<float>(), Yc = Array.Empty<float>();

        public Scratch(int nE, int nF)
        {
            Wg = new float[(long)nF * nE]; Wu = new float[(long)nF * nE]; Wd = new float[(long)nE * nF];
        }

        public void Ensure(int n, int nE, int nF)
        {
            if (Xs.Length >= (long)n * nE) return;
            long cap = (n + 63) / 64 * 64;
            Xs = new float[cap * nE]; Yq = new float[cap * nE]; Yc = new float[cap * nE];
            G = new float[cap * nF]; U = new float[cap * nF];
        }
    }

    sealed class Acc
    {
        public double[] Mass = new double[4];
        public double RelErr, RelErrTop2, RelErrRest;
        public long NSlots, NTop2, NRest;
        public double CoarseRel, CorrToOut, CorrToRes, ErrToRes, OutToRes, NormRatio;
        public double[] AfterRel = new double[4];
        public double ErrSq;
        public double[] RestSq = new double[4];
        public double UniformCapture;
        public double ValExpert, ValRouted;
        public long NVal, NValSlots;
        public long N;

        public void Add(Acc a)
        {
            for (int r = 0; r < 4; r++) { Mass[r] += a.Mass[r]; AfterRel[r] += a.AfterRel[r]; RestSq[r] += a.RestSq[r]; }
            RelErr += a.RelErr; RelErrTop2 += a.RelErrTop2; RelErrRest += a.RelErrRest;
            NSlots += a.NSlots; NTop2 += a.NTop2; NRest += a.NRest;
            CoarseRel += a.CoarseRel; CorrToOut += a.CorrToOut; CorrToRes += a.CorrToRes; ErrToRes += a.ErrToRes;
            OutToRes += a.OutToRes; NormRatio += a.NormRatio; ErrSq += a.ErrSq; UniformCapture += a.UniformCapture;
            ValExpert += a.ValExpert; ValRouted += a.ValRouted; NVal += a.NVal; NValSlots += a.NValSlots; N += a.N;
        }
    }

    public static int Analyze(MoeOptions o, Action<string> log)
    {
        if (o.Model == null || o.Coarse == null) throw new ArgumentException("--model and --coarse are required");
        if (!Fma.IsSupported) throw new PlatformNotSupportedException("the analysis kernel needs AVX2 and FMA");
        var sw = Stopwatch.StartNew();
        var meta = JsonSerializer.Deserialize<CaptureMeta>(File.ReadAllText(Path.Combine(o.Work, "capture.json")), Json);
        var cap = CaptureData.Load(Path.Combine(o.Work, "capture.bin"));
        log($"capture: {cap.NTok} tokens, {cap.NLayer} layers, {cap.NExpert} experts, top {cap.NUsed}");
        var L = LlamaLib.Load(o.Engine ?? meta.Engine);
        L.Init(TextWriter.Null);
        using var q4 = GgufFile.Open(o.Model);
        using var cg = GgufFile.Open(o.Coarse);
        int nE = cap.NEmbd, nU = cap.NUsed, nX = cap.NExpert, nT = cap.NTok;
        int nF = meta.NFf;
        float scale = meta.ExpertWeightsScale is 0 or 1 ? 1f : (float)meta.ExpertWeightsScale;

        var docOf = new int[nT];
        for (int di = 0; di < meta.Docs.Count; di++)
            for (int i = 0; i < meta.Docs[di].Tokens.Length; i++) docOf[meta.Docs[di].Start + i] = di;
        var docAcc = meta.Docs.Select(_ => new Acc()).ToArray();

        var res = new MoeResults
        {
            Timestamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"), Model = Path.GetFileName(o.Model), CoarseModel = Path.GetFileName(o.Coarse),
            Engine = L.Dir, NLayer = cap.NLayer, NExpert = nX, NUsed = nU, NTokens = nT, Docs = meta.Docs, PrefillTokPerSec = meta.PrefillTokPerSec,
        };
        foreach (var d in res.Docs) d.Tokens = null;  // keep the JSON small

        var Q = new float[(long)nT * nU * nE];  // Q4 output of each selected expert
        var E = new float[(long)nT * nU * nE];  // Q4 minus coarse output
        var pool = new System.Collections.Concurrent.ConcurrentBag<Scratch>();
        var pooledRest = new double[4];
        double pooledErr = 0;
        static string[] ExpertNames(int layer) => new[] { $"blk.{layer}.ffn_gate_exps.weight", $"blk.{layer}.ffn_up_exps.weight", $"blk.{layer}.ffn_down_exps.weight" };
        // Each layer's expert tensors are read sequentially into a pinned buffer while the previous layer computes.
        // Mapping the whole files instead lets ~30 GB of weight pages pile up in the working set and starve the machine.
        var files = new[] { q4, cg };
        var streams = files.Select(f => new FileStream(f.Path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20, FileOptions.SequentialScan)).ToArray();
        var cur = new LayerBlob();
        var nxt = new LayerBlob();
        ReadLayer(L, files, streams, ExpertNames(0), cur);
        for (int l = 0; l < cap.NLayer; l++)
        {
            var lsw = Stopwatch.StartNew();
            int nl = l + 1;
            var into = nxt;
            var next = nl < cap.NLayer ? Task.Run(() => ReadLayer(L, files, streams, ExpertNames(nl), into)) : Task.CompletedTask;
            var blob = cur;
            var tq = blob.T[..3];
            var tc = blob.T[3..];
            for (int m = 0; m < 3; m++)
            {
                long[] want = m < 2 ? new long[] { nE, nF, nX } : new long[] { nF, nE, nX };
                foreach (var t in new[] { tq[m], tc[m] })
                    if (t.Ne[0] != want[0] || t.Ne[1] != want[1] || t.Ne[2] != want[2])
                        throw new InvalidDataException($"{t.Name}: shape [{t.Ne[0]}, {t.Ne[1]}, {t.Ne[2]}], expected [{want[0]}, {want[1]}, {want[2]}]");
            }

            // Selected experts and gates: from the captured top-k, sorted by gate weight (largest first).
            var ids = cap.Ids[l];
            var w = cap.W[l];
            var lists = new List<int>[nX];
            for (int s = 0; s < nT * nU; s++)
            {
                int e = ids[s];
                if ((uint)e >= (uint)nX) throw new InvalidDataException($"layer {l}: expert id {e} out of range");
                (lists[e] ??= new List<int>()).Add(s);
            }

            int li = l;
            Parallel.For(0, nX, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
                () => pool.TryTake(out var s) ? s : new Scratch(nE, nF),
                (e, _, sc) =>
                {
                    var list = lists[e];
                    if (list == null) return sc;
                    int n = list.Count;
                    sc.Ensure(n, nE, nF);
                    var X = cap.X[li];
                    var xs = sc.Xs;
                    for (int i = 0; i < n; i++)
                    {
                        long t = list[i] / nU;
                        for (int j = 0; j < nE; j++) xs[(long)i * nE + j] = (float)X[t * nE + j];
                    }
                    fixed (float* pxs = xs, pg = sc.G, pu = sc.U, pyq = sc.Yq, pyc = sc.Yc, pwg = sc.Wg, pwu = sc.Wu, pwd = sc.Wd)
                    {
                        Dequant(L, blob, 0, e, pwg); Dequant(L, blob, 1, e, pwu); Dequant(L, blob, 2, e, pwd);
                        Expert(pwg, pwu, pwd, nE, nF, pxs, n, pg, pu, pyq);
                        Dequant(L, blob, 3, e, pwg); Dequant(L, blob, 4, e, pwu); Dequant(L, blob, 5, e, pwd);
                        Expert(pwg, pwu, pwd, nE, nF, pxs, n, pg, pu, pyc);
                    }
                    var yq = sc.Yq;
                    var yc = sc.Yc;
                    for (int i = 0; i < n; i++)
                    {
                        long dst = (long)list[i] * nE, src = (long)i * nE;
                        for (int j = 0; j < nE; j++)
                        {
                            Q[dst + j] = yq[src + j];
                            E[dst + j] = yq[src + j] - yc[src + j];
                        }
                    }
                    return sc;
                },
                sc => pool.Add(sc));

            // Per-token aggregates.
            var acc = new Acc();
            var m2 = new double[nT];
            var lockObj = new object();
            Parallel.For(0, nT, () => (a: new Acc(), d: meta.Docs.Select(_ => new Acc()).ToArray(), y: new double[nE], dl: new double[nE], corr: new double[nE]),
                (t, _, st) =>
                {
                    var (a, dacc, y, dl, corr) = st;
                    var order = new int[nU];
                    var wt = new double[nU];
                    double wsum = 0;
                    for (int k = 0; k < nU; k++) { wt[k] = w[t * nU + k]; wsum += wt[k]; order[k] = k; }
                    Array.Sort(order, (p, q) => wt[q].CompareTo(wt[p]));
                    Array.Clear(y); Array.Clear(dl);
                    for (int k = 0; k < nU; k++)
                    {
                        long b = ((long)t * nU + k) * nE;
                        double gk = wt[k] * scale;
                        double qn = 0, en = 0;
                        for (int j = 0; j < nE; j++)
                        {
                            double qv = Q[b + j], ev = E[b + j];
                            y[j] += gk * qv; dl[j] += gk * ev;
                            qn += qv * qv; en += ev * ev;
                        }
                        double rel = Math.Sqrt(en / Math.Max(qn, 1e-30));
                        a.RelErr += rel; a.NSlots++;
                        bool top2 = k == order[0] || k == order[1];
                        if (top2) { a.RelErrTop2 += rel; a.NTop2++; } else { a.RelErrRest += rel; a.NRest++; }
                    }
                    double yn = Norm(y), dn = Norm(dl), dsq = dn * dn;
                    double h = Math.Max(cap.HNorm[li][t], 1e-30f);
                    a.CoarseRel += dn / yn; a.ErrToRes += dn / h; a.OutToRes += yn / h; a.ErrSq += dsq;
                    a.NormRatio += yn / Math.Max(cap.MNorm[li][t], 1e-30f);
                    // Correct the top r experts one at a time.
                    Array.Clear(corr);
                    double mass = 0, w2top = 0, w2all = 0;
                    for (int k = 0; k < nU; k++) w2all += wt[k] * wt[k];
                    for (int r = 0; r < 4; r++)
                    {
                        int k = order[r];
                        long b = ((long)t * nU + k) * nE;
                        double gk = wt[k] * scale;
                        for (int j = 0; j < nE; j++) corr[j] += gk * E[b + j];
                        mass += wt[k] / wsum;
                        a.Mass[r] += mass;
                        double rest = 0;
                        for (int j = 0; j < nE; j++) { double v = dl[j] - corr[j]; rest += v * v; }
                        a.RestSq[r] += rest;
                        a.AfterRel[r] += Math.Sqrt(rest) / yn;
                        if (r == 1)
                        {
                            double cn = Norm(corr);
                            a.CorrToOut += cn / yn; a.CorrToRes += cn / h;
                            w2top = wt[order[0]] * wt[order[0]] + wt[order[1]] * wt[order[1]];
                            m2[t] = mass;
                            var da = dacc[docOf[t]];
                            da.Mass[1] += mass; da.ErrSq += dsq; da.RestSq[1] += rest; da.CoarseRel += dn / yn; da.AfterRel[1] += Math.Sqrt(rest) / yn; da.N++;
                        }
                    }
                    a.UniformCapture += w2top / w2all;
                    // Validation against llama.cpp's own outputs for the first tokens.
                    if (t < cap.NVal)
                    {
                        for (int k = 0; k < nU; k++)
                        {
                            long b = ((long)t * nU + k) * nE;
                            double diff = 0, refn = 0;
                            for (int j = 0; j < nE; j++) { double v = cap.ValDown[li][b + j]; double dd = Q[b + j] - v; diff += dd * dd; refn += v * v; }
                            a.ValExpert += Math.Sqrt(diff / Math.Max(refn, 1e-30)); a.NValSlots++;
                        }
                        double rd = 0, rn = 0;
                        for (int j = 0; j < nE; j++) { double v = cap.ValMoe[li][(long)t * nE + j]; double dd = y[j] - v; rd += dd * dd; rn += v * v; }
                        a.ValRouted += Math.Sqrt(rd / Math.Max(rn, 1e-30)); a.NVal++;
                    }
                    a.N++;
                    return st;
                },
                st =>
                {
                    lock (lockObj)
                    {
                        acc.Add(st.a);
                        for (int di = 0; di < docAcc.Length; di++) docAcc[di].Add(st.d[di]);
                    }
                });

            var sorted = (double[])m2.Clone();
            Array.Sort(sorted);
            var ls = new MoeLayerStats
            {
                Layer = l,
                FullAttention = q4.Tensors.ContainsKey($"blk.{l}.attn_q.weight"),
                Q4Types = string.Join("/", tq.Select(t => L.TypeName(t.Type))),
                CoarseTypes = string.Join("/", tc.Select(t => L.TypeName(t.Type))),
                GateMassTopR = acc.Mass.Select(x => x / acc.N).ToArray(),
                GateMassTop2Median = sorted[sorted.Length / 2],
                GateMassTop2P10 = sorted[(int)(0.10 * (sorted.Length - 1))],
                ExpertRelErr = acc.RelErr / acc.NSlots,
                ExpertRelErrTop2 = acc.RelErrTop2 / acc.NTop2,
                ExpertRelErrRest = acc.RelErrRest / Math.Max(acc.NRest, 1),
                CoarseRelErr = acc.CoarseRel / acc.N,
                RelErrAfterTopR = acc.AfterRel.Select(x => x / acc.N).ToArray(),
                ErrEnergyCapturedTopR = acc.RestSq.Select(x => 1 - x / acc.ErrSq).ToArray(),
                ErrEnergyCapturedTop2IfUniform = acc.UniformCapture / acc.N,
                CorrToExpertOutput = acc.CorrToOut / acc.N,
                CorrToResidual = acc.CorrToRes / acc.N,
                CoarseErrToResidual = acc.ErrToRes / acc.N,
                RoutedToResidual = acc.OutToRes / acc.N,
                ValidationExpertRelErr = acc.NValSlots > 0 ? acc.ValExpert / acc.NValSlots : double.NaN,
                ValidationRoutedRelErr = acc.NVal > 0 ? acc.ValRouted / acc.NVal : double.NaN,
                RoutedNormRatio = acc.NormRatio / acc.N,
            };
            res.Layers.Add(ls);
            for (int r = 0; r < 4; r++) pooledRest[r] += acc.RestSq[r];
            pooledErr += acc.ErrSq;
            next.Wait();
            (cur, nxt) = (nxt, cur);
            log($"  layer {l,2} ({(ls.FullAttention ? "full attn" : "linear attn")}, {ls.Q4Types} vs {ls.CoarseTypes}): top-2 gate mass {ls.GateMassTopR[1]:P1}, " +
                $"expert error {ls.ExpertRelErr:P1}, top-2 correction removes {ls.ErrEnergyCapturedTopR[1]:P1} of the error energy, " +
                $"correction {ls.CorrToExpertOutput:P1} of the routed output; check vs llama.cpp {ls.ValidationExpertRelErr:P2} ({lsw.Elapsed.TotalSeconds:F1} s)");
        }
        foreach (var s in streams) s.Dispose();
        res.PooledErrEnergyCapturedTopR = pooledRest.Select(x => 1 - x / pooledErr).ToArray();
        res.Mean = MeanOf(res.Layers);
        for (int di = 0; di < meta.Docs.Count; di++)
        {
            var a = docAcc[di];
            res.DocStats.Add(new MoeDocStats
            {
                Name = meta.Docs[di].Name, Tokens = (int)(a.N / Math.Max(cap.NLayer, 1)),
                GateMassTop2 = a.Mass[1] / a.N, ErrEnergyCapturedTop2 = 1 - a.RestSq[1] / a.ErrSq,
                CoarseRelErr = a.CoarseRel / a.N, RelErrAfterTop2 = a.AfterRel[1] / a.N,
            });
        }
        res.AnalyzeSeconds = sw.Elapsed.TotalSeconds;

        string path = Path.Combine(o.Out, "moe-probe.json");
        var old = File.Exists(path) ? JsonSerializer.Deserialize<MoeResults>(File.ReadAllText(path), Json) : null;
        res.Kl = old?.Kl;
        File.WriteAllText(path, JsonSerializer.Serialize(res, Json));
        log($"analysis took {Hms(res.AnalyzeSeconds)}; wrote {path}");
        return 0;
    }

    static MoeLayerStats MeanOf(List<MoeLayerStats> ls)
    {
        double Avg(Func<MoeLayerStats, double> f) => ls.Average(f);
        double[] AvgArr(Func<MoeLayerStats, double[]> f) => Enumerable.Range(0, 4).Select(r => ls.Average(x => f(x)[r])).ToArray();
        return new MoeLayerStats
        {
            Layer = -1,
            GateMassTopR = AvgArr(x => x.GateMassTopR), GateMassTop2Median = Avg(x => x.GateMassTop2Median), GateMassTop2P10 = Avg(x => x.GateMassTop2P10),
            ExpertRelErr = Avg(x => x.ExpertRelErr), ExpertRelErrTop2 = Avg(x => x.ExpertRelErrTop2), ExpertRelErrRest = Avg(x => x.ExpertRelErrRest),
            CoarseRelErr = Avg(x => x.CoarseRelErr), RelErrAfterTopR = AvgArr(x => x.RelErrAfterTopR), ErrEnergyCapturedTopR = AvgArr(x => x.ErrEnergyCapturedTopR),
            ErrEnergyCapturedTop2IfUniform = Avg(x => x.ErrEnergyCapturedTop2IfUniform), CorrToExpertOutput = Avg(x => x.CorrToExpertOutput),
            CorrToResidual = Avg(x => x.CorrToResidual), CoarseErrToResidual = Avg(x => x.CoarseErrToResidual), RoutedToResidual = Avg(x => x.RoutedToResidual),
            ValidationExpertRelErr = Avg(x => x.ValidationExpertRelErr), ValidationRoutedRelErr = Avg(x => x.ValidationRoutedRelErr),
            RoutedNormRatio = Avg(x => x.RoutedNormRatio),
        };
    }

    static double Norm(double[] v)
    {
        double s = 0;
        foreach (double x in v) s += x * x;
        return Math.Sqrt(s);
    }

    /// <summary>One layer's gate, up and down expert tensors from the Q4 file (slots 0-2) and the coarse file (3-5).</summary>
    internal sealed class LayerBlob
    {
        public byte[] Buf = Array.Empty<byte>();
        public readonly long[] At = new long[6];
        public readonly GgufTensor[] T = new GgufTensor[6];
        public byte* Ptr => (byte*)Marshal.UnsafeAddrOfPinnedArrayElement(Buf, 0);
    }

    internal static long TensorBytes(LlamaLib L, GgufTensor t) => (long)L.RowSize(t.Type, t.Ne[0]) * t.Ne[1] * t.Ne[2] * t.Ne[3];

    static void ReadLayer(LlamaLib L, GgufFile[] files, FileStream[] streams, string[] names, LayerBlob b)
    {
        long total = 0;
        var sizes = new long[6];
        for (int f = 0; f < 2; f++)
            for (int m = 0; m < 3; m++)
            {
                int k = f * 3 + m;
                b.T[k] = files[f].Tensor(names[m]);
                sizes[k] = TensorBytes(L, b.T[k]);
                b.At[k] = total;
                total += (sizes[k] + 63) & ~63L;
            }
        if (b.Buf.Length < total) b.Buf = GC.AllocateUninitializedArray<byte>(checked((int)total), pinned: true);
        for (int k = 0; k < 6; k++)
        {
            var fs = streams[k / 3];
            fs.Position = b.T[k].Offset;
            fs.ReadExactly(b.Buf, (int)b.At[k], (int)sizes[k]);
        }
    }

    internal static void Dequant(LlamaLib L, LayerBlob b, int k, int expert, float* dst)
    {
        var t = b.T[k];
        long ne0 = t.Ne[0], ne1 = t.Ne[1];
        long expertBytes = (long)L.RowSize(t.Type, ne0) * ne1;
        byte* src = b.Ptr + b.At[k] + expert * expertBytes;
        var f = L.ToFloat(t.Type);
        if (f == null) Buffer.MemoryCopy(src, dst, ne0 * ne1 * 4, ne0 * ne1 * 4);
        else f(src, dst, ne0 * ne1);
    }

    /// <summary>SwiGLU expert: down( silu(gate x) * (up x) ) for n inputs.</summary>
    internal static void Expert(float* gate, float* up, float* down, int nE, int nF, float* xs, int n, float* g, float* u, float* y)
    {
        MatMul(gate, nF, nE, xs, n, g);
        MatMul(up, nF, nE, xs, n, u);
        for (long i = 0; i < (long)n * nF; i++)
        {
            float a = g[i];
            g[i] = a / (1f + MathF.Exp(-a)) * u[i];
        }
        MatMul(down, nE, nF, g, n, y);
    }

    /// <summary>
    /// y[t, j] = dot(w[j, :], x[t, :]) with w row-major [rows x cols]; cols must be a multiple of 8.
    /// Rows go in chunks small enough to stay in L2 while every block of 8 inputs passes over them, so each
    /// weight is read from DRAM once per call. Every dot product has its own accumulator in the same order,
    /// so the result does not depend on the blocking.
    /// </summary>
    static void MatMul(float* w, int rows, int cols, float* x, int n, float* y)
    {
        int chunk = Math.Max(8, (128 << 10) / (cols * 4));  // ~128 KB of weights per chunk
        for (int r0 = 0; r0 < rows; r0 += chunk)
        {
            int r1 = Math.Min(rows, r0 + chunk);
            int t = 0;
            for (; t + 8 <= n; t += 8)
            {
                float* x0 = x + (long)t * cols, x1 = x0 + cols, x2 = x1 + cols, x3 = x2 + cols;
                float* x4 = x3 + cols, x5 = x4 + cols, x6 = x5 + cols, x7 = x6 + cols;
                float* yb = y + (long)t * rows;
                for (int j = r0; j < r1; j++)
                {
                    float* wr = w + (long)j * cols;
                    var a0 = Vector256<float>.Zero;
                    var a1 = a0; var a2 = a0; var a3 = a0; var a4 = a0; var a5 = a0; var a6 = a0; var a7 = a0;
                    for (int i = 0; i < cols; i += 8)
                    {
                        var wv = Avx.LoadVector256(wr + i);
                        a0 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x0 + i), a0);
                        a1 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x1 + i), a1);
                        a2 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x2 + i), a2);
                        a3 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x3 + i), a3);
                        a4 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x4 + i), a4);
                        a5 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x5 + i), a5);
                        a6 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x6 + i), a6);
                        a7 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x7 + i), a7);
                    }
                    yb[j] = Vector256.Sum(a0); yb[rows + j] = Vector256.Sum(a1);
                    yb[2 * rows + j] = Vector256.Sum(a2); yb[3 * rows + j] = Vector256.Sum(a3);
                    yb[4 * rows + j] = Vector256.Sum(a4); yb[5 * rows + j] = Vector256.Sum(a5);
                    yb[6 * rows + j] = Vector256.Sum(a6); yb[7 * rows + j] = Vector256.Sum(a7);
                }
            }
            for (; t < n; t++)
            {
                float* x0 = x + (long)t * cols, y0 = y + (long)t * rows;
                for (int j = r0; j < r1; j++)
                {
                    float* wr = w + (long)j * cols;
                    var a0 = Vector256<float>.Zero;
                    for (int i = 0; i < cols; i += 8) a0 = Fma.MultiplyAdd(Avx.LoadVector256(wr + i), Avx.LoadVector256(x0 + i), a0);
                    y0[j] = Vector256.Sum(a0);
                }
            }
        }
    }

    // ---------------- kl ----------------

    public static int Kl(MoeOptions o, Action<string> log)
    {
        if (o.Coarse == null) throw new ArgumentException("--coarse is required");
        var meta = JsonSerializer.Deserialize<CaptureMeta>(File.ReadAllText(Path.Combine(o.Work, "capture.json")), Json);
        var refl = RefLogits.Load(Path.Combine(o.Work, "ref-logits.bin"));
        var L = LlamaLib.Load(o.Engine ?? meta.Engine);
        using var llog = new StreamWriter(Path.Combine(o.Out, "moe-kl-llama.log")) { AutoFlush = true };
        L.Init(llog);
        L.LoadBackends(cpuOnly: true);
        var sw = Stopwatch.StartNew();
        log($"loading {Path.GetFileName(o.Coarse)} on the CPU ...");
        IntPtr model = L.LoadModel(o.Coarse, cpuOnly: true);
        IntPtr vocab = L.Vocab(model);
        int nVocab = L.VocabSize(vocab);
        if (nVocab != meta.NVocab) throw new InvalidOperationException($"vocabulary differs: {nVocab} vs {meta.NVocab}");
        int maxDoc = meta.Docs.Max(d => d.Tokens.Length);
        IntPtr ctx = L.NewContext(model, maxDoc + 64, o.Batch, o.Threads, withCallback: false);
        IntPtr batch = L.NewBatch(ctx);

        int nT = meta.NTokens, K = refl.K;
        var kl = new double[nT];
        var agree = new bool[nT];
        var nllRef = new double[nT];
        var nllQ = new double[nT];
        var ptrs = new IntPtr[o.Batch];
        foreach (var d in meta.Docs)
        {
            L.ClearMemory(ctx);
            for (int s = 0; s < d.Tokens.Length; s += o.Batch)
            {
                int n = Math.Min(o.Batch, d.Tokens.Length - s);
                L.Decode(ctx, batch, d.Tokens.AsSpan(s, n), s, allLogits: true);
                for (int i = 0; i < n; i++) ptrs[i] = (IntPtr)L.Logits(ctx, i);
                int gs = d.Start + s, ds = s;
                var toks = d.Tokens;
                Parallel.For(0, n, i =>
                {
                    float* lg = (float*)ptrs[i];
                    int g = gs + i;
                    var (lse, top1) = RefLogits.Summarize(lg, nVocab, 0, null, null, 0);
                    double klv = 0, sp = 0, sq = 0;
                    for (int k = 0; k < K; k++)
                    {
                        double lp = refl.Lg[g * K + k] - refl.Lse[g];
                        double lq = lg[refl.Ids[g * K + k]] - lse;
                        double p = Math.Exp(lp);
                        klv += p * (lp - lq); sp += p; sq += Math.Exp(lq);
                    }
                    double pr = Math.Max(0, 1 - sp), qr = Math.Max(1e-30, 1 - sq);
                    if (pr > 1e-12) klv += pr * (Math.Log(pr) - Math.Log(qr));
                    kl[g] = klv;
                    agree[g] = top1 == refl.Top1[g];
                    if (ds + i + 1 < toks.Length)
                    {
                        nllRef[g] = refl.Lse[g] - refl.Next[g];
                        nllQ[g] = lse - lg[toks[ds + i + 1]];
                    }
                    else { nllRef[g] = double.NaN; nllQ[g] = double.NaN; }
                });
            }
            log($"  {d.Name}: mean KL {Enumerable.Range(d.Start, d.Tokens.Length).Average(g => kl[g]):F4}");
        }
        L.FreeBatch(batch);
        L.FreeContext(ctx);
        L.FreeModel(model);

        static double Ppl(IEnumerable<double> nll) { var v = nll.Where(x => !double.IsNaN(x)).ToArray(); return v.Length == 0 ? double.NaN : Math.Exp(v.Average()); }
        var sorted = (double[])kl.Clone();
        Array.Sort(sorted);
        var res = new MoeKl
        {
            CoarseModel = Path.GetFileName(o.Coarse), Positions = nT, TopK = K,
            MeanKl = kl.Average(), MedianKl = sorted[nT / 2], P99Kl = sorted[(int)(0.99 * (nT - 1))],
            Top1Agreement = agree.Count(x => x) / (double)nT,
            PplRef = Ppl(nllRef), PplCoarse = Ppl(nllQ), Seconds = sw.Elapsed.TotalSeconds,
        };
        foreach (var d in meta.Docs)
        {
            var r = Enumerable.Range(d.Start, d.Tokens.Length).ToArray();
            res.Docs.Add(new MoeKlDoc
            {
                Name = d.Name, Positions = r.Length, MeanKl = r.Average(g => kl[g]), Top1Agreement = r.Count(g => agree[g]) / (double)r.Length,
                PplRef = Ppl(r.Select(g => nllRef[g])), PplCoarse = Ppl(r.Select(g => nllQ[g])),
            });
        }
        log($"coarse vs reference over {nT} positions: mean KL {res.MeanKl:F4} (median {res.MedianKl:F4}, p99 {res.P99Kl:F3}), " +
            $"top-1 agreement {res.Top1Agreement:P1}, perplexity {res.PplRef:F3} -> {res.PplCoarse:F3}");

        string path = Path.Combine(o.Out, "moe-probe.json");
        var all = File.Exists(path) ? JsonSerializer.Deserialize<MoeResults>(File.ReadAllText(path), Json) : new MoeResults();
        all.Kl = res;
        File.WriteAllText(path, JsonSerializer.Serialize(all, Json));
        log("wrote " + path);
        return 0;
    }
}
