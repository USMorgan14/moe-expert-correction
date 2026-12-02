// Weeks 2-3 quality emulator for "defer the correction, not the expert".
//
//   moe-hybrid   Writes a GGUF that is the Q4_K_M model everywhere except the routed experts, which come from the
//                coarse file. That is the brief's coarse tier: the only difference from the reference is the experts.
//   moe-emulate  Runs the hybrid on the CPU through llama.cpp. An eval callback reads each MoE layer's expert input,
//                chosen experts, gates and llama.cpp's own coarse expert outputs, computes the Q4 outputs of the top-r
//                experts from the Q4_K_M file, and adds the correction L layers later:
//                  h[l+1] = h'[l] + sum_top8 g E_coarse(x[l]) + sum_{i in top-r of layer l-L} g_i (E_i^Q4 - E_i^coarse)(x[l-L])
//                Corrections still pending at the last layer are added there (one wait per token in a real system).
//                Every (r, L) is scored by KL divergence against the Q4_K_M reference logits from moe-capture.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace KillTests;

sealed class EmuResult
{
    public int R { get; set; }
    public int L { get; set; }
    public double MeanKl { get; set; }
    public double MedianKl { get; set; }
    public double P99Kl { get; set; }
    public double Top1Agreement { get; set; }
    public double PplCoarse { get; set; }
    public double Seconds { get; set; }
    public double CorrectionSeconds { get; set; }
    public double WeightWaitSeconds { get; set; }
    public int Ubatches { get; set; }
    public List<MoeKlDoc> Docs { get; set; } = new();
}

sealed class EmuResults
{
    public string Timestamp { get; set; }
    public string Model { get; set; }
    public string Q4Model { get; set; }
    public string Engine { get; set; }
    public int NTokens { get; set; }
    public int DocTokens { get; set; }
    public List<string> DocNames { get; set; } = new();
    public double PplRef { get; set; }
    public List<EmuResult> Results { get; set; } = new();
}

/// <summary>Eval-callback handler that adds lagged top-r corrections to each layer's routed MoE output.</summary>
sealed unsafe class EmuSink
{
    enum Kind { None, X, TopK, W, Down, Out }

    readonly LlamaLib L;
    readonly GgufFile Q4;
    readonly FileStream Q4s;
    readonly int NLayer, NE, NU, NF, NX;
    public int R, Lag;
    public int First;  // layers below this stay coarse (to match the prototype with --n-cpu-moe)
    public int Ubatches;
    public double CorrSeconds, WaitSeconds;
    int T;
    float[] X = Array.Empty<float>(), W = Array.Empty<float>(), D = Array.Empty<float>(), Q = Array.Empty<float>(), Tmp = Array.Empty<float>();
    int[] Ids = Array.Empty<int>();
    readonly float[][] Pending;
    readonly Stack<float[]> Free = new();
    readonly MoeProbe.LayerBlob[] Bufs = { new(), new() };
    readonly int[] BufLayer = { -1, -1 };
    readonly Task[] BufTask = { Task.CompletedTask, Task.CompletedTask };
    readonly System.Collections.Concurrent.ConcurrentBag<MoeProbe.Scratch> Pool = new();
    readonly int[] SeenX, SeenOut;

    public EmuSink(LlamaLib l, GgufFile q4, int nLayer, int nE, int nU, int nF, int nX)
    {
        L = l; Q4 = q4; NLayer = nLayer; NE = nE; NU = nU; NF = nF; NX = nX;
        Q4s = new FileStream(q4.Path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20, FileOptions.SequentialScan);
        Pending = new float[nLayer][];
        SeenX = new int[nLayer];
        SeenOut = new int[nLayer];
    }

    public void Begin(int r, int lag)
    {
        R = r; Lag = lag; Ubatches = 0; CorrSeconds = 0; WaitSeconds = 0;
        Array.Clear(SeenX); Array.Clear(SeenOut);
        for (int l = 0; l < NLayer; l++) Release(l);
        Prefetch(0);
    }

    /// <summary>Every layer must have been seen once per ubatch, and nothing may be left pending.</summary>
    public void Check()
    {
        for (int l = 0; l < NLayer; l++)
        {
            if (SeenX[l] != Ubatches || SeenOut[l] != Ubatches) throw new InvalidOperationException($"layer {l}: saw x {SeenX[l]}x and the routed output {SeenOut[l]}x in {Ubatches} ubatches");
            if (Pending[l] != null) throw new InvalidOperationException($"layer {l}: a correction was never applied");
        }
    }

    static string[] ExpertNames(int layer) => new[] { $"blk.{layer}.ffn_gate_exps.weight", $"blk.{layer}.ffn_up_exps.weight", $"blk.{layer}.ffn_down_exps.weight" };

    void Prefetch(int layer)
    {
        int b = layer % 2;
        if (BufLayer[b] == layer) return;
        BufTask[b].Wait();
        BufLayer[b] = layer;
        var blob = Bufs[b];
        BufTask[b] = Task.Run(() => ReadExperts(layer, blob));
    }

    void ReadExperts(int layer, MoeProbe.LayerBlob blob)
    {
        var names = ExpertNames(layer);
        long total = 0;
        var sizes = new long[3];
        for (int k = 0; k < 3; k++)
        {
            blob.T[k] = Q4.Tensor(names[k]);
            sizes[k] = MoeProbe.TensorBytes(L, blob.T[k]);
            blob.At[k] = total;
            total += (sizes[k] + 63) & ~63L;
        }
        if (blob.Buf.Length < total) blob.Buf = GC.AllocateUninitializedArray<byte>(checked((int)total), pinned: true);
        lock (Q4s)
            for (int k = 0; k < 3; k++)
            {
                Q4s.Position = blob.T[k].Offset;
                Q4s.ReadExactly(blob.Buf, (int)blob.At[k], (int)sizes[k]);
            }
    }

    MoeProbe.LayerBlob Weights(int layer)
    {
        Prefetch(layer);
        int b = layer % 2;
        var sw = Stopwatch.StartNew();
        BufTask[b].Wait();
        WaitSeconds += sw.Elapsed.TotalSeconds;
        Prefetch((layer + 1) % NLayer);  // the other buffer: next layer, or layer 0 of the next ubatch
        return Bufs[b];
    }

    float[] Rent(int n)
    {
        while (Free.Count > 0) { var f = Free.Pop(); if (f.Length >= n) return f; }
        return new float[n];
    }

    void Release(int layer)
    {
        if (Pending[layer] != null) { Free.Push(Pending[layer]); Pending[layer] = null; }
    }

    static Kind Classify(ReadOnlySpan<byte> n)
    {
        if (n.SequenceEqual("attn_post_norm"u8) || n.SequenceEqual("ffn_norm"u8)) return Kind.X;   // qwen35moe, qwen3moe
        if (n.SequenceEqual("ffn_moe_topk"u8)) return Kind.TopK;
        if (n.SequenceEqual("ffn_moe_weights_norm"u8)) return Kind.W;
        if (n.SequenceEqual("ffn_moe_down"u8)) return Kind.Down;
        if (n.SequenceEqual("ffn_moe_out"u8)) return Kind.Out;
        return Kind.None;
    }

    static void Ensure(ref float[] a, long n) { if (a.Length < n) a = new float[n]; }

    public bool Handle(IntPtr t, bool ask)
    {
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
        if (il >= NLayer) return !ask;
        Kind k = Classify(name[..dash]);
        if (k == Kind.None) return !ask;
        if (ask) return true;

        long ne1 = LlamaLib.Ne(t, 1);
        switch (k)
        {
            case Kind.X:
                if (il == 0)
                {
                    // A new ubatch: corrections never cross ubatches (each ends with the flush at the last layer).
                    Ubatches++;
                    T = (int)ne1;
                    for (int l = 0; l < NLayer; l++) Release(l);
                }
                if (ne1 != T || LlamaLib.Ne(t, 0) != NE) throw new InvalidOperationException($"{L.Name(t)}: unexpected shape");
                Ensure(ref X, (long)T * NE);
                fixed (float* p = X) L.Read4(t, p);
                SeenX[il]++;
                break;
            case Kind.TopK:
                if (Ids.Length < T * NU) Ids = new int[T * NU];
                fixed (int* p = Ids) L.Read4(t, p);
                break;
            case Kind.W:
                Ensure(ref W, (long)T * NU);
                fixed (float* p = W) L.Read4(t, p);
                break;
            case Kind.Down:
                if (LlamaLib.Ne(t, 0) != NE || ne1 != NU || LlamaLib.Ne(t, 2) != T) throw new InvalidOperationException($"{L.Name(t)}: unexpected shape");
                if (il < First) break;
                Ensure(ref D, (long)T * NU * NE);
                fixed (float* p = D) L.Read4(t, p);
                var sw = Stopwatch.StartNew();
                Pending[il] = Correction(il);
                CorrSeconds += sw.Elapsed.TotalSeconds;
                break;
            case Kind.Out:
                Apply(il, t);
                SeenOut[il]++;
                break;
        }
        return true;
    }

    /// <summary>sum over the top-R gates of g * (E_Q4(x) - E_coarse(x)), per token of the ubatch.</summary>
    float[] Correction(int il)
    {
        var blob = Weights(il);
        int nE = NE, nU = NU, nF = NF, r = R;
        var lists = new List<int>[NX];
        var chosen = new int[T * r];
        var order = new int[nU];
        for (int t = 0; t < T; t++)
        {
            for (int k = 0; k < nU; k++) order[k] = k;
            int tt = t;
            Array.Sort(order, (p, q) => W[tt * nU + q].CompareTo(W[tt * nU + p]));
            for (int j = 0; j < r; j++)
            {
                int s = t * nU + order[j];
                chosen[t * r + j] = s;
                int e = Ids[s];
                if ((uint)e >= (uint)NX) throw new InvalidDataException($"layer {il}: expert id {e} out of range");
                (lists[e] ??= new List<int>()).Add(s);
            }
        }
        Ensure(ref Q, (long)T * nU * nE);
        var x = X;
        var q = Q;
        var L_ = L;
        Parallel.For(0, NX, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
            () => Pool.TryTake(out var sc) ? sc : new MoeProbe.Scratch(nE, nF),
            (e, _, sc) =>
            {
                var list = lists[e];
                if (list == null) return sc;
                int n = list.Count;
                sc.Ensure(n, nE, nF);
                var xs = sc.Xs;
                for (int i = 0; i < n; i++) Array.Copy(x, (long)(list[i] / nU) * nE, xs, (long)i * nE, nE);
                fixed (float* pxs = xs, pg = sc.G, pu = sc.U, pyq = sc.Yq, pwg = sc.Wg, pwu = sc.Wu, pwd = sc.Wd)
                {
                    MoeProbe.Dequant(L_, blob, 0, e, pwg);
                    MoeProbe.Dequant(L_, blob, 1, e, pwu);
                    MoeProbe.Dequant(L_, blob, 2, e, pwd);
                    MoeProbe.Expert(pwg, pwu, pwd, nE, nF, pxs, n, pg, pu, pyq);
                }
                for (int i = 0; i < n; i++) Array.Copy(sc.Yq, (long)i * nE, q, (long)list[i] * nE, nE);
                return sc;
            },
            sc => Pool.Add(sc));
        var corr = Rent(T * nE);
        var w = W;
        var d = D;
        Parallel.For(0, T, t =>
        {
            long o = (long)t * nE;
            Array.Clear(corr, (int)o, nE);
            for (int j = 0; j < r; j++)
            {
                int s = chosen[t * r + j];
                float g = w[s];
                long b = (long)s * nE;
                for (int i = 0; i < nE; i++) corr[o + i] += g * (q[b + i] - d[b + i]);
            }
        });
        return corr;
    }

    /// <summary>Adds the corrections due at this layer to its routed output, in place.</summary>
    void Apply(int il, IntPtr t)
    {
        var due = new List<int>();
        int src = il - Lag;
        if (src >= 0 && Pending[src] != null) due.Add(src);
        if (il == NLayer - 1)
            for (int j = Math.Max(0, src + 1); j <= il; j++) if (Pending[j] != null) due.Add(j);
        if (due.Count == 0) return;
        if (LlamaLib.Ne(t, 0) != NE || LlamaLib.Ne(t, 1) != T) throw new InvalidOperationException($"{L.Name(t)}: unexpected shape");
        Ensure(ref Tmp, (long)T * NE);
        fixed (float* p = Tmp)
        {
            L.Read4(t, p);
            foreach (int j in due)
            {
                var c = Pending[j];
                for (long i = 0; i < (long)T * NE; i++) p[i] += c[i];
                Release(j);
            }
            L.Write4(t, p);
        }
    }
}

static unsafe class MoeEmulate
{
    public static int Hybrid(MoeOptions o, Action<string> log)
    {
        if (o.Model == null || o.Coarse == null || o.HybridOut == null) throw new ArgumentException("--model, --coarse and --hybrid-out are required");
        var L = LlamaLib.Load(o.Engine);
        L.Init(TextWriter.Null);
        using var q4 = GgufFile.Open(o.Model);
        using var cg = GgufFile.Open(o.Coarse);
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(o.HybridOut)));
        var sw = Stopwatch.StartNew();
        log($"writing {o.HybridOut}: {Path.GetFileName(o.Model)} with the routed experts of {Path.GetFileName(o.Coarse)} ...");
        GgufFile.WriteHybrid(q4, cg, name => name.Contains("_exps"), t => MoeProbe.TensorBytes(L, t), o.HybridOut, log);
        using var h = GgufFile.Open(o.HybridOut);
        long experts = h.Order.Where(t => t.Name.Contains("_exps")).Sum(t => MoeProbe.TensorBytes(L, t));
        long all = h.Order.Sum(t => MoeProbe.TensorBytes(L, t));
        log($"  done in {sw.Elapsed.TotalSeconds:F0} s: {all / 1e9:F2} GB of weights, {experts / 1e9:F2} GB of them experts, {(all - experts) / 1e9:F2} GB the rest");
        return 0;
    }

    public static int Emulate(MoeOptions o, Action<string> log)
    {
        if (o.Model == null || o.Coarse == null) throw new ArgumentException("--model (Q4 experts) and --coarse (the hybrid model) are required");
        var meta = JsonSerializer.Deserialize<CaptureMeta>(File.ReadAllText(Path.Combine(o.Work, "capture.json")), MoeProbe.Json);
        var refl = RefLogits.Load(Path.Combine(o.Work, "ref-logits.bin"));
        var configs = ParseConfigs(o.Configs);
        Directory.CreateDirectory(o.Out);

        // The hybrid memory splits a multi-sequence batch into equal-length pieces; equal documents keep it to one ubatch.
        int len = meta.Docs.Min(d => d.Tokens.Length);
        if (meta.Docs.Any(d => d.Tokens.Length != len))
            log($"note: documents truncated to the shortest, {len} tokens, so all fit one ubatch");
        int nDocs = meta.Docs.Count, T = nDocs * len;
        var tokens = new int[T];
        var seqs = new int[T];
        var pos = new int[T];
        var glob = new int[T];  // index into the reference logits
        var next = new int[T];  // next token, or -1 at the end of a document
        for (int d = 0, i = 0; d < nDocs; d++)
            for (int p = 0; p < len; p++, i++)
            {
                tokens[i] = meta.Docs[d].Tokens[p];
                seqs[i] = d;
                pos[i] = p;
                glob[i] = meta.Docs[d].Start + p;
                next[i] = p + 1 < len ? meta.Docs[d].Tokens[p + 1] : -1;
            }

        var L = LlamaLib.Load(o.Engine ?? meta.Engine);
        using var llog = new StreamWriter(Path.Combine(o.Out, "moe-emulate-llama.log")) { AutoFlush = true };
        L.Init(llog);
        L.LoadBackends(cpuOnly: true);
        using var q4 = GgufFile.Open(o.Model);
        using var hyb = GgufFile.Open(o.Coarse);
        string arch = hyb.Arch;
        int nX = (int)hyb.Num(arch + ".expert_count", 0), nU = (int)hyb.Num(arch + ".expert_used_count", 0), nF = (int)hyb.Num(arch + ".expert_feed_forward_length", 0);
        log($"loading {Path.GetFileName(o.Coarse)} on the CPU ...");
        var lsw = Stopwatch.StartNew();
        IntPtr model = L.LoadModel(o.Coarse, cpuOnly: true);
        IntPtr vocab = L.Vocab(model);
        int nVocab = L.VocabSize(vocab), nLayer = L.NLayer(model), nE = L.NEmbd(model);
        if (nVocab != meta.NVocab) throw new InvalidOperationException($"vocabulary differs: {nVocab} vs {meta.NVocab}");
        log($"  loaded in {lsw.Elapsed.TotalSeconds:F0} s; {nDocs} documents x {len} tokens = {T} tokens per pass");
        IntPtr ctx = L.NewContext(model, nDocs * (len + 256), T, o.Threads, withCallback: true, nSeqMax: nDocs);
        IntPtr batch = L.NewBatch(ctx);
        var sink = new EmuSink(L, q4, nLayer, nE, nU, nF, nX) { First = o.NCpuMoe };
        if (o.NCpuMoe > 0) log($"  correcting layers {o.NCpuMoe}-{nLayer - 1} only; layers 0-{o.NCpuMoe - 1} stay coarse");

        string path = Path.Combine(o.Out, "moe-emulate.json");
        var all = new EmuResults
        {
            Timestamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"), Model = Path.GetFileName(o.Coarse), Q4Model = Path.GetFileName(o.Model),
            Engine = L.Dir, NTokens = T, DocTokens = len, DocNames = meta.Docs.Select(d => d.Name).ToList(),
        };
        var ptrs = new IntPtr[T];
        foreach (var (r, lag) in configs)
        {
            var sw = Stopwatch.StartNew();
            L.ClearMemory(ctx);
            sink.Begin(r, lag);
            LlamaLib.EvalHandler = r > 0 ? sink.Handle : null;
            L.DecodeSeqs(ctx, batch, tokens, seqs, pos);
            LlamaLib.EvalHandler = null;
            if (r > 0) sink.Check();
            for (int i = 0; i < T; i++) ptrs[i] = (IntPtr)L.Logits(ctx, i);
            var kl = new double[T];
            var agree = new bool[T];
            var nllRef = new double[T];
            var nllQ = new double[T];
            int K = refl.K;
            Parallel.For(0, T, i =>
            {
                float* lg = (float*)ptrs[i];
                int g = glob[i];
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
                kl[i] = klv;
                agree[i] = top1 == refl.Top1[g];
                if (next[i] >= 0) { nllRef[i] = refl.Lse[g] - refl.Next[g]; nllQ[i] = lse - lg[next[i]]; }
                else { nllRef[i] = double.NaN; nllQ[i] = double.NaN; }
            });
            static double Ppl(IEnumerable<double> v) { var a = v.Where(x => !double.IsNaN(x)).ToArray(); return a.Length == 0 ? double.NaN : Math.Exp(a.Average()); }
            var sorted = (double[])kl.Clone();
            Array.Sort(sorted);
            var res = new EmuResult
            {
                R = r, L = lag, MeanKl = kl.Average(), MedianKl = sorted[T / 2], P99Kl = sorted[(int)(0.99 * (T - 1))],
                Top1Agreement = agree.Count(a => a) / (double)T, PplCoarse = Ppl(nllQ), Seconds = sw.Elapsed.TotalSeconds,
                CorrectionSeconds = sink.CorrSeconds, WeightWaitSeconds = sink.WaitSeconds, Ubatches = r > 0 ? sink.Ubatches : 1,
            };
            for (int d = 0; d < nDocs; d++)
            {
                var idx = Enumerable.Range(d * len, len).ToArray();
                res.Docs.Add(new MoeKlDoc
                {
                    Name = meta.Docs[d].Name, Positions = len, MeanKl = idx.Average(i => kl[i]), Top1Agreement = idx.Count(i => agree[i]) / (double)len,
                    PplRef = Ppl(idx.Select(i => nllRef[i])), PplCoarse = Ppl(idx.Select(i => nllQ[i])),
                });
            }
            all.PplRef = Ppl(nllRef);
            all.Results.Add(res);
            File.WriteAllText(path, JsonSerializer.Serialize(all, MoeProbe.Json));
            string what = r == 0 ? "coarse tier alone   " : $"r = {r}, L = {lag}        ";
            log($"  {what} mean KL {res.MeanKl:F4} (median {res.MedianKl:F4}, p99 {res.P99Kl:F3}), top-1 {res.Top1Agreement:P1}, perplexity {all.PplRef:F3} -> {res.PplCoarse:F3}; " +
                $"{res.Seconds:F0} s ({res.CorrectionSeconds:F0} s of corrections, {res.WeightWaitSeconds:F0} s waiting for weights, {res.Ubatches} ubatch{(res.Ubatches == 1 ? "" : "es")})");
        }
        L.FreeBatch(batch);
        L.FreeContext(ctx);
        L.FreeModel(model);
        log("wrote " + path);
        return 0;
    }

    static List<(int r, int lag)> ParseConfigs(string s)
    {
        var list = new List<(int, int)>();
        foreach (string part in (s ?? "0:0,8:0,1:0,2:0,2:1,2:2,3:0,3:1,3:2,4:0,4:1").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var rl = part.Split(':');
            int r = int.Parse(rl[0]), lag = rl.Length > 1 ? int.Parse(rl[1]) : 0;
            if (r < 0 || r > 8 || lag < 0 || lag > 8) throw new ArgumentException("bad config " + part + " (want r:L with r 0-8, L 0-8)");
            list.Add((r, lag));
        }
        return list;
    }
}
