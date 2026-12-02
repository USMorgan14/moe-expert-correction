// Week-4 check of the synchronous-correction prototype inside llama.cpp's Vulkan backend (ggml-vulkan-kt.cpp).
//
//   moe-proto   Runs a model whose routed experts are coarse (the hybrid from moe-hybrid) on the GPU through a llama.cpp
//               build with the prototype, decoding the moe-capture documents one position at a time (all documents in
//               one ubatch, so each MoE layer sees one token per document). For every r in --configs, the backend's CPU
//               worker computes the top-r gated experts at Q4 from --model and the GPU swaps them in before the layer
//               output is used. Scored by KL divergence against the same Q4_K_M reference logits as moe-emulate.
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

sealed class ProtoResult
{
    public int R { get; set; }
    public double MeanKl { get; set; }
    public double MedianKl { get; set; }
    public double P99Kl { get; set; }
    public double Top1Agreement { get; set; }
    public double Ppl { get; set; }
    public double Seconds { get; set; }
    public double StepsPerSecond { get; set; }
    public double CpuRequests { get; set; }
    public double CpuExperts { get; set; }
    public double CpuUsMean { get; set; }
    public double CpuUsMax { get; set; }
    public double CpuUsP50 { get; set; }
    public double CpuUsP90 { get; set; }
    public double CpuUsP99 { get; set; }
    public double PollsP50 { get; set; }
    public double PollsP90 { get; set; }
    public double PollsP99 { get; set; }
    public double GpuApplies { get; set; }
    public double GpuAnswered { get; set; }
    public double GpuPollsMean { get; set; }
    public double LayersCorrectedPerStep { get; set; }
    public List<MoeKlDoc> Docs { get; set; } = new();
    public List<double> KlByOffset { get; set; } = new();  // mean KL over documents at each scored position after the prefix
}

sealed class ProtoResults
{
    public string Timestamp { get; set; }
    public string Model { get; set; }
    public string Q4Model { get; set; }
    public string Engine { get; set; }
    public int NCpuMoe { get; set; }
    public int KtThreads { get; set; }
    public int Positions { get; set; }
    public int Documents { get; set; }
    public int Prefix { get; set; }
    public int PrefixChunk { get; set; }
    public double PplRef { get; set; }
    public List<ProtoResult> Results { get; set; } = new();
}

static unsafe class MoeProto
{
    public static int Run(MoeOptions o, Action<string> log)
    {
        if (o.Model == null || o.Coarse == null || o.Engine == null)
            throw new ArgumentException("--engine (the prototype build), --model (Q4 experts) and --coarse (the model to run) are required");
        var meta = JsonSerializer.Deserialize<CaptureMeta>(File.ReadAllText(Path.Combine(o.Work, "capture.json")), MoeProbe.Json);
        var refl = RefLogits.Load(Path.Combine(o.Work, "ref-logits.bin"));
        var rs = (o.Configs ?? "0,2,8").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToList();
        Directory.CreateDirectory(o.Out);

        int len = meta.Docs.Min(d => d.Tokens.Length);
        int nDocs = o.Docs > 0 ? Math.Min(o.Docs, meta.Docs.Count) : meta.Docs.Count;
        int steps = o.Steps > 0 ? Math.Min(o.Steps, len) : len;
        // --prefix: the first tokens of each document run as a prompt, in batches of `chunk`, and only the tokens decoded
        // after them are scored. Batches of more than LLAMA_KT_MAX_T (16) tokens are not corrected, like a server's prompt.
        int prefix = Math.Clamp(o.Prefix, 0, Math.Max(0, steps - 1));
        int chunk = prefix == 0 ? 1 : (o.PrefixChunk > 0 ? Math.Min(o.PrefixChunk, prefix) : prefix);
        int scored = steps - prefix;

        var L = LlamaLib.Load(o.Engine);
        using var llog = new StreamWriter(Path.Combine(o.Out, "moe-proto-llama.log")) { AutoFlush = true };
        L.Init(llog);
        var devs = L.LoadBackends(cpuOnly: false);
        log("devices: " + string.Join("; ", devs));

        IntPtr vk = NativeLibrary.Load(Path.Combine(L.Dir, "ggml-vulkan.dll"));
        var ktInit = (delegate* unmanaged<byte*, int, int, int>)NativeLibrary.GetExport(vk, "ggml_backend_vk_kt_init");
        var ktSetR = (delegate* unmanaged<int, void>)NativeLibrary.GetExport(vk, "ggml_backend_vk_kt_set_r");
        var ktStats = (delegate* unmanaged<double*, int, int>)NativeLibrary.GetExport(vk, "ggml_backend_vk_kt_get_stats");
        var ktReset = (delegate* unmanaged<void>)NativeLibrary.GetExport(vk, "ggml_backend_vk_kt_reset_stats");
        if (o.KtThreads > 0)  // --kt-threads 0 leaves the prototype off: the plain build, for comparison
        {
            // Layers whose experts run on the CPU backend are never corrected, so their Q4 experts need not be resident.
            if (o.NCpuMoe > 0 && Environment.GetEnvironmentVariable("LLAMA_KT_LAYERS") == null)
                Environment.SetEnvironmentVariable("LLAMA_KT_LAYERS", $"{o.NCpuMoe}-1023");
            int rc;
            fixed (byte* p = Encoding.UTF8.GetBytes(o.Model + "\0")) rc = ktInit(p, 0, o.KtThreads);
            if (rc != 0) throw new InvalidOperationException($"ggml_backend_vk_kt_init failed ({rc}); see moe-proto-llama.log");
        }

        log($"loading {Path.GetFileName(o.Coarse)} on the GPU{(o.NCpuMoe > 0 ? $", routed experts of layers 0-{o.NCpuMoe - 1} on the CPU" : "")} ...");
        var lsw = Stopwatch.StartNew();
        L.LoadMode = o.LoadMode;
        IntPtr model = L.LoadModel(o.Coarse, cpuOnly: false, o.NCpuMoe);
        IntPtr vocab = L.Vocab(model);
        int nVocab = L.VocabSize(vocab);
        if (nVocab != meta.NVocab) throw new InvalidOperationException($"vocabulary differs: {nVocab} vs {meta.NVocab}");
        // One token per decode, documents one after another: the single-user decode path the correction targets.
        // (Four sequences in one ubatch crash this llama.cpp build on Vulkan with the prototype off as well.)
        IntPtr ctx = L.NewContext(model, len + 64, chunk, o.Threads, withCallback: false, nSeqMax: 1);
        IntPtr batch = L.NewBatch(ctx);
        log($"  loaded in {lsw.Elapsed.TotalSeconds:F0} s; {nDocs} documents x {steps} positions, decoded one token at a time" +
            (prefix > 0 ? $"; the first {prefix} run as a prompt in batches of {chunk} and only the last {scored} are scored" : ""));

        string path = Path.Combine(o.Out, "moe-proto.json");
        var all = new ProtoResults
        {
            Timestamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"), Model = Path.GetFileName(o.Coarse), Q4Model = Path.GetFileName(o.Model),
            Engine = L.Dir, NCpuMoe = o.NCpuMoe, KtThreads = o.KtThreads, Positions = steps, Documents = nDocs,
            Prefix = prefix, PrefixChunk = chunk,
        };
        int T = nDocs * scored;
        var tok = new int[1];
        var st = new double[32];
        if (o.KtThreads > 0)
        {
            // the backend reads the Q4 experts into memory in the background; time nothing until they are resident
            var psw = Stopwatch.StartNew();
            fixed (double* sp = st) ktStats(sp, st.Length);
            while (st[15] == 1)
            {
                System.Threading.Thread.Sleep(500);
                fixed (double* sp = st) ktStats(sp, st.Length);
            }
            if (st[15] == 2) log($"  Q4 experts resident: {st[16]:F1} GB in {st[17]:F0} s (waited {psw.Elapsed.TotalSeconds:F0} s){(st[25] == 1 ? ", locked in RAM" : "")}");
            log($"  GPU poll budget {st[18]:F0} polls per layer");
        }
        foreach (int r in rs)
        {
            ktSetR(r);
            var kl = new double[T];
            var agree = new bool[T];
            var nllRef = new double[T];
            var nllQ = new double[T];
            int K = refl.K;
            // the first position is a warm-up, so first-use costs (shader compiles, page faults) stay out of the timing;
            // with --prefix only the scored one-token decodes are timed
            var sw = new Stopwatch();
            int done = 0;
            for (int d = 0; d < nDocs; d++)
            {
                L.ClearMemory(ctx);
                for (int s = 0; s < prefix; s += chunk)
                    L.Decode(ctx, batch, meta.Docs[d].Tokens.AsSpan(s, Math.Min(chunk, prefix - s)), s, allLogits: false);
                for (int p = prefix; p < steps; p++, done++)
                {
                    tok[0] = meta.Docs[d].Tokens[p];
                    if (done == 1) ktReset();
                    if (done >= 1) sw.Start();
                    L.Decode(ctx, batch, tok, p, allLogits: true);
                    float* lg = L.Logits(ctx, 0);  // waits for the GPU: decode returns before the graph finishes
                    sw.Stop();
                    int i = d * scored + (p - prefix);
                    int g = meta.Docs[d].Start + p;
                    var (lse, top1) = RefLogits.Summarize(lg, nVocab, 0, null, null, 0);
                    double klv = 0, sp = 0, sq = 0;
                    for (int k = 0; k < K; k++)
                    {
                        double lp = refl.Lg[g * K + k] - refl.Lse[g];
                        double lq = lg[refl.Ids[g * K + k]] - lse;
                        double pr0 = Math.Exp(lp);
                        klv += pr0 * (lp - lq); sp += pr0; sq += Math.Exp(lq);
                    }
                    double pr = Math.Max(0, 1 - sp), qr = Math.Max(1e-30, 1 - sq);
                    if (pr > 1e-12) klv += pr * (Math.Log(pr) - Math.Log(qr));
                    kl[i] = klv;
                    agree[i] = top1 == refl.Top1[g];
                    if (p + 1 < len) { nllRef[i] = refl.Lse[g] - refl.Next[g]; nllQ[i] = lse - lg[meta.Docs[d].Tokens[p + 1]]; }
                    else { nllRef[i] = double.NaN; nllQ[i] = double.NaN; }
                }
                double sum = 0;
                for (int q = 0; q < scored; q++) sum += kl[d * scored + q];
                log($"    r = {r}: {meta.Docs[d].Name} mean KL {sum / scored:F4}, {(done > 1 ? (done - 1) / sw.Elapsed.TotalSeconds : 0):F2} positions/s so far");
            }
            fixed (double* sp = st) ktStats(sp, st.Length);
            static double Ppl(IEnumerable<double> v) { var a = v.Where(x => !double.IsNaN(x)).ToArray(); return a.Length == 0 ? double.NaN : Math.Exp(a.Average()); }
            var sorted = (double[])kl.Clone();
            Array.Sort(sorted);
            double timedSteps = Math.Max(1, T - 1);
            var res = new ProtoResult
            {
                R = r, MeanKl = kl.Average(), MedianKl = sorted[T / 2], P99Kl = sorted[(int)(0.99 * (T - 1))],
                Top1Agreement = agree.Count(a => a) / (double)T, Ppl = Ppl(nllQ), Seconds = sw.Elapsed.TotalSeconds,
                StepsPerSecond = timedSteps / sw.Elapsed.TotalSeconds,
                CpuRequests = st[0], CpuExperts = st[1], CpuUsMean = st[0] > 0 ? st[2] / st[0] : 0, CpuUsMax = st[3],
                CpuUsP50 = st[19], CpuUsP90 = st[20], CpuUsP99 = st[21], PollsP50 = st[22], PollsP90 = st[23], PollsP99 = st[24],
                GpuApplies = st[4], GpuAnswered = st[5], GpuPollsMean = st[4] > 0 ? st[6] / st[4] : 0,
                LayersCorrectedPerStep = st[10] / timedSteps,
            };
            for (int d = 0; d < nDocs; d++)
            {
                var idx = Enumerable.Range(d * scored, scored).ToArray();
                res.Docs.Add(new MoeKlDoc
                {
                    Name = meta.Docs[d].Name, Positions = scored, MeanKl = idx.Average(i => kl[i]), Top1Agreement = idx.Count(i => agree[i]) / (double)scored,
                    PplRef = Ppl(idx.Select(i => nllRef[i])), PplCoarse = Ppl(idx.Select(i => nllQ[i])),
                });
            }
            for (int q = 0; q < scored; q++)
            {
                double a = 0;
                for (int d = 0; d < nDocs; d++) a += kl[d * scored + q];
                res.KlByOffset.Add(a / nDocs);
            }
            all.PplRef = Ppl(nllRef);
            all.Results.Add(res);
            File.WriteAllText(path, JsonSerializer.Serialize(all, MoeProbe.Json));
            log($"  r = {r}: mean KL {res.MeanKl:F4} (median {res.MedianKl:F4}, p99 {res.P99Kl:F3}), top-1 {res.Top1Agreement:P1}, perplexity {all.PplRef:F3} -> {res.Ppl:F3}; " +
                $"{res.StepsPerSecond:F2} positions/s; CPU {res.CpuRequests:F0} requests, {res.CpuExperts:F0} experts, {res.CpuUsMean:F0} us mean " +
                $"(p50 {res.CpuUsP50:F0}, p90 {res.CpuUsP90:F0}, p99 {res.CpuUsP99:F0}, max {res.CpuUsMax:F0}); GPU {res.GpuApplies:F0} applies, {res.GpuAnswered:F0} answered, " +
                $"polls p50 {res.PollsP50:F0} / p90 {res.PollsP90:F0} / p99 {res.PollsP99:F0}; {res.LayersCorrectedPerStep:F1} layers corrected per position");
        }
        ktSetR(0);
        L.FreeBatch(batch);
        L.FreeContext(ctx);
        L.FreeModel(model);
        log("wrote " + path);
        return 0;
    }

    /// <summary>
    /// moe-kt-bench: the prototype's CPU work alone, no model and no GPU. Loads the Q4 experts of the corrected layers,
    /// then times requests of one token on random layers and experts for every r in --configs and every tuning in
    /// --sweep ("pf:fuse:affinity:threads" entries: prefetch distance in bytes, merged phases, pinned threads, threads).
    /// </summary>
    public static int Bench(MoeOptions o, Action<string> log)
    {
        if (o.Model == null || o.Engine == null) throw new ArgumentException("--engine (the prototype build) and --model (Q4 experts) are required");
        var rs = (o.Configs ?? "2,3").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToList();
        var sweep = (o.Sweep ?? $"0:0:0:{o.KtThreads}").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(s => s.Split(':').Select(int.Parse).ToArray()).ToList();
        int iters = o.Steps > 0 ? o.Steps : 2000;
        Directory.CreateDirectory(o.Out);

        var L = LlamaLib.Load(o.Engine);
        using var llog = new StreamWriter(Path.Combine(o.Out, "moe-kt-bench-llama.log")) { AutoFlush = true };
        L.Init(llog);
        L.LoadBackends(cpuOnly: false);
        IntPtr vk = NativeLibrary.Load(Path.Combine(L.Dir, "ggml-vulkan.dll"));
        var ktInit = (delegate* unmanaged<byte*, int, int, int>)NativeLibrary.GetExport(vk, "ggml_backend_vk_kt_init");
        var ktTune = (delegate* unmanaged<int, int, int, void>)NativeLibrary.GetExport(vk, "ggml_backend_vk_kt_set_tuning");
        var ktBench = (delegate* unmanaged<int, int, int, double*, int, int>)NativeLibrary.GetExport(vk, "ggml_backend_vk_kt_bench");
        if (o.NCpuMoe > 0 && Environment.GetEnvironmentVariable("LLAMA_KT_LAYERS") == null)
            Environment.SetEnvironmentVariable("LLAMA_KT_LAYERS", $"{o.NCpuMoe}-1023");
        int rc;
        fixed (byte* p = Encoding.UTF8.GetBytes(o.Model + "\0")) rc = ktInit(p, 0, o.KtThreads);
        if (rc != 0) throw new InvalidOperationException($"ggml_backend_vk_kt_init failed ({rc}); see moe-kt-bench-llama.log");
        log($"Q4 experts from {Path.GetFileName(o.Model)}; {iters} requests of 1 token per setting (waits for them to be in RAM first)");

        var rows = new List<Dictionary<string, double>>();
        var v = new double[16];
        foreach (var t in sweep)
        {
            int pf = t[0], fuse = t.Length > 1 ? t[1] : 0, aff = t.Length > 2 ? t[2] : 0, nt = t.Length > 3 ? t[3] : o.KtThreads;
            ktTune(pf, fuse, aff);
            foreach (int r in rs)
            {
                int n;
                fixed (double* pv = v) n = ktBench(r, nt, iters, pv, v.Length);
                if (n < 0) throw new InvalidOperationException("ggml_backend_vk_kt_bench failed: no Q4 experts loaded");
                rows.Add(new Dictionary<string, double>
                {
                    ["r"] = r, ["prefetch"] = pf, ["fuse"] = fuse, ["affinity"] = aff, ["threads"] = v[10],
                    ["mean_us"] = v[0], ["p50_us"] = v[1], ["p90_us"] = v[2], ["p99_us"] = v[3],
                    ["quant_us"] = v[4], ["gate_up_us"] = v[5], ["act_us"] = v[6], ["down_us"] = v[7], ["gb_s"] = v[8], ["experts"] = v[9],
                });
                log($"  r = {r}, {v[10]:F0} threads, prefetch {pf}, fuse {fuse}, pinned {aff}: {v[0]:F1} us mean (p50 {v[1]:F1}, p90 {v[2]:F1}, p99 {v[3]:F1}); " +
                    $"quantize {v[4]:F1}, gate+up {v[5]:F1}, activation {v[6]:F1}, down {v[7]:F1} us; {v[8]:F1} GB/s of weights");
            }
        }
        string path = Path.Combine(o.Out, "moe-kt-bench.json");
        File.WriteAllText(path, JsonSerializer.Serialize(rows, MoeProbe.Json));
        log("wrote " + path);
        return 0;
    }
}
