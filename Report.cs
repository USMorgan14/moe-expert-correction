// Turns raw measurements into the week-1 verdicts from the research brief.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;

namespace KillTests;

static class Report
{
    static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    static string F(double v, int d = 1) => double.IsNaN(v) ? "n/a" : v.ToString("F" + d, Inv);
    static string Pc(double v, int d = 1) => double.IsNaN(v) ? "n/a" : (v * 100).ToString("F" + d, Inv) + "%";

    sealed class Verdict { public string Test, Threshold, Measured, Outcome; }

    public static string Build(Results res, LlamaProbe probe, MoeResults moe = null, MoeSpeed speed = null, EmuResults emu = null)
    {
        var opt = res.Options ?? new Options();
        var g = res.Gpu;
        var c = res.Cpu;
        var sb = new StringBuilder();
        var verdicts = new List<Verdict>();

        double Lat(string k) => g != null && g.Latency.TryGetValue(k, out var s) ? s.Median : double.NaN;
        double rtSync = Lat("sync_roundtrip_spin"), rtTimeline = Lat("timeline_pingpong_spin"), barWrite = Lat("bar_write_8k");
        double rtBest = Math.Min(Nz(rtSync), Nz(rtTimeline));
        if (double.IsPositiveInfinity(rtBest)) rtBest = double.NaN;

        double dramBest = c != null && c.Dram.Count > 0 ? c.Dram.Max(d => d.GBs) : double.NaN;
        double Job(int r) => c != null && c.Jobs.Any(j => j.R == r) ? c.Jobs.Where(j => j.R == r).Min(j => j.Us.Median) : double.NaN;
        double jobR = Job(opt.R), job1 = Job(1), job0 = Job(0);
        double upload = g?.ExpertUploadUs?.Median ?? double.NaN;

        // llama.cpp probe: cost of each forced CPU island, GPU time per layer, achieved GPU bandwidth.
        double baseMs = double.NaN, perHandoffUs = double.NaN, perLayerGpuUs = double.NaN, effGBs = double.NaN;
        if (probe != null && probe.Runs.Count > 0)
        {
            var b = probe.Runs.FirstOrDefault(x => x.OverriddenTensors == 0);
            if (b != null)
            {
                baseMs = b.MsPerToken;
                if (probe.NLayers > 0) perLayerGpuUs = baseMs * 1000 / probe.NLayers;
                if (probe.BytesPerToken > 0) effGBs = probe.BytesPerToken / 1e9 / (baseMs / 1000);
                var costs = probe.Runs.Where(x => x.OverriddenTensors > 0)
                    .Select(x => (x.MsPerToken - baseMs) * 1000 / (2.0 * x.OverriddenTensors)).ToList();
                if (costs.Count > 0) perHandoffUs = costs.Average();
            }
        }
        // The coarse 35B-A3B design, run at the bandwidth the probe model achieved (a bandwidth-only estimate).
        double estTokenMs = double.IsNaN(effGBs) ? double.NaN : opt.CoarseGBPerToken / effGBs * 1000;
        double estLayerUs = double.IsNaN(estTokenMs) ? double.NaN : estTokenMs * 1000 / opt.Layers;

        // Real coarse 35B timings from moe-speed-probe.ps1, when present.
        MoeSpeedRun SpeedRun(string name) => speed?.Runs.FirstOrDefault(r => r.Name == name && (r.MsPerToken ?? 0) > 0);
        static bool Spilled(MoeSpeedRun r) => (r?.GpuSharedGB ?? 0) > 0.25;
        var sFull = SpeedRun("coarse-gpu");
        // Fully resident time: measured if that run did not spill out of VRAM, else extrapolated (least squares)
        // from runs that keep the coarse experts of n layers on the CPU and do not spill.
        var fitPts = speed?.Runs.Where(r => r.Name.StartsWith("coarse-ncmoe-") && !r.Name.EndsWith("islands") && (r.MsPerToken ?? 0) > 0 && !Spilled(r))
            .Select(r => (n: int.Parse(r.Name["coarse-ncmoe-".Length..], Inv), ms: r.MsPerToken.Value)).OrderBy(p => p.n).ToList()
            ?? new List<(int n, double ms)>();
        double realTokenMs = double.NaN, slopeMs = double.NaN, realLayerUs = double.NaN, headMs = double.NaN, moeHandoffUs = double.NaN, coarseGBs = double.NaN;
        string fullSrc = "";
        if (sFull != null && !Spilled(sFull)) { realTokenMs = sFull.MsPerToken.Value; fullSrc = "measured"; }
        else if (fitPts.Count >= 2)
        {
            (realTokenMs, slopeMs) = LinFit(fitPts);
            fullSrc = $"extrapolated from runs with the coarse experts of {string.Join(", ", fitPts.Select(p => p.n))} layers on the CPU (+{F(slopeMs, 2)} ms per layer moved)";
        }
        if (!double.IsNaN(realTokenMs) && speed.Layers > 0)
        {
            if (speed.CoarseBytesPerToken > 0) coarseGBs = speed.CoarseBytesPerToken / 1e9 / (realTokenMs / 1000);
            headMs = speed.CoarseHeadBytes > 0 && !double.IsNaN(coarseGBs) ? speed.CoarseHeadBytes / 1e9 / coarseGBs * 1000 : 0;
            realLayerUs = (realTokenMs - headMs) * 1000 / speed.Layers;
        }
        // Hand-off cost: a run with attn_norm forced to the CPU in every layer against the same run without.
        var sIsl = speed?.Runs.Where(r => r.Name.EndsWith("-islands") && (r.MsPerToken ?? 0) > 0 && r.Islands > 0)
            .OrderBy(r => Spilled(r) ? 1 : 0).FirstOrDefault();
        var sIslBase = sIsl != null ? SpeedRun(sIsl.Name[..^"-islands".Length]) : null;
        if (sIsl != null && sIslBase != null) moeHandoffUs = (sIsl.MsPerToken.Value - sIslBase.MsPerToken.Value) * 1000 / (2.0 * sIsl.Islands);
        double tokenMs = !double.IsNaN(realTokenMs) ? realTokenMs : estTokenMs;
        double layerUs = !double.IsNaN(realLayerUs) ? realLayerUs : !double.IsNaN(estLayerUs) ? estLayerUs : perLayerGpuUs;
        string layerSrc = !double.IsNaN(realLayerUs)
            ? $"{F(realLayerUs, 0)} us per layer on the coarse 35B model ({F(realTokenMs, 2)} ms per token fully resident, {fullSrc}, minus ~{F(headMs, 2)} ms for the output head, over {speed.Layers} layers)"
            : !double.IsNaN(estLayerUs)
                ? $"~{F(estLayerUs, 0)} us per coarse 35B layer ({opt.CoarseGBPerToken:F2} GB/token at {F(effGBs, 0)} GB/s achieved, an estimate)"
                : (!double.IsNaN(perLayerGpuUs) ? $"{F(perLayerGpuUs, 0)} us per probe-model layer (proxy)" : "unknown");
        double handoff = !double.IsNaN(moeHandoffUs) ? moeHandoffUs : perHandoffUs;

        // K1: the premise. The brief's kill line: an 8 KB round trip of 10 us or less.
        if (!double.IsNaN(rtBest))
        {
            verdicts.Add(new Verdict
            {
                Test = "K1. Is a CPU-GPU round trip expensive? (Vulkan microbenchmark, best mechanism)",
                Threshold = "> 10 us to survive",
                Measured = $"{F(rtBest)} us (synchronous {F(rtSync)} us, pre-submitted timeline {F(rtTimeline)} us)",
                Outcome = rtBest <= 10
                    ? "PREMISE AT RISK: round trips are cheap here; synchronous correction may be enough"
                    : "PREMISE SURVIVES: a round trip costs more than the 10 us kill line",
            });
        }
        if (!double.IsNaN(perHandoffUs))
        {
            verdicts.Add(new Verdict
            {
                Test = "K1b. Same question inside real llama.cpp (one forced CPU island per layer, dense probe model)",
                Threshold = "> 10 us per round trip to survive",
                Measured = $"{F(perHandoffUs)} us per hand-off, {F(2 * perHandoffUs)} us per round trip",
                Outcome = perHandoffUs * 2 <= 10 ? "PREMISE AT RISK" : "PREMISE SURVIVES",
            });
        }
        if (!double.IsNaN(moeHandoffUs))
        {
            verdicts.Add(new Verdict
            {
                Test = "K1d. Same inside the coarse 35B MoE graph (attn_norm forced to the CPU in each layer)",
                Threshold = "> 10 us per round trip to survive",
                Measured = $"{F(moeHandoffUs)} us per hand-off, {F(2 * moeHandoffUs)} us per round trip ({sIsl.Islands} islands; {F(sIsl.MsPerToken.Value, 2)} vs {F(sIslBase.MsPerToken.Value, 2)} ms per token for {sIslBase.Name})",
                Outcome = moeHandoffUs * 2 <= 10 ? "PREMISE AT RISK" : "PREMISE SURVIVES",
            });
        }
        // K1e: the same round trip with no queue submission: a running shader polls a flag in mapped VRAM.
        double MinLat(params string[] keys) => keys.Select(Lat).Where(v => !double.IsNaN(v)).DefaultIfEmpty(double.NaN).Min();
        double pollFlag = MinLat("poll_rt_bar_host", "poll_rt_bar_bar");
        double poll8k = MinLat("poll_rt8k_bar_host", "poll_rt8k_bar_host_coherent");
        if (!double.IsNaN(poll8k) || !double.IsNaN(pollFlag))
        {
            int staleN = g?.PollStale?.Values.Sum() ?? 0;
            bool sysRamFails = g != null && !g.Latency.ContainsKey("poll_rt_host_host");
            double best = !double.IsNaN(poll8k) ? poll8k : pollFlag;
            verdicts.Add(new Verdict
            {
                Test = "K1e. The brief's 8 KB round trip with in-shader polling (a running shader spins on a flag the CPU writes into mapped VRAM; no queue submission)",
                Threshold = "> 10 us for the premise to survive (the brief's kill line)",
                Measured = $"{F(poll8k, 1)} us with an 8 KB payload ({staleN} answers with stale data), {F(pollFlag, 1)} us for the flag alone" +
                    (sysRamFails ? ". The CPU's flag must be in VRAM: written to system RAM, the GPU never saw it" : ""),
                Outcome = best <= 10 ? "PREMISE FALSE WITH POLLING: hand-offs are cheap, so the lag is not needed for speed"
                    : "PREMISE SURVIVES",
            });
        }
        if (!double.IsNaN(rtBest) && !double.IsNaN(jobR))
        {
            double rt = !double.IsNaN(handoff) ? 2 * handoff : rtBest;
            double addedMs = opt.Layers * (rt + jobR) / 1000.0;
            string basis = double.IsNaN(realTokenMs) ? "estimated from bandwidth" : fullSrc == "measured" ? "measured" : "extrapolated to fully resident";
            string outcome = double.IsNaN(tokenMs)
                ? "compare with the GPU-only token time"
                : $"vs {F(tokenMs, 1)} ms per token for the coarse model on the GPU alone ({basis}): {F((tokenMs + addedMs) / tokenMs, 1)}x slower if synchronous";
            verdicts.Add(new Verdict
            {
                Test = $"K1c. Stall added by synchronous correction, {opt.Layers} MoE layers, r = {opt.R}",
                Threshold = "context; the brief's H4 expects L = 0 to be at least 25% slower than L = 2",
                Measured = $"{F(addedMs, 1)} ms per token = {opt.Layers} x ({F(rt)} us round trip + {F(jobR)} us CPU job)",
                Outcome = outcome,
            });
        }

        // K2: move compute, not weights.
        if (!double.IsNaN(upload) && !double.IsNaN(job1))
        {
            double ratio = upload / job1;
            verdicts.Add(new Verdict
            {
                Test = "K2. Upload a missed expert over PCIe, or stream it on the CPU?",
                Threshold = "upload slower than CPU streaming",
                Measured = $"upload {F(upload, 0)} us vs CPU {F(job1, 0)} us for one {opt.ExpertBytes / 1e6:F2} MB expert ({F(ratio, 1)}x)",
                Outcome = ratio > 1 ? "HOLDS: compute where the weights live" : "FAILS: PCIe uploads are competitive here",
            });
        }
        if (!double.IsNaN(dramBest) && g != null && g.H2DGBs > 0)
        {
            double ratio = dramBest / g.H2DGBs;
            verdicts.Add(new Verdict
            {
                Test = "K2b. DRAM-to-PCIe bandwidth ratio (brief assumed 6.5x at peak)",
                Threshold = "> 2x keeps the argument",
                Measured = $"{F(dramBest)} GB/s DRAM vs {F(g.H2DGBs, 2)} GB/s host-to-GPU = {F(ratio)}x",
                Outcome = ratio > 2 ? "HOLDS" : "WEAK",
            });
        }

        // K3: can the CPU keep up, and what lag L does each hand-off mechanism need?
        if (!double.IsNaN(jobR))
        {
            if (!double.IsNaN(rtTimeline))
            {
                double chain = rtTimeline + jobR;
                verdicts.Add(new Verdict
                {
                    Test = "K3a. Deferral with pre-submitted semaphore waits: lag needed",
                    Threshold = "CPU job <= GPU layer time; L = ceil(chain / layer)",
                    Measured = $"chain {F(chain, 0)} us (signal path {F(rtTimeline, 0)} + r = {opt.R} job {F(jobR, 0)}); GPU layer {layerSrc}",
                    Outcome = double.IsNaN(layerUs) ? "needs the GPU layer time"
                        : jobR > layerUs ? $"CPU FALLS BEHIND at r = {opt.R}: lower r"
                        : $"FEASIBLE with L >= {Math.Max(1, (int)Math.Ceiling(chain / layerUs))}",
                });
            }
            if (!double.IsNaN(barWrite) || !double.IsNaN(poll8k))
            {
                bool measured = !double.IsNaN(poll8k);
                double chain = (measured ? poll8k : 2 * barWrite) + jobR;
                verdicts.Add(new Verdict
                {
                    Test = "K3b. Deferral with in-shader polling of flags in mapped VRAM: lag needed",
                    Threshold = "same",
                    Measured = measured
                        ? $"chain ~{F(chain, 0)} us (8 KB polling round trip {F(poll8k, 1)} us, measured, + job {F(jobR, 0)})"
                        : $"chain ~{F(chain, 0)} us (8 KB VRAM write {F(barWrite)} us, twice, + job {F(jobR, 0)})",
                    Outcome = double.IsNaN(layerUs) ? "needs the GPU layer time"
                        : jobR > layerUs ? $"CPU FALLS BEHIND at r = {opt.R}: lower r"
                        : $"FEASIBLE with L >= {Math.Max(1, (int)Math.Ceiling(chain / layerUs))}" + (measured ? "" : " (the GPU-side poll itself is untested)"),
                });
            }
            if (!double.IsNaN(layerUs) && c != null)
            {
                var rs = c.Jobs.Select(j => j.R).Where(r => r > 0).Distinct().OrderBy(r => r).ToList();
                int maxR = rs.Where(r => Job(r) <= layerUs).DefaultIfEmpty(0).Max();
                verdicts.Add(new Verdict
                {
                    Test = "K3c. Largest r whose CPU job fits in one GPU layer",
                    Threshold = "r >= 2 (the brief's falsifier: r = 3 leaving the GPU waiting)",
                    Measured = string.Join(", ", rs.Select(r => $"r = {r}: {F(Job(r), 0)} us")) + $" vs {F(layerUs, 0)} us per layer",
                    Outcome = maxR >= 3 ? $"r up to {maxR} keeps pace (byte-streaming lower bound)"
                        : maxR == 2 ? "r = 2 keeps pace, r = 3 does not" : "even r = 2 falls behind",
                });
            }
        }

        // K3d: llama.cpp's own CPU cost per Q4 expert, from how decode time grows as --n-cpu-moe moves layers to the CPU.
        double perExpertUs = double.NaN;
        var q4Pts = speed?.Runs.Where(r => (r.MsPerToken ?? 0) > 0 && !Spilled(r) && (r.Name.StartsWith("q4-ncmoe-") || r.Name == "q4-cpu-moe"))
            .Select(r => (n: r.Name == "q4-cpu-moe" ? speed.Layers : int.Parse(r.Name["q4-ncmoe-".Length..], Inv), ms: r.MsPerToken.Value))
            .OrderBy(p => p.n).ToList() ?? new List<(int n, double ms)>();
        if (q4Pts.Count >= 2 && !double.IsNaN(layerUs) && !double.IsNaN(coarseGBs))
        {
            var (_, q4Slope) = LinFit(q4Pts);  // ms per layer moved = CPU layer (experts + 2 hand-offs) - GPU expert time
            int used = moe?.NUsed ?? 8;
            double gpuExpertsMs = used * opt.ExpertBytes / 1e9 / coarseGBs * 1000;  // assumes the coarse model's achieved GPU bandwidth
            double h = !double.IsNaN(handoff) ? handoff : 111;
            perExpertUs = (q4Slope + gpuExpertsMs - 2 * h / 1000) * 1000 / used;
            int rMax = perExpertUs > 0 ? (int)Math.Floor(layerUs / perExpertUs) : 0;
            verdicts.Add(new Verdict
            {
                Test = "K3d. Same with llama.cpp's own CPU kernels (derived from the --n-cpu-moe runs)",
                Threshold = "r >= 2",
                Measured = $"decode grows {F(q4Slope, 2)} ms per layer moved to the CPU ({string.Join(", ", q4Pts.Select(p => $"{p.n} layers: {F(p.ms, 1)} ms"))}). Adding back ~{F(gpuExpertsMs, 2)} ms of GPU expert time and removing two {F(h, 0)} us hand-offs leaves ~{F(perExpertUs, 0)} us per Q4 expert on the CPU, vs {F(job1, 0)} us to stream one",
                Outcome = rMax >= 3 ? $"r up to {rMax} fits in a {F(layerUs, 0)} us layer" : rMax == 2 ? "r = 2 fits, r = 3 does not" : "even r = 2 falls behind",
            });
        }

        // K1f: synchronous correction (B4) with polling hand-offs, projected from the measured parts.
        if (!double.IsNaN(poll8k) && !double.IsNaN(tokenMs))
        {
            const double gpuExpertWindowUs = 100;  // the coarse routed experts' GPU time per layer, from ggml's Vulkan op timer (warm-up graphs)
            var parts = new List<string>();
            string verdict = "";
            foreach (int r in new[] { opt.R, opt.R + 1 })
            {
                double job = !double.IsNaN(perExpertUs) ? r * perExpertUs : Job(r);
                if (double.IsNaN(job)) continue;
                double serialMs = opt.Layers * (poll8k + job) / 1000;
                double overlapMs = opt.Layers * (poll8k + Math.Max(0, job - gpuExpertWindowUs)) / 1000;
                double share = tokenMs / (tokenMs + overlapMs);
                parts.Add($"r = {r}: +{F(serialMs, 1)} ms per token if the CPU starts after the GPU's experts ({F((tokenMs + serialMs) / tokenMs, 2)}x), +{F(overlapMs, 1)} ms if it runs alongside them ({F((tokenMs + overlapMs) / tokenMs, 2)}x, {Pc(share, 0)} of lag-free speed)");
                if (r == opt.R) verdict = share >= 0.9 ? $"at r = {r} B4 would reach {Pc(share, 0)} of the lag-free speed: the brief's test for 'the lag is unnecessary' (90%)" : $"at r = {r} B4 would reach {Pc(share, 0)} of the lag-free speed, short of the brief's 90%";
            }
            if (parts.Count > 0)
                verdicts.Add(new Verdict
                {
                    Test = "K1f. Synchronous correction (B4) with polling hand-offs, projected",
                    Threshold = "context; the brief: if B4 reaches 90% of the lagged design's speed, the lag is unnecessary",
                    Measured = $"{F(poll8k, 1)} us hand-off + {(double.IsNaN(perExpertUs) ? "streaming" : $"{F(perExpertUs, 0)} us per Q4 expert (K3d)")} per layer, on a {F(tokenMs, 1)} ms token. " + string.Join("; ", parts) +
                        $". Assumes {F(gpuExpertWindowUs, 0)} us of GPU expert work per layer to overlap with",
                    Outcome = verdict,
                });
        }

        // Does the coarse tier fit? The design needs every coarse expert resident in VRAM.
        if (sFull != null)
        {
            double need = (sFull.GpuDedicatedGB ?? double.NaN) + (sFull.GpuSharedGB ?? 0);
            double cap = speed.Runs.Where(r => !Spilled(r) && (r.GpuDedicatedGB ?? 0) > 0).Select(r => r.GpuDedicatedGB.Value).DefaultIfEmpty(double.NaN).Max();
            verdicts.Add(new Verdict
            {
                Test = "K7. Does the coarse tier fit in VRAM on this desktop? (the design keeps every coarse expert resident)",
                Threshold = "no spill into shared system memory",
                Measured = $"fully resident it allocates {F(need, 2)} GiB on the GPU; {F(sFull.GpuSharedGB ?? double.NaN, 2)} GiB of it landed in shared system memory and decode fell to {F(sFull.TokPerSec ?? double.NaN)} tokens/s. The largest run without spill held {F(cap, 2)} GiB in VRAM",
                Outcome = Spilled(sFull) ? $"DOES NOT FIT: about {F(need - cap, 1)} GiB more than Windows kept resident for llama-server" : "FITS",
            });
        }

        // Speed headroom: the coarse tier alone bounds this design's decode speed from above.
        var stock = speed?.Runs.Where(r => r.Name.StartsWith("q4-") && (r.MsPerToken ?? 0) > 0 && !Spilled(r)).ToList() ?? new List<MoeSpeedRun>();
        var bestStock = stock.OrderBy(r => r.MsPerToken).FirstOrDefault();
        var bestCoarse = speed?.Runs.Where(r => r.Name.StartsWith("coarse-") && !r.Name.EndsWith("islands") && (r.MsPerToken ?? 0) > 0 && !Spilled(r))
            .OrderBy(r => r.MsPerToken).FirstOrDefault();
        if (!double.IsNaN(realTokenMs) && bestStock != null)
        {
            double ratio = bestStock.MsPerToken.Value / realTokenMs;
            string today = bestCoarse == null ? "" : $"; as it fits today ({bestCoarse.Name}) {F(bestCoarse.TokPerSec ?? double.NaN)} tokens/s, {F(bestStock.MsPerToken.Value / bestCoarse.MsPerToken.Value, 2)}x";
            verdicts.Add(new Verdict
            {
                Test = "K6. Speed headroom: coarse tier alone (B3, an upper bound for this design) vs the best stock offload of Q4_K_M",
                Threshold = ">= 1.5x (the brief's bar for this design versus stock offload)",
                Measured = $"coarse tier fully resident {F(1000 / realTokenMs)} tokens/s ({fullSrc}) vs {F(bestStock.TokPerSec ?? double.NaN)} tokens/s for {bestStock.Name} (`{bestStock.Args}`{(Spilled(bestStock) ? ", spilled" : "")}) = {F(ratio, 2)}x{today}",
                Outcome = ratio >= 1.5 ? $"ROOM: up to {F(ratio, 2)}x before CPU work and corrections are counted"
                    : "NO ROOM: even the coarse tier alone misses 1.5x",
            });
        }

        // K4, K5: routing concentration and correction size, from the MoE capture.
        var mm = moe?.Mean;
        if (mm != null)
        {
            double m2 = mm.GateMassTopR[1];
            verdicts.Add(new Verdict
            {
                Test = $"K4. Gate weight carried by the top 2 of {moe.NUsed} routed experts",
                Threshold = "my early-warning line: >= 50% (the brief sets none)",
                Measured = $"mean {Pc(m2)}, median {Pc(mm.GateMassTop2Median)}, 10th percentile {Pc(mm.GateMassTop2P10)}; top 1 {Pc(mm.GateMassTopR[0])}, top 3 {Pc(mm.GateMassTopR[2])}, top 4 {Pc(mm.GateMassTopR[3])}",
                Outcome = m2 >= 0.5 ? "TOP 2 DOMINATE" : "ROUTING IS FLAT: at r = 2 most of the gate weight stays on the coarse tier",
            });
            double cap2 = moe.PooledErrEnergyCapturedTopR?[1] ?? double.NaN;
            verdicts.Add(new Verdict
            {
                Test = "K5a. Share of the coarse tier's error removed by correcting the top 2 experts",
                Threshold = "my early-warning line: >= 50% of the squared error",
                Measured = $"{Pc(cap2)} (top 1 {Pc(moe.PooledErrEnergyCapturedTopR[0])}, top 3 {Pc(moe.PooledErrEnergyCapturedTopR[2])}, top 4 {Pc(moe.PooledErrEnergyCapturedTopR[3])}); {Pc(mm.ErrEnergyCapturedTop2IfUniform)} if every expert's error were the same size",
                Outcome = double.IsNaN(cap2) ? "n/a (no coarse error to correct)"
                    : cap2 >= 0.5 ? "MOST OF THE ERROR IS FIXABLE AT r = 2" : "r = 2 LEAVES MOST OF THE ERROR: 'coarse tier too coarse' becomes likely",
            });
            verdicts.Add(new Verdict
            {
                Test = "K5b. Correction norm relative to the expert output (the brief's week-1 metric)",
                Threshold = "context",
                Measured = $"top-2 correction = {Pc(mm.CorrToExpertOutput)} of the routed output and {Pc(mm.CorrToResidual, 2)} of the residual stream; per expert, IQ2 differs from Q4 by {Pc(mm.ExpertRelErr)}",
                Outcome = $"routed error {Pc(mm.CoarseRelErr)} of the routed output uncorrected, {Pc(mm.RelErrAfterTopR[1])} after the top-2 correction",
            });
        }
        if (moe?.Kl != null)
        {
            var k = moe.Kl;
            verdicts.Add(new Verdict
            {
                Test = "K5c. Coarse tier alone vs Q4_K_M on the same tokens (a B3 quality preview)",
                Threshold = "context: the gap the correction has to close",
                Measured = $"mean KL {F(k.MeanKl, 3)} nats (median {F(k.MedianKl, 3)}, p99 {F(k.P99Kl, 2)}), top-1 agreement {Pc(k.Top1Agreement)}, perplexity {F(k.PplRef, 2)} -> {F(k.PplCoarse, 2)}",
                Outcome = $"{k.Positions} positions, KL from the reference's top {k.TopK} tokens plus the remainder (a lower bound)",
            });
        }

        // Lag emulator (weeks 2-3): KL of each (r, L) against the Q4_K_M reference.
        EmuResult Emu(int r, int l) => emu?.Results.FirstOrDefault(x => x.R == r && (r == 0 || x.L == l));
        var e0 = Emu(0, 0);
        if (e0 != null)
        {
            var sync = emu.Results.Where(x => x.R > 0 && x.L == 0).OrderBy(x => x.R).ToList();
            if (sync.Count > 0)
                verdicts.Add(new Verdict
                {
                    Test = "E1. KL gap of the coarse tier closed by synchronous correction (L = 0)",
                    Threshold = "context",
                    Measured = $"coarse tier alone {F(e0.MeanKl, 4)} nats; " + string.Join(", ", sync.Select(x => $"r = {x.R}: {F(x.MeanKl, 4)} ({Pc(1 - x.MeanKl / e0.MeanKl, 0)} closed)")),
                    Outcome = Emu(8, 0) is { } e8 ? $"r = 8 leaves {F(e8.MeanKl, 4)}: the emulation's own floor (32-bit Q4 experts vs llama.cpp's 8-bit activations)" : "",
                });
            foreach (int r in new[] { 2, 3, 4, 8 })
            {
                var b = Emu(r, 0);
                var lags = emu.Results.Where(x => x.R == r && x.L > 0).OrderBy(x => x.L).ToList();
                if (b == null || lags.Count == 0) continue;
                double worst1 = lags.Where(x => x.L == 1).Select(x => x.MeanKl / b.MeanKl - 1).DefaultIfEmpty(double.NaN).First();
                double worst = lags.Max(x => x.MeanKl / b.MeanKl - 1);
                verdicts.Add(new Verdict
                {
                    Test = r == 2 ? "E2 (H1). Lag cost at r = 2: mean KL with the correction L layers late, vs L = 0"
                        : $"E2. Lag cost at r = {r}",
                    Threshold = "H1: at most +10% for L = 1 or 2; falsified above +25% at L = 1",
                    Measured = $"L = 0: {F(b.MeanKl, 4)}; " + string.Join(", ", lags.Select(x => $"L = {x.L}: {F(x.MeanKl, 4)} ({(x.MeanKl >= b.MeanKl ? "+" : "")}{Pc(x.MeanKl / b.MeanKl - 1, 1)})")),
                    Outcome = !double.IsNaN(worst1) && worst1 > 0.25 ? "LAG TOO COSTLY (above +25% at L = 1)"
                        : worst <= 0.10 ? "H1 HOLDS" : "between H1's +10% and the +25% falsifier",
                });
            }
        }

        sb.AppendLine("# Week-1 kill tests: results");
        sb.AppendLine();
        sb.AppendLine($"Run {res.Timestamp} on {res.Machine}: {res.CpuName}, {res.LogicalCores} logical cores, {F(res.RamGB)} GiB RAM.");
        if (g != null)
            sb.AppendLine($"GPU: {g.Device}, Vulkan {g.Api}, queue family {g.QueueFamily}. VRAM heap {F(g.VramHeapGB)} GB; CPU-visible VRAM {F(g.BarHeapGB, 2)} GB, so Resizable BAR is **{(g.ResizableBar ? "on" : "off")}**.");
        if (moe != null) sb.AppendLine($"MoE tests {moe.Timestamp}: reference {moe.Model}, coarse tier {moe.CoarseModel}, {moe.NTokens} tokens.");
        sb.AppendLine();
        sb.AppendLine("## Verdicts");
        sb.AppendLine();
        sb.AppendLine("| Test | Threshold | Measured | Outcome |");
        sb.AppendLine("| --- | --- | --- | --- |");
        foreach (var v in verdicts) sb.AppendLine($"| {v.Test} | {v.Threshold} | {v.Measured} | {v.Outcome} |");
        sb.AppendLine();

        if (speed != null && speed.Runs.Count > 0)
        {
            sb.AppendLine($"## Qwen3.5-35B-A3B decode speed (llama-server, Vulkan, commit {speed.Commit}, {speed.Tokens} tokens, median of 3)");
            sb.AppendLine();
            sb.AppendLine("| Run | Model | Offload flags | ms per token | Tokens/s | GPU memory: dedicated / shared (GiB) | Note |");
            sb.AppendLine("| --- | --- | --- | --- | --- | --- | --- |");
            foreach (var r in speed.Runs)
                sb.AppendLine($"| {r.Name} | {r.Model} | `{r.Args}` | {(r.MsPerToken is double ms ? F(ms, 2) : "")} | {(r.TokPerSec is double tps ? F(tps) : "")} | {Gb(r.GpuDedicatedGB)} / {Gb(r.GpuSharedGB)} | {(r.Status == "ok" ? "" : Short(r.Status))} |");
            sb.AppendLine();
            var spilled = speed.Runs.Where(r => (r.GpuSharedGB ?? 0) > 0.25).ToList();
            if (spilled.Count > 0)
            {
                sb.AppendLine($"**Spill:** {string.Join(", ", spilled.Select(r => $"{r.Name} ({Gb(r.GpuSharedGB)} GiB)"))} had part of their GPU memory in shared system memory. Windows pages device memory out when VRAM is oversubscribed, and the GPU then reads it across PCIe, so those runs are slower than their weight bytes suggest. For the expert-cache run the shared memory may instead be the cache's upload staging; its slowness comes from uploading missed experts over PCIe either way.");
                sb.AppendLine();
            }
            if (fitPts.Count >= 2)
            {
                sb.AppendLine($"Fully resident time for the coarse model: {fullSrc}, {F(realTokenMs, 2)} ms per token.");
                sb.AppendLine();
            }
            if (!double.IsNaN(coarseGBs))
                sb.AppendLine($"The coarse model reads {speed.CoarseBytesPerToken / 1e9:F2} GB of weights per token, so it streams at {F(coarseGBs, 0)} GB/s; the output head alone is {speed.CoarseHeadBytes / 1e9:F2} GB.");
            sb.AppendLine();
        }

        if (moe != null && moe.Layers.Count > 0)
        {
            sb.AppendLine($"## MoE routing and correction size ({moe.NLayer} layers, {moe.NExpert} experts, top {moe.NUsed})");
            sb.AppendLine();
            sb.AppendLine("Every routed expert was recomputed on the reference model's own expert inputs, once with the Q4_K_M weights and once with the coarse weights, using ggml's reference dequantizers. The correction for the top r experts is the gate-weighted difference of those outputs.");
            sb.AppendLine();
            sb.AppendLine("| Experts corrected (r) | Gate weight covered | Error removed (squared) | Routed error left |");
            sb.AppendLine("| --- | --- | --- | --- |");
            sb.AppendLine($"| 0 | 0% | 0% | {Pc(moe.Mean.CoarseRelErr)} |");
            for (int r = 0; r < 4; r++)
                sb.AppendLine($"| {r + 1} | {Pc(moe.Mean.GateMassTopR[r])} | {Pc(moe.PooledErrEnergyCapturedTopR[r])} | {Pc(moe.Mean.RelErrAfterTopR[r])} |");
            sb.AppendLine();
            sb.AppendLine("By document:");
            sb.AppendLine();
            sb.AppendLine("| Document | Tokens | Top-2 gate weight | Error removed at r = 2 | Routed error, uncorrected | After r = 2 |");
            sb.AppendLine("| --- | --- | --- | --- | --- | --- |");
            foreach (var d in moe.DocStats)
                sb.AppendLine($"| {d.Name} | {d.Tokens} | {Pc(d.GateMassTop2)} | {Pc(d.ErrEnergyCapturedTop2)} | {Pc(d.CoarseRelErr)} | {Pc(d.RelErrAfterTop2)} |");
            sb.AppendLine();
            if (moe.Kl != null && moe.Kl.Docs.Count > 0)
            {
                sb.AppendLine("Coarse tier alone against the reference, by document:");
                sb.AppendLine();
                sb.AppendLine("| Document | Positions | Mean KL (nats) | Top-1 agreement | Perplexity, reference | Perplexity, coarse |");
                sb.AppendLine("| --- | --- | --- | --- | --- | --- |");
                foreach (var d in moe.Kl.Docs)
                    sb.AppendLine($"| {d.Name} | {d.Positions} | {F(d.MeanKl, 3)} | {Pc(d.Top1Agreement)} | {F(d.PplRef, 2)} | {F(d.PplCoarse, 2)} |");
                sb.AppendLine();
            }
            sb.AppendLine("By layer:");
            sb.AppendLine();
            sb.AppendLine("| Layer | Attention | Q4 / coarse expert types | Top-2 gate weight | Expert error | Error removed at r = 2 | Correction / routed output | Correction / residual | Check vs llama.cpp |");
            sb.AppendLine("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
            foreach (var l in moe.Layers)
                sb.AppendLine($"| {l.Layer} | {(l.FullAttention ? "full" : "linear")} | {l.Q4Types} / {l.CoarseTypes} | {Pc(l.GateMassTopR[1])} | {Pc(l.ExpertRelErr)} | {Pc(l.ErrEnergyCapturedTopR[1])} | {Pc(l.CorrToExpertOutput)} | {Pc(l.CorrToResidual, 2)} | {Pc(l.ValidationExpertRelErr, 2)} |");
            sb.AppendLine();
            sb.AppendLine($"\"Check vs llama.cpp\" compares this tool's Q4 expert outputs with the ones llama.cpp computed during capture (first tokens only). The gap of about {Pc(moe.Mean.ValidationExpertRelErr)} is what 8-bit activations in llama.cpp's CPU kernels should produce; this tool computes in 32-bit floats. Routed-output norms agree to {Pc(Math.Abs(moe.Mean.RoutedNormRatio - 1), 2)}.");
            sb.AppendLine();
        }

        if (emu != null && emu.Results.Count > 0)
        {
            sb.AppendLine($"## Lag emulator: {emu.Model}, {emu.NTokens} tokens ({emu.DocTokens} per document), reference perplexity {F(emu.PplRef, 3)}");
            sb.AppendLine();
            sb.AppendLine("The hybrid is Q4_K_M with only its routed experts replaced by the coarse ones. At every MoE layer an eval callback takes llama.cpp's own coarse expert outputs, computes the Q4 outputs of the r highest-gated experts on the CPU, and adds the gate-weighted difference to the routed output L layers later; corrections still pending at the last layer are added there. KL is measured against the Q4_K_M reference on the same tokens.");
            sb.AppendLine();
            sb.AppendLine("| r | L | Mean KL (nats) | Median | p99 | Top-1 agreement | Perplexity | Gap closed vs coarse tier | Seconds |");
            sb.AppendLine("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
            double k0 = e0?.MeanKl ?? double.NaN;
            foreach (var x in emu.Results.OrderBy(x => x.R).ThenBy(x => x.L))
                sb.AppendLine($"| {x.R} | {(x.R == 0 ? "-" : x.L.ToString(Inv))} | {F(x.MeanKl, 4)} | {F(x.MedianKl, 4)} | {F(x.P99Kl, 3)} | {Pc(x.Top1Agreement)} | {F(x.PplCoarse, 3)} | {(x.R == 0 ? "-" : Pc(1 - x.MeanKl / k0, 0))} | {F(x.Seconds, 0)} |");
            sb.AppendLine();
            sb.AppendLine("By document (mean KL):");
            sb.AppendLine();
            var names = emu.DocNames;
            sb.AppendLine("| r | L | " + string.Join(" | ", names) + " |");
            sb.AppendLine("| --- | --- | " + string.Join(" | ", names.Select(_ => "---")) + " |");
            foreach (var x in emu.Results.OrderBy(x => x.R).ThenBy(x => x.L))
                sb.AppendLine($"| {x.R} | {(x.R == 0 ? "-" : x.L.ToString(Inv))} | " + string.Join(" | ", x.Docs.Select(d => F(d.MeanKl, 4))) + " |");
            sb.AppendLine();
        }

        if (g != null)
        {
            sb.AppendLine("## GPU hand-off latency (8 KB, microseconds)");
            sb.AppendLine();
            sb.AppendLine("| Mechanism | Median | p90 | p99 |");
            sb.AppendLine("| --- | --- | --- | --- |");
            var names = new Dictionary<string, string>
            {
                ["fence_oneway_block"] = "Trivial batch (one 4-byte GPU write), blocking fence wait (one way)",
                ["fence_oneway_spin"] = "Trivial batch, spinning on fence status (one way)",
                ["notify_poll"] = "GPU writes a flag into host memory, CPU polls it (one way)",
                ["pipelined_first"] = "64 batches submitted back to back: time until the first lands",
                ["pipelined_gap"] = "64 batches submitted back to back: spacing between later ones",
                ["sync_roundtrip_block"] = "Synchronous round trip, blocking waits (split-graph style)",
                ["sync_roundtrip_spin"] = "Synchronous round trip, spinning waits",
                ["timeline_pingpong_spin"] = "Pre-submitted batch gated by a host-signaled timeline semaphore, spinning",
                ["timeline_pingpong_block"] = "Same, blocking wait",
                ["submit_call"] = "Cost of one vkQueueSubmit call",
                ["bar_write_8k"] = "CPU writes 8 KB straight into mapped VRAM",
                ["poll_rt_bar_host"] = "In-shader polling round trip: CPU flag in VRAM (BAR), GPU flag in system RAM",
                ["poll_rt_bar_bar"] = "In-shader polling round trip: both flags in VRAM (BAR)",
                ["poll_rt_host_host"] = "In-shader polling round trip: both flags in cached system RAM",
                ["poll_rt_hostuc_host"] = "In-shader polling round trip: CPU flag in uncached system RAM",
                ["poll_rt8k_bar_host"] = "In-shader polling round trip with an 8 KB payload in VRAM (BAR)",
                ["poll_rt8k_bar_host_coherent"] = "Same, buffers decorated Coherent",
            };
            foreach (var kv in g.Latency)
            {
                string label = names.TryGetValue(kv.Key, out var l) ? l : kv.Key;
                sb.AppendLine($"| {label} | {F(kv.Value.Median)} | {F(kv.Value.P90)} | {F(kv.Value.P99)} |");
            }
            sb.AppendLine();
        }

        sb.AppendLine("## Bandwidth");
        sb.AppendLine();
        sb.AppendLine("| Path | Measured |");
        sb.AppendLine("| --- | --- |");
        if (g != null)
        {
            sb.AppendLine($"| Host to GPU copy, {opt.PcieMB} MB | {F(g.H2DGBs, 2)} GB/s |");
            sb.AppendLine($"| GPU to host copy, {opt.PcieMB} MB | {F(g.D2HGBs, 2)} GB/s |");
            if (g.BarWriteGBs > 0) sb.AppendLine($"| CPU memcpy into mapped VRAM | {F(g.BarWriteGBs, 2)} GB/s |");
            if (g.ExpertUploadUs != null) sb.AppendLine($"| Upload one {opt.ExpertBytes / 1e6:F2} MB expert (submit to fence) | {F(g.ExpertUploadUs.Median, 0)} us median, {F(g.ExpertUploadUs.P99, 0)} us p99 |");
        }
        if (!double.IsNaN(effGBs)) sb.AppendLine($"| GPU weight streaming achieved by llama.cpp (dense probe model) | {F(effGBs, 0)} GB/s |");
        if (!double.IsNaN(coarseGBs)) sb.AppendLine($"| GPU weight streaming achieved by llama.cpp (coarse 35B MoE) | {F(coarseGBs, 0)} GB/s |");
        if (c != null)
            foreach (var d in c.Dram) sb.AppendLine($"| DRAM read, {d.Threads} threads | {F(d.GBs)} GB/s |");
        sb.AppendLine();

        if (c != null && c.Jobs.Count > 0)
        {
            sb.AppendLine($"## CPU expert jobs: stream r experts of {opt.ExpertBytes / 1e6:F2} MB with spinning workers (median us)");
            sb.AppendLine();
            var workers = c.Jobs.Select(j => j.Workers).Distinct().OrderBy(x => x).ToList();
            var rs = c.Jobs.Select(j => j.R).Distinct().OrderBy(x => x).ToList();
            sb.AppendLine("| r | " + string.Join(" | ", workers.Select(w => $"{w} workers")) + " |");
            sb.AppendLine("| --- | " + string.Join(" | ", workers.Select(_ => "---")) + " |");
            foreach (int r in rs)
            {
                var cells = workers.Select(w => c.Jobs.FirstOrDefault(j => j.R == r && j.Workers == w)).Select(j => j == null ? "" : F(j.Us.Median));
                sb.AppendLine($"| {r} | " + string.Join(" | ", cells) + " |");
            }
            sb.AppendLine();
            sb.AppendLine($"r = 0 is pure dispatch overhead ({F(job0)} us at best). These jobs only stream bytes; a real Q4 GEMV adds dequantization work, so treat them as lower bounds.");
            sb.AppendLine();
        }

        if (probe != null && probe.Runs.Count > 0)
        {
            sb.AppendLine($"## llama.cpp probe: {probe.Model}, {probe.NLayers} layers per token, llama.cpp commit {probe.Commit}");
            sb.AppendLine();
            sb.AppendLine("| Run | Tensors forced to CPU | ms per token | Tokens/s |");
            sb.AppendLine("| --- | --- | --- | --- |");
            foreach (var r in probe.Runs) sb.AppendLine($"| {r.Name} | {r.OverriddenTensors} | {F(r.MsPerToken, 2)} | {F(r.TokPerSec)} |");
            sb.AppendLine();
            sb.AppendLine("Each tensor forced to the CPU puts one CPU island in every token's graph, costing two hand-offs (GPU to CPU and back) and almost no CPU work. The per-hand-off cost is the extra time per token divided by twice the number of forced tensors.");
            sb.AppendLine();
        }

        sb.AppendLine("## Not covered yet");
        sb.AppendLine();
        if (moe == null)
            sb.AppendLine("- Gate mass captured by the top-r experts per layer, and the correction norm ||E_Q4(x) - E_coarse(x)|| / ||E_Q4(x)||: run moe-capture and moe-analyze.");
        else if (emu == null)
            sb.AppendLine("- The lag itself: K4 and K5 measure each layer in isolation, on the reference model's inputs. Whether a correction delayed by L layers still works is the weeks 2-3 emulator's question (KL divergence with the lagged formula).");
        else
            sb.AppendLine("- Benchmarks: the emulator scores KL on a few thousand tokens; the brief's MMLU-Pro, GPQA Diamond and LiveCodeBench runs on the best settings are still to do.");
        if (speed == null)
            sb.AppendLine("- GPU time per layer of the coarse 35B model itself: K3 scales the probe model's achieved bandwidth, which ignores fixed per-layer overheads.");
        sb.AppendLine("- A GPU kernel that polls a flag in mapped VRAM (K3b): needs a shader compiler, which this machine lacks.");
        sb.AppendLine("- SYCL events: the brief lists them next to Vulkan semaphores; no SYCL runtime is installed here.");
        return sb.ToString();
    }

    static string Gb(double? v) => v is double d ? F(d, 2) : "";

    /// <summary>Least-squares line ms = a + b n; returns (a, b).</summary>
    static (double a, double b) LinFit(List<(int n, double ms)> pts)
    {
        double mn = pts.Average(p => p.n), mm = pts.Average(p => p.ms);
        double sxy = pts.Sum(p => (p.n - mn) * (p.ms - mm)), sxx = pts.Sum(p => (p.n - mn) * (p.n - mn));
        double b = sxx > 0 ? sxy / sxx : 0;
        return (mm - b * mn, b);
    }

    static string Short(string s) => s == null ? "" : (s.Length > 80 ? s[..80] + "..." : s).Replace("|", "/");

    static double Nz(double v) => double.IsNaN(v) ? double.PositiveInfinity : v;
}
