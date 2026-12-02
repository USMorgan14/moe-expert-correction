using System;
using System.Collections.Generic;

namespace KillTests;

sealed class Options
{
    public string Out = "results";
    public string Base;       // report only: folder holding results.json and llama-probe.json, if not --out
    public int Iters = 2000;
    public string DeviceFilter = "B580";
    public int DeviceIndex = -1;
    // One Qwen3.5-35B-A3B routed expert at Q4_K_M: 3 x 2048 x 512 weights at ~4.9 bits (an estimate; override with --expert-bytes).
    public long ExpertBytes = 1_926_758;
    public int PcieMB = 256;
    public long DramMB = 2048;
    public long PoolMB = 1024;
    public int Layers = 40;   // MoE layers in Qwen3.5-35B-A3B
    public int R = 2;         // critical experts corrected on the CPU per token per layer
    // GPU weight bytes per token of the coarse 35B-A3B design (brief's memory math: 2.06-bpw experts, Q4 rest).
    public double CoarseGBPerToken = 1.66;
    public bool Gpu = true, Cpu = true;
}

sealed class Stats
{
    public int N;
    public double Mean, Median, P10, P90, P99, Min, Max;

    public static Stats From(double[] xs)
    {
        var a = (double[])xs.Clone();
        Array.Sort(a);
        double Pct(double p) => a[Math.Min(a.Length - 1, (int)Math.Floor(p * (a.Length - 1) + 0.5))];
        double sum = 0;
        foreach (var x in a) sum += x;
        return new Stats
        {
            N = a.Length, Mean = sum / a.Length, Median = Pct(0.5), P10 = Pct(0.10), P90 = Pct(0.90),
            P99 = Pct(0.99), Min = a[0], Max = a[a.Length - 1],
        };
    }
}

sealed class Results
{
    public string Timestamp, Machine, CpuName;
    public int LogicalCores;
    public double RamGB;
    public Options Options;
    public GpuResults Gpu;
    public CpuResults Cpu;
}

sealed class GpuResults
{
    public string Device, Api;
    public uint DriverVersionRaw, VendorId, DeviceId, QueueFamily, QueueFlags;
    public List<MemTypeInfo> MemoryTypes = new();
    public List<HeapInfo> Heaps = new();
    public double VramHeapGB, BarHeapGB;
    public bool ResizableBar;
    public Dictionary<string, Stats> Latency = new();
    public Dictionary<string, int> PollStale = new();  // 8 KB polling tests: answers with stale payload words
    public double H2DGBs, D2HGBs, BarWriteGBs;
    public Stats ExpertUploadUs;
    public long ExpertBytes;
}

sealed class MemTypeInfo { public int Index; public uint Flags; public uint Heap; }
sealed class HeapInfo { public int Index; public double SizeGB; public uint Flags; }

sealed class CpuResults
{
    public List<DramPoint> Dram = new();
    public List<JobPoint> Jobs = new();
    public long ExpertBytes;
}

sealed class DramPoint { public int Threads; public double GBs; }
sealed class JobPoint { public int R, Workers; public Stats Us; public double EffectiveGBs; }

/// <summary>Written by llama-sync-probe.ps1.</summary>
sealed class LlamaProbe
{
    public string Model { get; set; }
    public string Server { get; set; }
    public string Commit { get; set; }
    public int NLayers { get; set; }
    public double BytesPerToken { get; set; }
    public List<LlamaProbeRun> Runs { get; set; } = new();
}

/// <summary>Written by moe-speed-probe.ps1.</summary>
sealed class MoeSpeed
{
    public string Server { get; set; }
    public string Commit { get; set; }
    public int Layers { get; set; }
    public int Tokens { get; set; }
    public int Context { get; set; }
    public string CoarseModel { get; set; }
    public double CoarseBytesPerToken { get; set; }
    public double CoarseHeadBytes { get; set; }
    public string Q4Model { get; set; }
    public double Q4BytesPerToken { get; set; }
    public List<MoeSpeedRun> Runs { get; set; } = new();
}

sealed class MoeSpeedRun
{
    public string Name { get; set; }
    public string Model { get; set; }
    public string Args { get; set; }
    public int Islands { get; set; }
    public string Status { get; set; }
    public double? MsPerToken { get; set; }
    public double? TokPerSec { get; set; }
    public List<double> Samples { get; set; } = new();
    public double LoadSeconds { get; set; }
    public List<string> LogNotes { get; set; } = new();
    public double? GpuDedicatedGB { get; set; }
    public double? GpuSharedGB { get; set; }
    public double? AdapterDedicatedGB { get; set; }
    public double? AdapterSharedGB { get; set; }
}

sealed class LlamaProbeRun
{
    public string Name { get; set; }
    public string OverridePattern { get; set; }
    public int OverriddenTensors { get; set; }
    public double MsPerToken { get; set; }
    public double TokPerSec { get; set; }
    public List<double> Samples { get; set; } = new();
}
