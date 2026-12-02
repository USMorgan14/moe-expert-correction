// K3b measured: a CPU-GPU round trip with no queue submission on the critical path. A compute shader (SpirV.cs)
// is already running and spins on a flag the CPU writes; it answers by writing a flag the CPU spins on.
// Each flag can live in system RAM (cached or uncached) or in VRAM mapped through Resizable BAR. The 8 KB
// variants also have the CPU write an 8 KB payload before each flag, and the GPU echo three words of it,
// which shows both the payload's cost and whether the GPU's plain loads see fresh data.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;

namespace KillTests;

static unsafe class PollBench
{
    const uint MaxPolls = 200_000;  // per wait: bounds a dispatch to well under Windows' 2 s GPU timeout
    const int PayloadWords = 2048;  // 8 KB, one token's activation (n_embd 2048 x 4 bytes)

    enum Mem { Host, HostUncached, Bar }

    public static Dictionary<string, Stats> Run(VkContext vk, int iters, Action<string> log, Dictionary<string, int> stale = null)
    {
        var res = new Dictionary<string, Stats>();
        var tests = new (string key, string label, Mem cpuMem, Mem gpuMem, bool payload, bool coherent)[]
        {
            ("poll_rt_bar_host", "flag only: CPU flag in VRAM (BAR), GPU flag in system RAM", Mem.Bar, Mem.Host, false, false),
            ("poll_rt_bar_bar", "flag only: both flags in VRAM (BAR)", Mem.Bar, Mem.Bar, false, false),
            ("poll_rt_host_host", "flag only: both flags in cached system RAM", Mem.Host, Mem.Host, false, false),
            ("poll_rt_hostuc_host", "flag only: CPU flag in uncached system RAM, GPU flag in system RAM", Mem.HostUncached, Mem.Host, false, false),
            ("poll_rt8k_bar_host", "8 KB payload + flag in VRAM (BAR), answer in system RAM", Mem.Bar, Mem.Host, true, false),
            ("poll_rt8k_bar_host_coherent", "same, buffers decorated Coherent", Mem.Bar, Mem.Host, true, true),
        };
        foreach (var (key, label, cpuMem, gpuMem, payload, coherent) in tests)
        {
            var inBuf = Alloc(vk, cpuMem, 16384);
            var outBuf = Alloc(vk, gpuMem, 256);
            if (inBuf == null || outBuf == null) { log($"  {label}: no suitable memory type, skipped"); continue; }
            var (pipe, layout, set) = vk.ComputePipeline(SpirV.PollShader(payload, coherent), new[] { inBuf, outBuf });
            IntPtr cb = vk.NewCommandBuffer();
            vk.Begin(cb);
            vk.Dispatch(cb, pipe, layout, set, 1);
            vk.End(cb);
            ulong fence = vk.NewFence();
            try
            {
                PingPong(vk, cb, fence, inBuf, outBuf, 64, payload, out _);  // warm-up: pipeline, caches, clocks
                var samples = PingPong(vk, cb, fence, inBuf, outBuf, iters, payload, out int bad);
                var s = Stats.From(samples.AsSpan(16).ToArray());  // the first waits include the dispatch start
                res[key] = s;
                if (payload && stale != null) stale[key] = bad;
                log($"  {label}: round trip {s.Median:F2} us median, {s.P90:F2} p90, {s.P99:F2} p99, {s.Min:F2} min" +
                    (payload ? $"; stale payload words in {bad} of {iters} answers" : ""));
            }
            catch (Exception e) when (e is TimeoutException or InvalidOperationException)
            {
                log($"  {label}: FAILED, {e.Message}");
            }
        }
        return res;
    }

    static VkBuf Alloc(VkContext vk, Mem m, ulong size) => m switch
    {
        Mem.Bar => vk.CreateBuf(size, Vk.MEM_DEVICE_LOCAL | Vk.MEM_HOST_VISIBLE, 0, Vk.MEM_HOST_COHERENT, map: true),
        Mem.Host => vk.CreateBuf(size, Vk.MEM_HOST_VISIBLE | Vk.MEM_HOST_COHERENT | Vk.MEM_HOST_CACHED, Vk.MEM_DEVICE_LOCAL, 0, map: true),
        _ => vk.CreateBuf(size, Vk.MEM_HOST_VISIBLE | Vk.MEM_HOST_COHERENT, Vk.MEM_DEVICE_LOCAL | Vk.MEM_HOST_CACHED, 0, map: true),
    };

    static double[] PingPong(VkContext vk, IntPtr cb, ulong fence, VkBuf inBuf, VkBuf outBuf, int n, bool payload, out int stale)
    {
        uint* cpu = (uint*)inBuf.Mapped;
        uint* gpu = (uint*)outBuf.Mapped;
        Volatile.Write(ref cpu[0], 0u);
        Volatile.Write(ref cpu[1], (uint)n);
        Volatile.Write(ref cpu[2], MaxPolls);
        for (int k = 0; k < 5; k++) Volatile.Write(ref gpu[k], 0u);
        Thread.MemoryBarrier();
        Vk.Check(vk.Submit(cb, fence), "vkQueueSubmit");

        var state = new LoopState { Cpu = (IntPtr)cpu, Gpu = (IntPtr)gpu, N = n, Payload = payload, Samples = new double[n] };
        string error = null;
        var t = new Thread(() => error = Loop(state)) { Priority = ThreadPriority.Highest, IsBackground = true };
        t.Start();
        t.Join();
        // The shader ends on its own: after the last answer, or when a wait exceeds its poll budget.
        vk.WaitFence(fence, spin: false);
        uint status = Volatile.Read(ref gpu[1]);
        stale = state.Stale;
        if (error != null) throw new TimeoutException(error);
        if (status != 1) throw new InvalidOperationException($"shader status 0x{status:X8}");
        return state.Samples;
    }

    sealed class LoopState { public IntPtr Cpu, Gpu; public int N, Stale; public bool Payload; public double[] Samples; }

    /// <summary>The CPU side: (payload,) raise the flag to i, spin until the GPU echoes i. Returns an error, or null.</summary>
    static string Loop(LoopState s)
    {
        uint* cpu = (uint*)s.Cpu, gpu = (uint*)s.Gpu;
        double tick = 1e6 / Stopwatch.Frequency;
        long timeout = Stopwatch.Frequency / 20;  // 50 ms per wait
        for (uint i = 1; i <= s.N; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            uint seed = i * 2654435761u;
            if (s.Payload)
            {
                uint* p = cpu + 3;
                for (uint k = 0; k < PayloadWords; k++) p[k] = seed + k;
                Thread.MemoryBarrier();  // the payload lands before the flag
            }
            Volatile.Write(ref cpu[0], i);
            Thread.MemoryBarrier();  // drains write-combining buffers when the flag is in VRAM
            int spins = 0;
            while (Volatile.Read(ref gpu[0]) != i)
            {
                if ((++spins & 1023) == 0 && Stopwatch.GetTimestamp() - t0 > timeout)
                    return $"no answer to wait {i} within 50 ms (GPU status 0x{Volatile.Read(ref gpu[1]):X8})";
            }
            s.Samples[i - 1] = (Stopwatch.GetTimestamp() - t0) * tick;
            if (s.Payload && (Volatile.Read(ref gpu[2]) != seed || Volatile.Read(ref gpu[3]) != seed + 1023 || Volatile.Read(ref gpu[4]) != seed + 2047))
                s.Stale++;
        }
        return null;
    }
}
