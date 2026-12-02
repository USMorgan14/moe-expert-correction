// GPU-side kill tests: how long a CPU<->GPU hand-off of an 8 KB activation
// takes on this machine, and how fast weights move over the PCIe link.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

namespace KillTests;

static unsafe class VkBench
{
    const ulong Small = 8192; // one 2048-float activation vector, the per-layer hand-off size

    static double Us(long t0, long t1) => (t1 - t0) * 1e6 / Stopwatch.Frequency;

    public static GpuResults Run(VkContext vk, Options opt, Action<string> log)
    {
        var r = new GpuResults
        {
            Device = vk.Name,
            Api = vk.ApiString,
            DriverVersionRaw = vk.DriverVersion,
            VendorId = vk.VendorId,
            DeviceId = vk.DeviceId,
            QueueFamily = vk.Family,
            QueueFlags = vk.FamilyFlags,
            ExpertBytes = opt.ExpertBytes,
        };
        for (int i = 0; i < vk.MemTypes.Count; i++) r.MemoryTypes.Add(new MemTypeInfo { Index = i, Flags = vk.MemTypes[i].flags, Heap = vk.MemTypes[i].heap });
        for (int i = 0; i < vk.Heaps.Count; i++) r.Heaps.Add(new HeapInfo { Index = i, SizeGB = vk.Heaps[i].size / 1e9, Flags = vk.Heaps[i].flags });

        // A CPU-mappable, device-local memory type whose heap covers most of VRAM means Resizable BAR is on.
        double vramGB = 0, barGB = 0;
        foreach (var h in vk.Heaps) if ((h.flags & 1) != 0) vramGB = Math.Max(vramGB, h.size / 1e9);
        foreach (var t in vk.MemTypes)
            if ((t.flags & (Vk.MEM_DEVICE_LOCAL | Vk.MEM_HOST_VISIBLE)) == (Vk.MEM_DEVICE_LOCAL | Vk.MEM_HOST_VISIBLE))
                barGB = Math.Max(barGB, vk.Heaps[(int)t.heap].size / 1e9);
        r.VramHeapGB = vramGB;
        r.BarHeapGB = barGB;
        r.ResizableBar = barGB > 1.0;

        log($"  device: {vk.Name} (Vulkan {vk.ApiString}), queue family {vk.Family}, flags 0x{vk.FamilyFlags:X}");
        log($"  VRAM heap {vramGB:F1} GB; CPU-visible VRAM {barGB:F2} GB -> Resizable BAR {(r.ResizableBar ? "ON" : "OFF")}");

        uint DL = Vk.MEM_DEVICE_LOCAL, HV = Vk.MEM_HOST_VISIBLE, HC = Vk.MEM_HOST_COHERENT, CA = Vk.MEM_HOST_CACHED;
        VkBuf devX = vk.CreateBuf(Small, DL, HV, 0, false) ?? vk.CreateBuf(Small, DL, 0, 0, false);
        VkBuf devY = vk.CreateBuf(Small, DL, HV, 0, false) ?? vk.CreateBuf(Small, DL, 0, 0, false);
        VkBuf hostX = vk.CreateBuf(Small, HV | HC, DL, CA, true) ?? vk.CreateBuf(Small, HV | HC, 0, CA, true);
        VkBuf hostY = vk.CreateBuf(Small, HV | HC, DL, 0, true) ?? vk.CreateBuf(Small, HV | HC, 0, 0, true);
        VkBuf flag = vk.CreateBuf(256, HV | HC, DL, CA, true) ?? vk.CreateBuf(256, HV | HC, 0, CA, true);
        VkBuf bar = vk.CreateBuf(Small, DL | HV, 0, HC, true);
        if (devX == null || devY == null || hostX == null || hostY == null || flag == null)
            throw new InvalidOperationException("Could not allocate the small test buffers.");

        // A trivial but non-empty batch: drivers may complete empty submissions without touching the GPU.
        IntPtr cbTiny = vk.NewCommandBuffer(); vk.Begin(cbTiny);
        uint tinyVal = 7;
        vk.CmdUpdateBuffer(cbTiny, devX.Handle, 0, 4, &tinyVal);
        vk.End(cbTiny);

        // 64 batches that each write their index into a host-visible flag, for the pipelined test.
        const int Chain = 64;
        var chain = new IntPtr[Chain];
        for (int i = 0; i < Chain; i++)
        {
            chain[i] = vk.NewCommandBuffer(); vk.Begin(chain[i]);
            uint v = (uint)(i + 1);
            vk.CmdUpdateBuffer(chain[i], flag.Handle, 0, 4, &v);
            vk.Barrier(chain[i], Vk.STAGE_TRANSFER, Vk.STAGE_HOST, Vk.ACCESS_TRANSFER_WRITE, Vk.ACCESS_HOST_READ);
            vk.End(chain[i]);
        }

        IntPtr cbD2H = vk.NewCommandBuffer(); vk.Begin(cbD2H);
        vk.Copy(cbD2H, devX, hostX, Small);
        vk.Barrier(cbD2H, Vk.STAGE_TRANSFER, Vk.STAGE_HOST, Vk.ACCESS_TRANSFER_WRITE, Vk.ACCESS_HOST_READ);
        vk.End(cbD2H);

        IntPtr cbH2D = vk.NewCommandBuffer(); vk.Begin(cbH2D);
        vk.Copy(cbH2D, hostY, devY, Small);
        vk.End(cbH2D);

        IntPtr cbNotify = vk.NewCommandBuffer(); vk.Begin(cbNotify);
        uint one = 1;
        vk.CmdUpdateBuffer(cbNotify, flag.Handle, 0, 4, &one);
        vk.Barrier(cbNotify, Vk.STAGE_TRANSFER, Vk.STAGE_HOST, Vk.ACCESS_TRANSFER_WRITE, Vk.ACCESS_HOST_READ);
        vk.End(cbNotify);

        const int Depth = 4;
        var ring = new IntPtr[Depth];
        for (int i = 0; i < Depth; i++)
        {
            ring[i] = vk.NewCommandBuffer(); vk.Begin(ring[i]);
            vk.Copy(ring[i], hostY, devY, Small);  // GPU consumes the CPU's result...
            vk.Copy(ring[i], devX, hostX, Small);  // ...and hands the next activation back
            vk.Barrier(ring[i], Vk.STAGE_TRANSFER, Vk.STAGE_HOST, Vk.ACCESS_TRANSFER_WRITE, Vk.ACCESS_HOST_READ);
            vk.End(ring[i]);
        }

        ulong fence = vk.NewFence();
        int warm = Math.Min(200, opt.Iters / 5), n = opt.Iters;

        // 1) One-way: submit a trivial batch and see it complete.
        r.Latency["fence_oneway_block"] = OneWay(vk, cbTiny, fence, warm, n, spin: false);
        r.Latency["fence_oneway_spin"] = OneWay(vk, cbTiny, fence, warm, n, spin: true);
        log($"  one-way submit->fence: blocking {r.Latency["fence_oneway_block"].Median:F1} us, spinning {r.Latency["fence_oneway_spin"].Median:F1} us (median)");

        // 2) GPU->CPU notification by polling a flag the GPU writes into host memory (no driver wait).
        r.Latency["notify_poll"] = NotifyPoll(vk, cbNotify, flag, fence, warm, n);
        log($"  GPU->CPU notify via host-memory poll: {r.Latency["notify_poll"].Median:F1} us");

        // 2b) Same flag writes, 64 batches submitted back to back: cold latency vs spacing once the queue is busy.
        var (firstUs, gapUs) = PipelinedNotify(vk, chain, flag, fence, reps: Math.Max(10, n / 100));
        r.Latency["pipelined_first"] = firstUs;
        r.Latency["pipelined_gap"] = gapUs;
        log($"  64 back-to-back batches: first lands after {firstUs.Median:F1} us, then one every {gapUs.Median:F1} us");

        // 3) Synchronous round trip the way a split graph does it: GPU->CPU copy, wait, CPU touches data, CPU->GPU copy, wait.
        r.Latency["sync_roundtrip_block"] = SyncRoundTrip(vk, cbD2H, cbH2D, hostX, hostY, fence, warm, n, spin: false);
        r.Latency["sync_roundtrip_spin"] = SyncRoundTrip(vk, cbD2H, cbH2D, hostX, hostY, fence, warm, n, spin: true);
        log($"  synchronous 8 KB round trip: blocking {r.Latency["sync_roundtrip_block"].Median:F1} us, spinning {r.Latency["sync_roundtrip_spin"].Median:F1} us");

        // 4) Pre-submitted work gated by a host-signaled timeline semaphore: host signal -> GPU runs -> host sees it.
        r.Latency["timeline_pingpong_spin"] = TimelinePingPong(vk, ring, warm, n, spin: true);
        r.Latency["timeline_pingpong_block"] = TimelinePingPong(vk, ring, warm, n, spin: false);
        log($"  timeline ping-pong (pre-submitted): spinning {r.Latency["timeline_pingpong_spin"].Median:F1} us, blocking {r.Latency["timeline_pingpong_block"].Median:F1} us");

        // 5) Cost of a single vkQueueSubmit call.
        r.Latency["submit_call"] = SubmitCost(vk, cbTiny, warm, n);
        log($"  vkQueueSubmit call: {r.Latency["submit_call"].Median:F1} us");

        // 6) CPU writing 8 KB straight into CPU-visible VRAM (needs a BAR-mapped memory type).
        if (bar != null)
        {
            r.Latency["bar_write_8k"] = BarWrite(bar, warm, n);
            log($"  CPU write of 8 KB into mapped VRAM: {r.Latency["bar_write_8k"].Median:F2} us");
        }

        // PCIe bandwidth with large copies, and the upload time of one expert.
        Pcie(vk, opt, r, log);
        return r;
    }

    static Stats OneWay(VkContext vk, IntPtr cb, ulong fence, int warm, int n, bool spin)
    {
        var xs = new double[n];
        for (int i = 0; i < warm + n; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            Vk.Check(vk.Submit(cb, fence), "vkQueueSubmit");
            vk.WaitFence(fence, spin);
            long t1 = Stopwatch.GetTimestamp();
            if (i >= warm) xs[i - warm] = Us(t0, t1);
        }
        return Stats.From(xs);
    }

    static Stats NotifyPoll(VkContext vk, IntPtr cbNotify, VkBuf flag, ulong fence, int warm, int n)
    {
        var xs = new double[n];
        int* f = (int*)flag.Mapped;
        for (int i = 0; i < warm + n; i++)
        {
            Volatile.Write(ref *f, 0);
            Thread.MemoryBarrier();
            long t0 = Stopwatch.GetTimestamp();
            Vk.Check(vk.Submit(cbNotify, fence), "vkQueueSubmit");
            while (Volatile.Read(ref *f) != 1) { }
            long t1 = Stopwatch.GetTimestamp();
            vk.WaitFence(fence, spin: true); // recycle the fence outside the timed window
            if (i >= warm) xs[i - warm] = Us(t0, t1);
        }
        return Stats.From(xs);
    }

    static (Stats first, Stats gap) PipelinedNotify(VkContext vk, IntPtr[] chain, VkBuf flag, ulong fence, int reps)
    {
        int* f = (int*)flag.Mapped;
        int m = chain.Length;
        var firsts = new double[reps];
        var gaps = new double[reps];
        var seen = new long[m + 1];
        for (int rep = 0; rep < reps + 2; rep++)
        {
            Volatile.Write(ref *f, 0);
            Thread.MemoryBarrier();
            long t0 = Stopwatch.GetTimestamp();
            for (int i = 0; i < m; i++) Vk.Check(vk.Submit(chain[i], i == m - 1 ? fence : 0), "vkQueueSubmit");
            int last = 0;
            while (last < m)
            {
                int v = Volatile.Read(ref *f);
                if (v != last) { long now = Stopwatch.GetTimestamp(); for (int k = last + 1; k <= v; k++) seen[k] = now; last = v; }
            }
            vk.WaitFence(fence, spin: true);
            if (rep >= 2)
            {
                firsts[rep - 2] = Us(t0, seen[1]);
                gaps[rep - 2] = Us(seen[1], seen[m]) / (m - 1);
            }
        }
        return (Stats.From(firsts), Stats.From(gaps));
    }

    static Stats SyncRoundTrip(VkContext vk, IntPtr cbD2H, IntPtr cbH2D, VkBuf hostX, VkBuf hostY, ulong fence, int warm, int n, bool spin)
    {
        var xs = new double[n];
        ulong sink = 0;
        ulong* hx = (ulong*)hostX.Mapped, hy = (ulong*)hostY.Mapped;
        int words = (int)(Small / 8);
        for (int i = 0; i < warm + n; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            Vk.Check(vk.Submit(cbD2H, fence), "vkQueueSubmit");
            vk.WaitFence(fence, spin);
            for (int w = 0; w < words; w++) sink += hx[w];          // CPU reads the activation
            for (int w = 0; w < words; w++) hy[w] = sink + (ulong)w; // and writes its result
            Vk.Check(vk.Submit(cbH2D, fence), "vkQueueSubmit");
            vk.WaitFence(fence, spin);
            long t1 = Stopwatch.GetTimestamp();
            if (i >= warm) xs[i - warm] = Us(t0, t1);
        }
        GC.KeepAlive(sink);
        return Stats.From(xs);
    }

    sealed class Submitter
    {
        public VkContext Vk; public IntPtr[] Ring; public ulong SemHost, SemGpu; public int Total; public long Completed;
        public Exception Error;
        public void Run()
        {
            try
            {
                int depth = Ring.Length;
                for (int k = 1; k <= Total; k++)
                {
                    // Reuse a ring slot only after its previous iteration finished.
                    while (k - Volatile.Read(ref Completed) > depth) Thread.SpinWait(8);
                    KillTests.Vk.Check(Vk.Submit(Ring[(k - 1) % depth], 0, SemHost, (ulong)k, SemGpu, (ulong)k), "vkQueueSubmit(timeline)");
                }
            }
            catch (Exception e) { Error = e; }
        }
    }

    static Stats TimelinePingPong(VkContext vk, IntPtr[] ring, int warm, int n, bool spin)
    {
        ulong sHost = vk.NewTimeline(0), sGpu = vk.NewTimeline(0);
        int total = warm + n;
        var sub = new Submitter { Vk = vk, Ring = ring, SemHost = sHost, SemGpu = sGpu, Total = total };
        var th = new Thread(sub.Run) { IsBackground = true, Name = "submitter" };
        th.Start();
        var xs = new double[n];
        for (int k = 1; k <= total; k++)
        {
            long t0 = Stopwatch.GetTimestamp();
            vk.Signal(sHost, (ulong)k);
            if (spin) { while (vk.Counter(sGpu) < (ulong)k) { if (sub.Error != null) throw sub.Error; } }
            else vk.WaitTimeline(sGpu, (ulong)k);
            long t1 = Stopwatch.GetTimestamp();
            Volatile.Write(ref sub.Completed, k);
            if (k > warm) xs[k - warm - 1] = Us(t0, t1);
        }
        th.Join();
        if (sub.Error != null) throw sub.Error;
        vk.QueueWaitIdle(vk.Queue);
        return Stats.From(xs);
    }

    static Stats SubmitCost(VkContext vk, IntPtr cb, int warm, int n)
    {
        var xs = new double[n];
        for (int i = 0; i < warm + n; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            Vk.Check(vk.Submit(cb, 0), "vkQueueSubmit");
            long t1 = Stopwatch.GetTimestamp();
            if (i >= warm) xs[i - warm] = Us(t0, t1);
            if ((i & 255) == 255) vk.QueueWaitIdle(vk.Queue);
        }
        vk.QueueWaitIdle(vk.Queue);
        return Stats.From(xs);
    }

    static Stats BarWrite(VkBuf bar, int warm, int n)
    {
        byte* src = (byte*)NativeMemory.AlignedAlloc((nuint)Small, 64);
        for (int i = 0; i < (int)Small; i++) src[i] = (byte)i;
        var xs = new double[n];
        for (int i = 0; i < warm + n; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            Buffer.MemoryCopy(src, bar.Mapped, Small, Small);
            Thread.MemoryBarrier(); // drain write-combining buffers so the write has left the CPU
            long t1 = Stopwatch.GetTimestamp();
            if (i >= warm) xs[i - warm] = Us(t0, t1);
        }
        NativeMemory.AlignedFree(src);
        return Stats.From(xs);
    }

    static void Pcie(VkContext vk, Options opt, GpuResults r, Action<string> log)
    {
        ulong big = (ulong)opt.PcieMB * 1024 * 1024;
        uint DL = Vk.MEM_DEVICE_LOCAL, HV = Vk.MEM_HOST_VISIBLE, HC = Vk.MEM_HOST_COHERENT, CA = Vk.MEM_HOST_CACHED;
        VkBuf hostUp = vk.CreateBuf(big, HV | HC, DL, 0, true);
        VkBuf hostDown = vk.CreateBuf(big, HV | HC, DL, CA, true);
        VkBuf devBig = vk.CreateBuf(big, DL, HV, 0, false) ?? vk.CreateBuf(big, DL, 0, 0, false);
        if (hostUp == null || hostDown == null || devBig == null)
        {
            log("  PCIe test skipped: could not allocate the large buffers.");
            return;
        }
        for (ulong off = 0; off < big; off += 4096) hostUp.Mapped[off] = (byte)off; // fault in the pages

        IntPtr cbUp = vk.NewCommandBuffer(); vk.Begin(cbUp); vk.Copy(cbUp, hostUp, devBig, big); vk.End(cbUp);
        IntPtr cbDown = vk.NewCommandBuffer(); vk.Begin(cbDown); vk.Copy(cbDown, devBig, hostDown, big);
        vk.Barrier(cbDown, Vk.STAGE_TRANSFER, Vk.STAGE_HOST, Vk.ACCESS_TRANSFER_WRITE, Vk.ACCESS_HOST_READ); vk.End(cbDown);
        ulong expert = (ulong)opt.ExpertBytes;
        IntPtr cbExpert = vk.NewCommandBuffer(); vk.Begin(cbExpert); vk.Copy(cbExpert, hostUp, devBig, expert); vk.End(cbExpert);
        ulong fence = vk.NewFence();

        double Bandwidth(IntPtr cb)
        {
            var ts = new double[7];
            for (int i = 0; i < 8; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                Vk.Check(vk.Submit(cb, fence), "vkQueueSubmit");
                vk.WaitFence(fence, spin: false);
                long t1 = Stopwatch.GetTimestamp();
                if (i > 0) ts[i - 1] = Us(t0, t1);
            }
            Array.Sort(ts);
            return big / (ts[ts.Length / 2] * 1e-6) / 1e9;
        }

        r.H2DGBs = Bandwidth(cbUp);
        r.D2HGBs = Bandwidth(cbDown);
        log($"  PCIe copy, {opt.PcieMB} MB: host->GPU {r.H2DGBs:F2} GB/s, GPU->host {r.D2HGBs:F2} GB/s");

        var xs = new double[300];
        for (int i = 0; i < 330; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            Vk.Check(vk.Submit(cbExpert, fence), "vkQueueSubmit");
            vk.WaitFence(fence, spin: true);
            long t1 = Stopwatch.GetTimestamp();
            if (i >= 30) xs[i - 30] = Us(t0, t1);
        }
        r.ExpertUploadUs = Stats.From(xs);
        log($"  upload of one {expert / 1e6:F2} MB expert: {r.ExpertUploadUs.Median:F0} us (submit to fence, median)");

        VkBuf barBig = vk.CreateBuf(big, DL | HV, 0, HC, true);
        if (barBig != null)
        {
            byte* src = (byte*)NativeMemory.AlignedAlloc((nuint)big, 4096);
            for (ulong off = 0; off < big; off += 4096) src[off] = (byte)off;
            Buffer.MemoryCopy(src, barBig.Mapped, big, big);
            double best = double.MaxValue;
            for (int i = 0; i < 3; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                Buffer.MemoryCopy(src, barBig.Mapped, big, big);
                Thread.MemoryBarrier();
                long t1 = Stopwatch.GetTimestamp();
                best = Math.Min(best, Us(t0, t1));
            }
            NativeMemory.AlignedFree(src);
            r.BarWriteGBs = big / (best * 1e-6) / 1e9;
            log($"  CPU memcpy into mapped VRAM: {r.BarWriteGBs:F2} GB/s");
        }
        else
        {
            log("  CPU memcpy into mapped VRAM: skipped (no large CPU-visible VRAM allocation possible)");
        }
    }
}
