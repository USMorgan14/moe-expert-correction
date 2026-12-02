// CPU-side kill tests: achieved DRAM read bandwidth, and how long a pool of
// spinning worker threads takes to stream r experts' weights for one layer.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading;

namespace KillTests;

static unsafe class CpuBench
{
    static double Us(long t0, long t1) => (t1 - t0) * 1e6 / Stopwatch.Frequency;

    /// <summary>Streams n bytes with 256-bit loads; returns a value so the loads cannot be elided.</summary>
    public static ulong ReadAvx(byte* p, long n)
    {
        Vector256<ulong> a0 = default, a1 = default, a2 = default, a3 = default;
        long i = 0;
        for (; i + 128 <= n; i += 128)
        {
            a0 ^= Vector256.Load((ulong*)(p + i));
            a1 ^= Vector256.Load((ulong*)(p + i + 32));
            a2 ^= Vector256.Load((ulong*)(p + i + 64));
            a3 ^= Vector256.Load((ulong*)(p + i + 96));
        }
        var a = a0 ^ a1 ^ a2 ^ a3;
        return a.GetElement(0) ^ a.GetElement(1) ^ a.GetElement(2) ^ a.GetElement(3);
    }

    sealed class ReadTask { public nint Ptr; public long Len; public long End; public ulong Sink; }
    static volatile bool s_go;
    static int s_ready;

    static void ReadThread(object o)
    {
        var t = (ReadTask)o;
        Interlocked.Increment(ref s_ready);
        while (!s_go) Thread.SpinWait(1);
        t.Sink = ReadAvx((byte*)t.Ptr, t.Len);
        t.End = Stopwatch.GetTimestamp();
    }

    public static List<DramPoint> DramRead(long bytes, int[] threadCounts, int reps, Action<string> log)
    {
        var results = new List<DramPoint>();
        byte* buf = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 4096);
        try
        {
            for (long off = 0; off < bytes; off += 1 << 20)
                NativeMemory.Fill(buf + off, (nuint)Math.Min(1L << 20, bytes - off), (byte)(off >> 20));
            foreach (int T in threadCounts)
            {
                double best = 0;
                long chunk = (bytes / T) & ~4095L;
                for (int rep = 0; rep < reps; rep++)
                {
                    s_go = false; s_ready = 0;
                    var tasks = new ReadTask[T];
                    var threads = new Thread[T];
                    for (int i = 0; i < T; i++)
                    {
                        tasks[i] = new ReadTask { Ptr = (nint)(buf + i * chunk), Len = chunk };
                        threads[i] = new Thread(ReadThread) { IsBackground = true };
                        threads[i].Start(tasks[i]);
                    }
                    while (Volatile.Read(ref s_ready) < T) Thread.SpinWait(1);
                    long t0 = Stopwatch.GetTimestamp();
                    s_go = true;
                    long end = 0;
                    for (int i = 0; i < T; i++) { threads[i].Join(); end = Math.Max(end, tasks[i].End); }
                    double gbs = chunk * (double)T / (Us(t0, end) * 1e-6) / 1e9;
                    best = Math.Max(best, gbs);
                }
                results.Add(new DramPoint { Threads = T, GBs = best });
                log($"  DRAM read, {T,2} threads: {best:F1} GB/s");
            }
        }
        finally { NativeMemory.AlignedFree(buf); }
        return results;
    }

    /// <summary>
    /// W spinning workers (like llama.cpp's polling thread pool) split each job: stream r
    /// randomly chosen experts of expertBytes each. Measures post-to-done latency per job.
    /// </summary>
    sealed class SpinPool : IDisposable
    {
        readonly int _w;
        readonly Thread[] _threads;
        readonly nint _pool;
        readonly long _stride, _expertBytes;
        readonly int[] _idx = new int[64];
        readonly ulong[] _sinks;
        long _seq;
        int _done, _r;
        volatile bool _stop;

        public SpinPool(int workers, nint pool, long stride, long expertBytes)
        {
            _w = workers; _pool = pool; _stride = stride; _expertBytes = expertBytes;
            _sinks = new ulong[workers * 8];
            _threads = new Thread[workers];
            for (int i = 0; i < workers; i++)
            {
                _threads[i] = new Thread(Worker) { IsBackground = true, Priority = ThreadPriority.AboveNormal };
                _threads[i].Start(i);
            }
        }

        void Worker(object o)
        {
            int id = (int)o;
            long seen = 0;
            while (true)
            {
                long s = Volatile.Read(ref _seq);
                if (s == seen)
                {
                    if (_stop) return;
                    Thread.SpinWait(1);
                    continue;
                }
                seen = s;
                int r = _r;
                ulong acc = 0;
                long a = (_expertBytes * id / _w) & ~127L;
                long b = id == _w - 1 ? _expertBytes : (_expertBytes * (id + 1) / _w) & ~127L;
                for (int j = 0; j < r; j++)
                {
                    byte* e = (byte*)_pool + _idx[j] * _stride;
                    acc ^= ReadAvx(e + a, b - a);
                }
                _sinks[id * 8] ^= acc;
                Interlocked.Increment(ref _done);
            }
        }

        public double Run(int r, int[] idx)
        {
            _r = r;
            for (int j = 0; j < r; j++) _idx[j] = idx[j];
            Volatile.Write(ref _done, 0);
            long t0 = Stopwatch.GetTimestamp();
            Interlocked.Increment(ref _seq);
            while (Volatile.Read(ref _done) < _w) { }
            return Us(t0, Stopwatch.GetTimestamp());
        }

        public void Dispose()
        {
            _stop = true;
            foreach (var t in _threads) t.Join();
        }
    }

    public static List<JobPoint> ExpertJobs(long poolBytes, long expertBytes, int[] rs, int[] workers, int iters, Action<string> log)
    {
        var results = new List<JobPoint>();
        long stride = (expertBytes + 4095) & ~4095L;
        int count = (int)(poolBytes / stride);
        byte* pool = (byte*)NativeMemory.AlignedAlloc((nuint)(count * stride), 4096);
        try
        {
            for (long off = 0; off < count * stride; off += 1 << 20)
                NativeMemory.Fill(pool + off, (nuint)Math.Min(1L << 20, count * stride - off), (byte)(off >> 20));
            var rng = new Random(1234);
            var idx = new int[64];
            foreach (int w in workers)
            {
                using var sp = new SpinPool(w, (nint)pool, stride, expertBytes);
                foreach (int r in rs)
                {
                    int warm = Math.Min(200, iters / 5);
                    var xs = new double[iters];
                    for (int it = 0; it < warm + iters; it++)
                    {
                        for (int j = 0; j < r; j++)
                        {
                            int k;
                            bool dup;
                            do { k = rng.Next(count); dup = false; for (int q = 0; q < j; q++) if (idx[q] == k) dup = true; } while (dup);
                            idx[j] = k;
                        }
                        double us = sp.Run(r, idx);
                        if (it >= warm) xs[it - warm] = us;
                    }
                    var st = Stats.From(xs);
                    double gbs = r == 0 ? 0 : r * expertBytes / (st.Median * 1e-6) / 1e9;
                    results.Add(new JobPoint { R = r, Workers = w, Us = st, EffectiveGBs = gbs });
                    log($"  expert job: r={r}, {w} workers: median {st.Median,7:F1} us, p99 {st.P99,7:F1} us ({gbs:F1} GB/s)");
                }
            }
        }
        finally { NativeMemory.AlignedFree(pool); }
        return results;
    }
}
