// Week-1 kill tests for the "defer the correction, not the expert" thesis.
//   KillTests all     [options]   GPU + CPU tests, then the report
//   KillTests gpu|cpu [options]   one half, merged into an existing results.json
//   KillTests report  --out DIR   rebuild the report (picks up llama-probe.json)
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;

namespace KillTests;

static class Program
{
    static readonly JsonSerializerOptions Json = new() { WriteIndented = true, IncludeFields = true, PropertyNameCaseInsensitive = true };

    static int Main(string[] args)
    {
        Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            PrintHelp();
            return 0;
        }
        string cmd = args[0].ToLowerInvariant();
        if (cmd.StartsWith("moe-"))
        {
            MoeOptions mo;
            try { mo = ParseMoe(args.Skip(1).ToArray()); }
            catch (Exception e) { Console.Error.WriteLine(e.Message); PrintHelp(); return 2; }
            try { Process.GetCurrentProcess().PriorityClass = ProcessPriorityClass.AboveNormal; } catch { /* not essential */ }
            try
            {
                return cmd switch
                {
                    "moe-capture" => MoeProbe.Capture(mo, Console.WriteLine),
                    "moe-analyze" => MoeProbe.Analyze(mo, Console.WriteLine),
                    "moe-kl" => MoeProbe.Kl(mo, Console.WriteLine),
                    "moe-hybrid" => MoeEmulate.Hybrid(mo, Console.WriteLine),
                    "moe-emulate" => MoeEmulate.Emulate(mo, Console.WriteLine),
                    "moe-proto" => MoeProto.Run(mo, Console.WriteLine),
                    "moe-kt-bench" => MoeProto.Bench(mo, Console.WriteLine),
                    _ => throw new ArgumentException("Unknown command: " + cmd),
                };
            }
            catch (Exception e)
            {
                Console.Error.WriteLine("error: " + e);
                return 1;
            }
        }
        var opt = new Options();
        try { Parse(args.Skip(1).ToArray(), opt); }
        catch (Exception e) { Console.Error.WriteLine(e.Message); PrintHelp(); return 2; }

        Directory.CreateDirectory(opt.Out);
        string resultsPath = Path.Combine(opt.Out, "results.json");
        if (cmd == "report")
        {
            string baseDir = opt.Base ?? opt.Out;
            string basePath = Path.Combine(baseDir, "results.json");
            if (!File.Exists(basePath)) { Console.Error.WriteLine("No results.json in " + baseDir); return 2; }
            var saved = JsonSerializer.Deserialize<Results>(File.ReadAllText(basePath), Json);
            return WriteReport(saved, opt.Out, baseDir);
        }
        Results res = File.Exists(resultsPath) && cmd != "all"
            ? JsonSerializer.Deserialize<Results>(File.ReadAllText(resultsPath), Json)
            : new Results();
        res.Options = opt;
        if (cmd != "poll" || res.Timestamp == null) res.Timestamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture);
        res.Machine = Environment.MachineName;
        res.CpuName = CpuName();
        res.LogicalCores = Environment.ProcessorCount;
        res.RamGB = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (double)(1L << 30);

        void Log(string s) => Console.WriteLine(s);
        try { Process.GetCurrentProcess().PriorityClass = ProcessPriorityClass.High; } catch { /* not essential */ }

        try
        {
            if (cmd is "all" or "gpu" or "poll" && opt.Gpu)
            {
                Log("GPU tests (Vulkan)");
                using var vk = VkContext.Create(opt.DeviceFilter, opt.DeviceIndex);
                if (cmd != "poll") res.Gpu = VkBench.Run(vk, opt, Log);
                res.Gpu ??= new GpuResults { Device = vk.Name, Api = vk.ApiString };
                Log("In-shader polling: a running shader and the CPU answer each other through mapped flags");
                res.Gpu.PollStale ??= new();
                foreach (var kv in PollBench.Run(vk, Math.Min(opt.Iters, 5000), Log, res.Gpu.PollStale)) res.Gpu.Latency[kv.Key] = kv.Value;
            }
            if (cmd is "all" or "cpu" && opt.Cpu)
            {
                Log("CPU tests");
                res.Cpu = new CpuResults { ExpertBytes = opt.ExpertBytes };
                int maxT = Environment.ProcessorCount;
                int[] threads = new[] { 1, 2, 4, 6, 8, 12, 16 }.Where(t => t <= maxT).ToArray();
                res.Cpu.Dram = CpuBench.DramRead(opt.DramMB * 1024 * 1024, threads, 3, Log);
                int[] workers = new[] { 2, 4, 6, 8 }.Where(w => w < maxT).ToArray();
                res.Cpu.Jobs = CpuBench.ExpertJobs(opt.PoolMB * 1024 * 1024, opt.ExpertBytes, new[] { 0, 1, 2, 3, 4, 8 }, workers, opt.Iters, Log);
            }
            if (cmd is not ("all" or "gpu" or "cpu" or "poll"))
            {
                Console.Error.WriteLine("Unknown command: " + cmd);
                PrintHelp();
                return 2;
            }
        }
        catch (DllNotFoundException)
        {
            Console.Error.WriteLine("vulkan-1.dll not found: install or update the GPU driver.");
            return 3;
        }

        File.WriteAllText(resultsPath, JsonSerializer.Serialize(res, Json));
        Console.WriteLine();
        Console.WriteLine("Wrote " + Path.GetFullPath(resultsPath));
        return WriteReport(res, opt.Out, opt.Out);
    }

    /// <summary>Builds killtests-report.md in outDir from results plus any probe files in outDir or baseDir.</summary>
    static int WriteReport(Results res, string outDir, string baseDir)
    {
        T Load<T>(string name) where T : class
        {
            foreach (string dir in new[] { outDir, baseDir }.Distinct())
            {
                string p = Path.Combine(dir, name);
                if (!File.Exists(p)) continue;
                try { return JsonSerializer.Deserialize<T>(File.ReadAllText(p), MoeProbe.Json); }
                catch (Exception e) { Console.Error.WriteLine($"Ignoring unreadable {p}: {e.Message}"); }
            }
            return null;
        }
        var probe = Load<LlamaProbe>("llama-probe.json");
        var moe = Load<MoeResults>("moe-probe.json");
        // Every moe-speed*.json in the folder, oldest first; a later run of the same name replaces an earlier one.
        MoeSpeed speed = null;
        var byName = new Dictionary<string, MoeSpeedRun>();
        foreach (string p in Directory.GetFiles(outDir, "moe-speed*.json").OrderBy(File.GetLastWriteTimeUtc))
        {
            try
            {
                var s = JsonSerializer.Deserialize<MoeSpeed>(File.ReadAllText(p), MoeProbe.Json);
                if (s == null) continue;
                foreach (var r in s.Runs) byName[r.Name] = r;
                speed = s;
            }
            catch (Exception e) { Console.Error.WriteLine($"Ignoring unreadable {p}: {e.Message}"); }
        }
        if (speed != null)
        {
            static (int, int, string) Key(string n)
            {
                var m = System.Text.RegularExpressions.Regex.Match(n, @"-(\d+)");
                int num = m.Success ? int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture) : -1;
                return (n.StartsWith("coarse") ? 0 : 1, num, n);
            }
            speed.Runs = byName.Values.OrderBy(r => Key(r.Name)).ToList();
        }
        var emu = Load<EmuResults>("moe-emulate.json");
        string reportPath = Path.Combine(outDir, "killtests-report.md");
        File.WriteAllText(reportPath, Report.Build(res, probe, moe, speed, emu));
        Console.WriteLine("Wrote " + Path.GetFullPath(reportPath));
        return 0;
    }

    static void Parse(string[] a, Options o)
    {
        for (int i = 0; i < a.Length; i++)
        {
            string Next() => i + 1 < a.Length ? a[++i] : throw new ArgumentException("Missing value for " + a[i]);
            switch (a[i])
            {
                case "--out": o.Out = Next(); break;
                case "--base": o.Base = Next(); break;
                case "--iters": o.Iters = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--device": o.DeviceFilter = Next(); break;
                case "--device-index": o.DeviceIndex = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--expert-bytes": o.ExpertBytes = long.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--pcie-mb": o.PcieMB = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--dram-mb": o.DramMB = long.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--pool-mb": o.PoolMB = long.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--layers": o.Layers = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--r": o.R = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--coarse-gb": o.CoarseGBPerToken = double.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--skip-gpu": o.Gpu = false; break;
                case "--skip-cpu": o.Cpu = false; break;
                case "--quick": o.Iters = 400; o.DramMB = 1024; o.PcieMB = 128; o.PoolMB = 512; break;
                default: throw new ArgumentException("Unknown option " + a[i]);
            }
        }
        if (o.Iters < 50) throw new ArgumentException("--iters must be at least 50");
        if (o.R < 1 || o.R > 8) throw new ArgumentException("--r must be between 1 and 8");
    }

    static MoeOptions ParseMoe(string[] a)
    {
        var o = new MoeOptions();
        for (int i = 0; i < a.Length; i++)
        {
            string Next() => i + 1 < a.Length ? a[++i] : throw new ArgumentException("Missing value for " + a[i]);
            int NextInt() => int.Parse(Next(), CultureInfo.InvariantCulture);
            switch (a[i])
            {
                case "--engine": o.Engine = Next(); break;
                case "--model": o.Model = Next(); break;
                case "--coarse": o.Coarse = Next(); break;
                case "--work": o.Work = Next(); break;
                case "--out": o.Out = Next(); break;
                case "--corpus": o.Corpus.Add(Next()); break;
                case "--max-doc-tokens": o.MaxDocTokens = NextInt(); break;
                case "--chat-tokens": o.ChatTokens = NextInt(); break;
                case "--threads": o.Threads = NextInt(); break;
                case "--validate": o.Validate = NextInt(); break;
                case "--top-k": o.TopK = NextInt(); break;
                case "--hybrid-out": o.HybridOut = Next(); break;
                case "--configs": o.Configs = Next(); break;
                case "--ncmoe": o.NCpuMoe = NextInt(); break;
                case "--kt-threads": o.KtThreads = NextInt(); break;
                case "--steps": o.Steps = NextInt(); break;
                case "--docs": o.Docs = NextInt(); break;
                case "--sweep": o.Sweep = Next(); break;
                case "--prefix": o.Prefix = NextInt(); break;
                case "--prefix-chunk": o.PrefixChunk = NextInt(); break;
                case "--logits-only": o.LogitsOnly = true; break;
                case "--score-at": o.ScoreAt.AddRange(Next().Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(s => int.Parse(s, CultureInfo.InvariantCulture))); break;
                case "--score-len": o.ScoreLen = NextInt(); break;
                case "--load-mode":
                    o.LoadMode = Next() switch
                    {
                        "none" => 0, "mmap" => 1, "dio" => 4,
                        var v => throw new ArgumentException("--load-mode wants none, mmap or dio, not " + v),
                    };
                    break;
                default: throw new ArgumentException("Unknown option " + a[i]);
            }
        }
        o.Work ??= o.Out;
        return o;
    }

    static string CpuName()
    {
        try
        {
            var v = Microsoft.Win32.Registry.GetValue(@"HKEY_LOCAL_MACHINE\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString", "");
            return v?.ToString().Trim() ?? "";
        }
        catch { return ""; }
    }

    static void PrintHelp()
    {
        Console.WriteLine("""
            KillTests <all|gpu|cpu|poll|report> [options]
              poll                 only the in-shader polling round trips, merged into --out's results.json
              --out DIR            results folder (default: results)
              --iters N            samples per latency test (default 2000)
              --device NAME        Vulkan device name filter (default B580)
              --device-index I     pick a Vulkan device by index instead
              --expert-bytes B     bytes per Q4 expert (default 1926758, Qwen3.5-35B-A3B estimate)
              --layers N           MoE layers for the per-token estimate (default 40)
              --r N                critical experts per layer corrected on the CPU (default 2)
              --coarse-gb G        GPU weight GB per token of the coarse design (default 1.66)
              --pcie-mb M          size of the PCIe bandwidth copies (default 256)
              --dram-mb M          size of the DRAM bandwidth buffer (default 2048)
              --pool-mb M          expert pool for the CPU job test (default 1024)
              --quick              fewer samples and smaller buffers
              --skip-gpu / --skip-cpu

            KillTests moe-capture --model Q4.gguf --corpus FILE [--corpus FILE ...] --work DIR --out DIR
            KillTests moe-analyze --model Q4.gguf --coarse COARSE.gguf --work DIR --out DIR
            KillTests moe-kl      --coarse COARSE.gguf --work DIR --out DIR
            KillTests moe-hybrid  --model Q4.gguf --coarse COARSE.gguf --hybrid-out HYBRID.gguf
            KillTests moe-emulate --model Q4.gguf --coarse HYBRID.gguf --work DIR --out DIR [--configs r:L,...]
              moe-hybrid writes Q4.gguf with COARSE.gguf's routed experts; moe-emulate runs it with lagged top-r
              corrections from the Q4 experts and scores each r:L by KL against the capture in --work
              --engine DIR         folder with llama.dll (default: newest LM Studio Vulkan engine)
              --max-doc-tokens N   tokens kept per corpus file (default 1024)
              --chat-tokens N      tokens generated for a corpus file named chat*.txt (default 512)
              --threads N          CPU threads for llama.cpp (default 8)
              --validate N         tokens checked against llama.cpp's own expert outputs (default 64)
              --top-k K            reference logits kept per position for the KL estimate (default 40)
            """);
    }
}
