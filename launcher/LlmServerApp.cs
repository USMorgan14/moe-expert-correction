// LLM Server.exe: a small window that starts and stops llama-server through run-kt-server.ps1 (in the exe's folder).
// Build: killtests\launcher\build-launcher.ps1 (the C# 5 compiler that ships with Windows, no SDK needed).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("LLM Server")]
[assembly: System.Reflection.AssemblyProduct("LLM Server")]
[assembly: System.Reflection.AssemblyVersion("1.0.0.0")]

static class Program
{
    [System.Runtime.InteropServices.DllImport("user32.dll")]
    static extern bool SetProcessDPIAware();

    [STAThread]
    static void Main()
    {
        try { SetProcessDPIAware(); } catch { }   // sharp text on scaled screens; MainForm scales its layout
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new MainForm());
    }
}

class ModelChoice
{
    public string Name;
    public string Config;     // -Config file, or null for the script's default model (Qwen3.5-35B-A3B)
    public bool CanThink;     // offer "Turn off thinking"
    public bool CanExact = true;   // offer "Exact prompts" (Qwen4 has no exact-Q4 prompt path yet)
    public bool NoCorr;       // the settings file says R = 0: a plain model, never corrected (Gemma 4)
    public bool CanMtp;       // offer "MTP drafts" (the model has an MTP layer: Qwen4)
    public bool Xe;           // xe-serve in WSL (xe-serve\run-xe-serve.ps1), not llama.cpp: its own model files and settings
    public string XeModel;    // xe-serve's model folder in WSL (~/xe-serve-test/models), or null for the script's default (4.17 stock)
    public string Bin;        // the settings file's llama.cpp build, when it is not this folder's (Qwen4)
    public string TwoGpuBin;  // its build on both GPUs, when that differs (Qwen4: release b13525, 19 Dec)
    // for the memory estimate (see MainForm.Estimate): file sizes, CPU layers, layers, per-layer embedding kept in RAM,
    // and the f16 KV cache at 32K tokens
    public double ModelGB, Q4GB, EmbdGB, Kv32kF16GB;
    public double MtpGB;   // the separate MTP head for both GPUs (MtpModel in the settings file), on the second GPU
    public int CpuMoe = 4, Layers = 40;
    public string Fit = "";   // shown after the name, e.g. "[fits, ~10.1 of 11.3 GB free]"
    public override string ToString() { return Fit.Length > 0 ? Name + "   " + Fit : Name; }
}

class GpuInfo
{
    public string Id, Name;   // Vulkan0, "Intel(R) Arc(TM) B580 Graphics"
    public double TotalGB, FreeGB;
}

class GpuChoice
{
    public string Label;
    public List<GpuInfo> Devs = new List<GpuInfo>();   // one card, or two for both; empty: the settings file's device
    public bool Both { get { return Devs.Count == 2; } }
    public override string ToString() { return Label; }
}

class MainForm : Form
{
    readonly string dir = AppDomain.CurrentDomain.BaseDirectory;
    string Script { get { return Path.Combine(dir, "run-kt-server.ps1"); } }
    string XeScript { get { return Path.Combine(dir, "xe-serve", "run-xe-serve.ps1"); } }
    bool xeRun;   // the server this window started is xe-serve
    string IniPath { get { return Path.Combine(dir, "LLM Server.ini"); } }
    string LogPath { get { return Path.Combine(dir, "LLM Server.log"); } }
    string McpPath { get { return Path.Combine(dir, "mcp-search.json"); } }

    ComboBox preset, model, gpu, corr, ctx, cache;
    List<GpuInfo> gpus = new List<GpuInfo>();
    string savedGpu;           // the GPU choice from LLM Server.ini, applied once the GPUs are detected
    bool refreshingFit;
    CheckBox exact, noThink, mtp, web, share;
    Button keyBtn;
    string sharedUrl;          // set while a server this exe started listens on the network
    // the key other devices must send while sharing; kept outside the exe's folder and never written to the log
    static string KeyPath { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "llm-key.txt"); } }
    NumericUpDown exactMin, port;
    Button startBtn, stopBtn, chatBtn, agentBtn;
    bool applyingPreset;
    Label status;
    TextBox log;
    Timer timer;
    Process ps;
    bool polling, stopping;
    volatile bool userStopped;   // the Stop button or closing the window ended the server, not an error

    static readonly string[] CorrNames = { "r = 3: best quality (default)", "r = 2: about 3% faster", "Off: 2-bit experts only, fastest" };
    static readonly int[] CorrValues = { 3, 2, 0 };
    static readonly string[] CtxNames = { "16K tokens", "32K tokens", "64K tokens", "128K tokens (both GPUs only)" };
    static readonly int[] CtxValues = { 16384, 32768, 65536, 131072 };
    // Auto keeps the server under the ~10 GB the driver lets it hold on a 12 GB card; past that, buffers spill
    // to system memory and decoding drops ~6x (32K f16: 12 tok/s, 32K q8_0: 58 tok/s on the B580, 3 Dec)
    // Auto: f16 up to 16K, q8_0 at 32K, q4_0 at 64K
    static readonly string[] CacheNames = { "Auto (sized to fit)", "f16", "q8_0", "q4_0" };
    // Agent: for Qwen Code and other tool-using programs. Qwen3.5 (lowest KL), r = 3, 64K with a q8_0 cache (4 CPU
    // layers fit; 26 tok/s after a 56K prompt, 2 Dec), thinking off (an agent takes many steps), no exact prompts
    // (each step's new tokens are few: the server reuses the cached prompt), no web search (the agent has its own tools)
    static readonly string[] PresetNames = { "Custom (the settings below)", "Agent: Qwen Code and other tool-using programs (64K)" };
    // Qwen Code's start script, beside this exe or where the setup put it
    string AgentScript
    {
        get
        {
            foreach (var p in new[] { Path.Combine(dir, "Start-QwenCode.ps1"), @"E:\agents\Start-QwenCode.ps1" })
                if (File.Exists(p)) return p;
            return null;
        }
    }
    bool spillChecked;
    // the spill guard (see CheckSpill): automatic step-downs since Start was pressed, the next check while running,
    // checks in a row over the limit, and whether this spill was already reported
    int guardSteps, spillHits;
    DateTime nextSpillCheck;
    bool spillWarned, spillBusy;
    const double SpillLimitMB = 250;   // per GPU; healthy starts showed 40-190 MB, slow ones 280 MB and up

    // The helper: Qwen3.5-9B on the RTX 4060 PC (worker\start-worker.ps1 there, with its own spill guard), started and
    // stopped over SSH ("rtx4060" in ~/.ssh/config, made by worker\ssh-main-pc.ps1). It answers on the LAN with its own
    // key, which ssh-main-pc's setup copied to HelperKeyPath (22 Dec).
    const string HelperHost = "rtx4060", HelperUrl = "http://192.168.8.145:8090", HelperIp = "192.168.8.145";
    const string HelperKeyPath = @"E:\moe-expert-correction\team\worker-key.txt";
    Button helperStart, helperStop, helperKeyBtn, helperChat, helperLogBtn;
    ComboBox helperModel;
    string helperRunning;   // the model file the helper reports (/v1/models), once it is up
    // the helper's models and start-worker.ps1's settings for each (measured on the 4060 PC, 24 Dec): the 9B fits on the
    // GPU; the 35B keeps 24 layers' experts in RAM and leaves that PC ~0.2 GB of RAM, so it needs the whole PC
    static readonly string[] HelperModelNames = {
        "Qwen3.5-9B: fast (~45 tok/s), light, 32K context",
        "Qwen3.6-35B: better code (~32 tok/s), needs the whole PC, 16K context" };
    static readonly string[] HelperModelArgs = {
        "",
        " -ModelFile Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf -CpuMoe 24 -Context 16384 -Ubatch 256 -LoadMode mmap" };
    Label helperStatus;
    int helperTick;
    bool helperPolling, helperBusy;
    // ComfyUI (D:\ComfyUI: PyTorch 2.13 + the ComfyUI-Intel-Arc-XPU add-on, 30 Dec), started hidden with its log in user\.
    // Its venv python.exe starts the base Python as a child, so Stop ends every python.exe whose command line runs main.py
    // on ComfyPort (also one started from its .bat). Closing this window leaves ComfyUI running.
    const string ComfyDir = @"D:\ComfyUI";
    const int ComfyPort = 8188;
    static readonly string[] ComfyGpuNames = { "Arc Pro B50 (16 GB)", "Arc B580 (12 GB, also drives the display)" };
    static readonly string[] ComfyGpuArgs = { "level_zero:1 --reserve-vram 1.5", "level_zero:0 --reserve-vram 2" };
    ComboBox comfyGpu;
    Button comfyStart, comfyStop, comfyOpen, comfyLogBtn;
    Label comfyStatus;
    int comfyTick;
    bool comfyPolling, comfyBusy;
    DateTime comfyStartedAt = DateTime.MinValue;
    static string ComfyLog { get { return Path.Combine(ComfyDir, @"user\llm-server-comfyui.log"); } }

    public MainForm()
    {
        Text = "Local LLM server";
        Font = new Font("Segoe UI", 9f);
        AutoScaleMode = AutoScaleMode.None;
        ClientSize = new Size(620, 620);
        StartPosition = FormStartPosition.CenterScreen;
        try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch { }

        int lx = 14, cx = 150, y = 14, row = 32;
        ClientSize = new Size(700, 620 + 9 * row - 4);
        preset = AddCombo("Preset", lx, cx, y, 360); preset.Items.AddRange(PresetNames); y += row;
        model = AddCombo("Model", lx, cx, y, 520); y += row;
        gpu = AddCombo("GPU", lx, cx, y, 360); gpu.Items.Add(new GpuChoice { Label = "Detecting the GPUs..." }); gpu.SelectedIndex = 0; y += row;
        corr = AddCombo("Corrections", lx, cx, y, 300); corr.Items.AddRange(CorrNames); y += row;
        ctx = AddCombo("Context", lx, cx, y, 120); ctx.Items.AddRange(CtxNames);
        AddLabel("KV cache", 290, y);
        cache = new ComboBox { Left = 360, Top = y, Width = 160, DropDownStyle = ComboBoxStyle.DropDownList };
        cache.Items.AddRange(CacheNames); Controls.Add(cache); y += row;

        exact = new CheckBox { Left = cx, Top = y, AutoSize = true, Text = "Exact prompts (better answers, ~2 s more per message)" };
        Controls.Add(exact); y += row - 6;
        AddLabel("for prompts of at least", cx + 18, y + 2);
        exactMin = new NumericUpDown { Left = cx + 160, Top = y, Width = 64, Minimum = 49, Maximum = 2048, Value = 49 };
        Controls.Add(exactMin);
        AddLabel("tokens", cx + 230, y + 2); y += row - 2;
        noThink = new CheckBox { Left = cx, Top = y, Width = 300, Text = "Turn off thinking" }; Controls.Add(noThink); y += row - 4;
        // Qwen4's own MTP layer drafts the next token, but its 0.75 GB moves 3 more expert layers to the CPU (CpuMoeMtp in the
        // settings file). Against the default 1 CPU layer (4 Dec, B580): corrections off, code +6% and prose -12%; r = 3, both -15%
        mtp = new CheckBox { Left = cx, Top = y, Width = 440, Text = "MTP drafts (Qwen4, corrections off: ~6% faster code, slower prose)" };
        Controls.Add(mtp); y += row - 4;
        web = new CheckBox { Left = cx, Top = y, Width = 360, Text = "Web search tool for the model (DuckDuckGo)" }; Controls.Add(web); y += row;
        AddLabel("Port", lx, y + 2);
        port = new NumericUpDown { Left = cx, Top = y, Width = 80, Minimum = 1024, Maximum = 65535, Value = 8080 };
        Controls.Add(port);
        share = new CheckBox { Left = cx + 95, Top = y, AutoSize = true, Text = "Share on my network (devices need the key)" };
        keyBtn = new Button { Left = cx + 375, Top = y - 3, Width = 90, Height = 26, Text = "Copy key" };
        Controls.Add(share); Controls.Add(keyBtn);
        keyBtn.Click += delegate
        {
            try { Clipboard.SetText(EnsureKey()); AppendLog("The key is on the clipboard (it is kept in " + KeyPath + ")."); }
            catch (Exception e) { AppendLog("Could not copy the key: " + e.Message); }
        };
        y += row + 6;

        // the helper on the RTX 4060 PC. Start goes through WMI (Win32_Process.Create): a process started from the SSH session
        // itself ends with the session. Stop skips its own PowerShell, whose command line also names start-worker.
        AddLabel("Helper (RTX 4060)", lx, y + 6);
        helperModel = new ComboBox { Left = cx, Top = y + 2, Width = 395, DropDownStyle = ComboBoxStyle.DropDownList };
        helperModel.Items.AddRange(HelperModelNames); helperModel.SelectedIndex = 0; Controls.Add(helperModel);
        helperStart = new Button { Left = cx + 400, Top = y, Width = 95, Height = 28, Text = "Start helper" };
        Controls.Add(helperStart);
        y += row;
        helperStop = new Button { Left = cx, Top = y, Width = 95, Height = 28, Text = "Stop helper" };
        helperChat = new Button { Left = cx + 100, Top = y, Width = 95, Height = 28, Text = "Open chat" };
        helperKeyBtn = new Button { Left = cx + 200, Top = y, Width = 95, Height = 28, Text = "Copy key" };
        helperLogBtn = new Button { Left = cx + 300, Top = y, Width = 95, Height = 28, Text = "Helper log" };
        foreach (var b in new[] { helperStop, helperChat, helperKeyBtn, helperLogBtn }) Controls.Add(b);
        y += row + 2;
        helperStatus = new Label { Left = cx, Top = y, Width = 520, Height = 20, ForeColor = Color.Gray, Text = "Helper: checking..." };
        Controls.Add(helperStatus);
        helperModel.SelectedIndexChanged += delegate { SaveSettings(); };
        helperStart.Click += delegate { HelperCommand("start", "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File C:\\llm-worker\\start-worker.ps1 -MainPc " + MainPcIp() + HelperModelArgs[Math.Max(0, helperModel.SelectedIndex)] + "' }; 'started (code ' + $r.ReturnValue + ')'"); };
        helperStop.Click += delegate
        {
            HelperCommand("stop", "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.ProcessId -ne $PID -and $_.CommandLine -match 'start-worker' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }; " +
                "Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like 'C:\\llm-worker\\*' } | Stop-Process -Force; 'stopped'");
        };
        helperLogBtn.Click += delegate { HelperCommand("log", "Get-Content C:\\llm-worker\\worker-guard.log -Tail 12"); };
        helperChat.Click += delegate
        {
            AppendLog("Helper chat: " + HelperUrl + "/ - it asks for the helper's key (Copy key), under Settings. For programs: API " + HelperUrl + "/v1 with that key, model Qwen3.5-9B.");
            Process.Start(HelperUrl + "/");
        };
        helperKeyBtn.Click += delegate
        {
            try { Clipboard.SetText(File.ReadAllText(HelperKeyPath).Trim()); AppendLog("The helper's key is on the clipboard (kept in " + HelperKeyPath + ")."); }
            catch (Exception e) { AppendLog("Could not read the helper's key: " + e.Message); }
        };
        y += row - 6;

        AddLabel("ComfyUI (Arc)", lx, y + 6);
        comfyGpu = new ComboBox { Left = cx, Top = y + 2, Width = 395, DropDownStyle = ComboBoxStyle.DropDownList };
        comfyGpu.Items.AddRange(ComfyGpuNames); comfyGpu.SelectedIndex = 0; Controls.Add(comfyGpu);
        comfyStart = new Button { Left = cx + 400, Top = y, Width = 95, Height = 28, Text = "Start ComfyUI" };
        Controls.Add(comfyStart);
        y += row;
        comfyStop = new Button { Left = cx, Top = y, Width = 95, Height = 28, Text = "Stop ComfyUI" };
        comfyOpen = new Button { Left = cx + 100, Top = y, Width = 95, Height = 28, Text = "Open ComfyUI" };
        comfyLogBtn = new Button { Left = cx + 200, Top = y, Width = 95, Height = 28, Text = "ComfyUI log" };
        foreach (var b in new[] { comfyStop, comfyOpen, comfyLogBtn }) Controls.Add(b);
        y += row + 2;
        comfyStatus = new Label { Left = cx, Top = y, Width = 520, Height = 20, ForeColor = Color.Gray, Text = "ComfyUI: checking..." };
        Controls.Add(comfyStatus);
        comfyGpu.SelectedIndexChanged += delegate { SaveSettings(); };
        comfyStart.Click += delegate { StartComfy(); };
        comfyStop.Click += delegate { StopComfy(); };
        comfyOpen.Click += delegate { Process.Start("http://127.0.0.1:" + ComfyPort + "/"); };
        comfyLogBtn.Click += delegate
        {
            if (File.Exists(ComfyLog)) Process.Start("notepad.exe", "\"" + ComfyLog + "\"");
            else AppendLog("No ComfyUI log yet (" + ComfyLog + ").");
        };
        y += row - 6;

        startBtn = new Button { Left = lx, Top = y, Width = 130, Height = 32, Text = "Start server" };
        stopBtn = new Button { Left = lx + 140, Top = y, Width = 130, Height = 32, Text = "Stop server" };
        chatBtn = new Button { Left = lx + 280, Top = y, Width = 130, Height = 32, Text = "Open chat" };
        agentBtn = new Button { Left = lx + 420, Top = y, Width = 150, Height = 32, Text = "Open Qwen Code" };
        Controls.Add(startBtn); Controls.Add(stopBtn); Controls.Add(chatBtn); Controls.Add(agentBtn);
        agentBtn.Click += delegate { OpenAgent(); };
        startBtn.Click += delegate { StartServer(); };
        stopBtn.Click += delegate { StopServer(); };
        chatBtn.Click += delegate { Process.Start("http://127.0.0.1:" + port.Value + "/"); };
        y += 44;

        status = new Label { Left = lx, Top = y, Width = 590, Height = 22, Font = new Font(Font, FontStyle.Bold), Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Top };
        Controls.Add(status); y += 28;

        log = new TextBox
        {
            Left = lx, Top = y, Width = ClientSize.Width - 2 * lx, Height = ClientSize.Height - y - lx,
            Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Both, WordWrap = false,
            Font = new Font("Consolas", 8.5f), BackColor = SystemColors.Window,
            Anchor = AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Top | AnchorStyles.Bottom
        };
        Controls.Add(log);

        // the process is DPI aware (Main), so lay out at 96 dpi and scale positions and sizes to the screen; fonts scale by themselves
        float dpi;
        using (var g = CreateGraphics()) dpi = g.DpiX;
        if (dpi > 96.5f) Scale(new SizeF(dpi / 96f, dpi / 96f));
        MinimumSize = new Size((int)(560 * dpi / 96f), (int)(500 * dpi / 96f));

        // the script's default model (no settings file): its -Model, -Q4 and -CpuMoe defaults
        model.Items.Add(new ModelChoice { Name = "Qwen3.5-35B-A3B (everyday)", Config = null, CanThink = true, CpuMoe = 4, Layers = 40, Kv32kF16GB = 0.66,
            ModelGB = FileGB(@"D:\llm-models\killtests\Qwen3.5-35B-A3B-UD-IQ2_XXS-Q2_K-downs-merged.gguf"),
            Q4GB = FileGB(@"D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf") });
        // KV at 32K in f16: Qwen3-30B 3 GB (all 48 layers attend); Qwen3.5 and Qwen4 attend in 10 of 40 layers, ~0.66 GB
        // (Qwen4 at q8_0: ~0.35 GB per 32K on both GPUs, 14 Dec)
        AddModel("Qwen3-30B-A3B Instruct 2507", "kt-config-qwen3-instruct.json", false, true, false, 48, 3.0);
        AddModel("Qwen3-30B-A3B Thinking 2507", "kt-config-qwen3-thinking.json", false, true, false, 48, 3.0);
        AddModel("Qwen4-35B-A3B", "kt-config-qwen4.json", true, false, true, 40, 0.66);
        AddModel("Qwen4-35B-A3B hybrid (better answers, ~8% slower)", "kt-config-qwen4-hybrid.json", true, false, true, 40, 0.66);
        // The same Q4 file with OS-Software's Heretic v3 LoRA (0.19 GB, "Lora" in the settings file) applied as it loads: no
        // corrections, both GPUs only; MTP is not offered because the adapter was not checked with the draft layer
        AddModel("Qwen4-35B-A3B abliterated (Heretic v3 add-on)", "kt-config-qwen4-abliterated.json", true, false, false, 40, 0.66);
        // Gemma 4 26B-A4B (MoE, abliterated, for roleplay): a plain model, no corrections; fits on both GPUs only.
        // 56-57 tok/s on both at 64K, 128K fits; its KV (q8_0) was ~1.7 GB at 64K, so ~1.6 GB per 32K in f16 (14 Dec)
        AddModel("Gemma 4 26B-A4B abliterated (roleplay)", "kt-config-gemma4-26b.json", true, false, false, 30, 1.6);
        // Qwen4 EXL3 4.17-bit on xe-serve in WSL, a pipeline over the B580 + B50 with MTP 4: 98.7 tokens/s against 68.4 for
        // llama.cpp with MTP, prompts ~4,500 tokens/s, same quality on six Roblox tasks (30 Dec). Always both GPUs; its own
        // cache (int8) and drafts, so the cache, MTP, thinking, web and sharing options do not apply.
        if (File.Exists(XeScript))
        {
            model.Items.Add(new ModelChoice { Name = "Qwen4-35B-A3B on xe-serve (WSL, both GPUs, ~99 tok/s)", Xe = true, CanThink = false, CanExact = false, CanMtp = false, NoCorr = true });
            // Heretic abliterated EXL3 4.08-bit (catonooka): same speed, refused 0 of 6 edgy prompts, but 2 of 6 Roblox scripts broken (30 Dec)
            model.Items.Add(new ModelChoice { Name = "Qwen4-35B-A3B Heretic on xe-serve (WSL, both GPUs, ~100 tok/s, uncensored)", Xe = true, XeModel = "Qwen4-35B-A3B-Heretic-exl3-4.08", CanThink = false, CanExact = false, CanMtp = false, NoCorr = true });
        }
        model.SelectedIndexChanged += delegate { if (!refreshingFit) UpdateThinkBox(); };
        gpu.SelectedIndexChanged += delegate { if (!refreshingFit) { UpdateThinkBox(); RefreshFit(); } };
        ctx.SelectedIndexChanged += delegate { if (!refreshingFit) RefreshFit(); };
        cache.SelectedIndexChanged += delegate { if (!refreshingFit) RefreshFit(); };
        exact.CheckedChanged += delegate { exactMin.Enabled = exact.Checked && startBtn.Enabled; };
        web.Enabled = File.Exists(McpPath);

        model.SelectedIndex = 0; corr.SelectedIndex = 0; ctx.SelectedIndex = 1; cache.SelectedIndex = 0; preset.SelectedIndex = 0;
        LoadSettings();
        preset.SelectedIndexChanged += delegate { if (preset.SelectedIndex == 1) ApplyAgentPreset(); };
        // changing a setting by hand makes it a custom setup again
        EventHandler custom = delegate { if (!applyingPreset && !refreshingFit && preset.SelectedIndex != 0) preset.SelectedIndex = 0; };
        foreach (var c in new[] { model, corr, ctx, cache }) c.SelectedIndexChanged += custom;
        foreach (var c in new[] { exact, noThink, mtp, web }) c.CheckedChanged += custom;
        mtp.CheckedChanged += delegate { if (!refreshingFit) RefreshFit(); };   // the MTP head changes what fits on both GPUs
        UpdateThinkBox();
        DetectGpus();

        if (!File.Exists(Script))
            AppendLog("run-kt-server.ps1 is not in " + dir + ". Keep this exe in the same folder as that script.");

        timer = new Timer { Interval = 1500 };
        timer.Tick += delegate { Poll(); };
        timer.Start();
        SetStatus("Checking...", Color.Gray, false, false);
        Poll();
    }

    ComboBox AddCombo(string label, int lx, int cx, int y, int width)
    {
        AddLabel(label, lx, y + 3);
        var c = new ComboBox { Left = cx, Top = y, Width = width, DropDownStyle = ComboBoxStyle.DropDownList };
        Controls.Add(c);
        return c;
    }

    void AddLabel(string text, int x, int y)
    {
        Controls.Add(new Label { Left = x, Top = y, AutoSize = true, Text = text });
    }

    void AddModel(string name, string file, bool canThink, bool canExact, bool canMtp, int layers, double kv32kF16GB)
    {
        string path = Path.Combine(dir, file);
        if (!File.Exists(path)) return;
        var m = new ModelChoice { Name = name, Config = path, CanThink = canThink, CanExact = canExact, CanMtp = canMtp, Layers = layers, Kv32kF16GB = kv32kF16GB };
        try
        {
            string json = File.ReadAllText(path);
            m.Bin = JsonString(json, "Bin");
            m.TwoGpuBin = JsonString(json, "TwoGpuBin");
            m.ModelGB = FileGB(JsonString(json, "Model"));
            m.Q4GB = FileGB(JsonString(json, "Q4"));
        m.MtpGB = FileGB(JsonString(json, "MtpModel"));
            double lora = FileGB(JsonString(json, "Lora"));   // an adapter loads beside the model
            if (m.ModelGB > 0) m.ModelGB += lora;
            if (m.Q4GB > 0) m.Q4GB += lora;
            var cm = System.Text.RegularExpressions.Regex.Match(json, @"""CpuMoe""\s*:\s*(\d+)");
            if (cm.Success) m.CpuMoe = int.Parse(cm.Groups[1].Value);
            m.NoCorr = System.Text.RegularExpressions.Regex.IsMatch(json, @"""R""\s*:\s*0\b");
            // Qwen4's per-layer token embedding (11.5 GB) stays in RAM (-ot per_layer_token_embd=CPU)
            string ot = JsonString(json, "TensorOverride");
            if (ot != null && ot.Contains("per_layer_token_embd")) m.EmbdGB = 11.5;
        }
        catch { }
        model.Items.Add(m);
    }

    static string JsonString(string json, string key)
    {
        var mt = System.Text.RegularExpressions.Regex.Match(json, @"""" + key + @"""\s*:\s*""((?:[^""\\]|\\.)*)""");
        return mt.Success ? mt.Groups[1].Value.Replace("\\\\", "\\") : null;
    }

    // a GGUF's size in GB, all parts of a split file (name-00001-of-00002.gguf) together; 0 if missing
    static double FileGB(string path)
    {
        try
        {
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) return 0;
            var mt = System.Text.RegularExpressions.Regex.Match(Path.GetFileName(path), @"^(.*)-00001-of-(\d{5})\.gguf$");
            long total = 0;
            if (mt.Success)
                foreach (var f in Directory.GetFiles(Path.GetDirectoryName(path), mt.Groups[1].Value + "-*-of-" + mt.Groups[2].Value + ".gguf"))
                    total += new FileInfo(f).Length;
            else total = new FileInfo(path).Length;
            return total / (1024.0 * 1024 * 1024);
        }
        catch { return 0; }
    }

    // ---- GPUs and the memory estimate ----

    // llama-server --list-devices: "  Vulkan0: Intel(R) Arc(TM) B580 Graphics (12118 MiB, 11349 MiB free)". Free memory
    // already counts what other programs hold (the desktop compositor ~1 GB). Integrated GPUs are left out.
    void DetectGpus()
    {
        string exe = null;
        foreach (var d in ServerDirs())
        {
            foreach (var c in new[] { Path.Combine(d, "llama-server.exe"), Path.Combine(d, @"build-vulkan\bin\llama-server.exe") })
                if (File.Exists(c)) { exe = c; break; }
            if (exe != null) break;
        }
        Task.Run(() =>
        {
            var found = new List<GpuInfo>();
            if (exe == null) return found;
            try
            {
                var si = new ProcessStartInfo(exe, "--list-devices") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
                using (var p = Process.Start(si))
                {
                    var err = p.StandardError.ReadToEndAsync();
                    string text = p.StandardOutput.ReadToEnd() + "\n" + err.Result;
                    p.WaitForExit(20000);
                    foreach (System.Text.RegularExpressions.Match mt in System.Text.RegularExpressions.Regex.Matches(text,
                             @"(?m)^\s*(Vulkan\d+):\s*(.+?)\s*\((\d+) MiB, (\d+) MiB free\)"))
                    {
                        string nm = mt.Groups[2].Value;
                        if (System.Text.RegularExpressions.Regex.IsMatch(nm, @"UHD|Iris|Intel\(R\) (HD )?Graphics|Radeon\(TM\) Graphics")) continue;
                        found.Add(new GpuInfo { Id = mt.Groups[1].Value, Name = nm, TotalGB = int.Parse(mt.Groups[3].Value) / 1024.0, FreeGB = int.Parse(mt.Groups[4].Value) / 1024.0 });
                    }
                }
            }
            catch { }
            return found;
        }).ContinueWith(t =>
        {
            if (IsDisposed) return;
            gpus = t.Result;
            var prev = gpu.SelectedItem as GpuChoice;
            string want = prev != null && prev.Devs.Count > 0 ? prev.Label : savedGpu;
            refreshingFit = true;
            gpu.Items.Clear();
            if (gpus.Count == 0) gpu.Items.Add(new GpuChoice { Label = "The settings file's GPU (none detected)" });
            foreach (var g in gpus)
            {
                var c = new GpuChoice { Label = string.Format("{0}: {1:N1} GB, {2:N1} GB free", ShortName(g.Name), g.TotalGB, g.FreeGB) };
                c.Devs.Add(g); gpu.Items.Add(c);
            }
            if (gpus.Count >= 2)
            {
                var c = new GpuChoice { Label = string.Format("Both: {0} + {1} (full Q4, no corrections)", ShortName(gpus[0].Name), ShortName(gpus[1].Name)) };
                c.Devs.Add(gpus[0]); c.Devs.Add(gpus[1]); gpu.Items.Add(c);
            }
            // the previous choice by card name (free memory changes the label), else the first card
            int sel = 0;
            for (int i = 0; i < gpu.Items.Count; i++)
                if (want != null && GpuKey((GpuChoice)gpu.Items[i]) == GpuKey(want)) sel = i;
            gpu.SelectedIndex = sel;
            refreshingFit = false;
            UpdateThinkBox();
            RefreshFit();
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    static string ShortName(string n)
    {
        return n.Replace("Intel(R) Arc(TM) ", "").Replace(" Graphics", "").Replace("NVIDIA GeForce ", "").Replace("AMD Radeon ", "Radeon ");
    }

    // what identifies a GPU choice across runs: the part of its label before the memory figures
    static string GpuKey(GpuChoice c) { return GpuKey(c.Label); }
    static string GpuKey(string label) { if (label == null) return null; int i = label.IndexOf(':'); return i > 0 ? label.Substring(0, i) : label; }

    GpuChoice SelectedGpu { get { return gpu.SelectedItem as GpuChoice; } }

    int ContextTokens { get { return CtxValues[Math.Max(0, ctx.SelectedIndex)]; } }

    string CacheTypeFor(GpuChoice g, int context, ModelChoice sel)
    {
        if (cache.SelectedIndex > 0) return (string)cache.SelectedItem;
        // Auto: on one 12 GB card f16 up to 16K, q8_0 at 32K, q4_0 at 64K. On both GPUs f16 up to 64K (Qwen4, new build:
        // 40 tok/s at 64K vs 38 with q8_0) and q8_0 at 128K, where f16 spilled to system RAM (19 Dec)
        // Other models (Gemma) keep q8_0 on both GPUs: f16 was not checked with them
        if (g != null && g.Both) return context <= 65536 && sel != null && !string.IsNullOrEmpty(sel.TwoGpuBin) ? "f16" : "q8_0";
        return context > 32768 ? "q4_0" : context > 16384 ? "q8_0" : "f16";
    }

    // the -TensorSplit for both GPUs: their free memory in whole GB (B580 11 : B50 15, as measured on 14 Dec)
    // with MTP the second GPU also holds the 2 GB head, so it takes a smaller share of the model: at 64K f16, 11,15 left
    // the B50 at 15.7 GB, 12,14 gave 10.9 + 14.5 GB and decoded a little faster (68.7 against 65.4 tokens/s code; 28 Dec)
    int[] SplitFor(GpuChoice g, ModelChoice m)
    {
        double f1 = g.Devs[1].FreeGB;
        if (m != null && mtp != null && mtp.Checked && m.CanMtp && m.MtpGB > 0) f1 -= m.MtpGB + 0.3;
        return new[] { Math.Max(1, (int)Math.Round(g.Devs[0].FreeGB)), Math.Max(1, (int)Math.Round(f1)) };
    }

    // Estimated GPU memory, an estimate only: weights on the GPU + KV cache + ~0.6 GB of buffers per card.
    // One card: the 2-bit file without the per-layer embedding, less the experts (~90% of the weights) of the CPU layers.
    // Both: the Q4 file without the embedding, split like -TensorSplit. Checked against 14 Dec: Qwen4 on the B580 at 32K
    // ~11.0 of 11.3 GB free (it spilled with 1.2 GB held by the desktop), both GPUs at 128K ~10.1 + 13.8 GB (measured 11.0 + 14.4).
    // Returns the smallest margin in GB (negative: does not fit) and the text for the list.
    double Estimate(ModelChoice m, GpuChoice g, int context, string cacheType, out string text)
    {
        text = "";
        if (g == null || g.Devs.Count == 0 || m.ModelGB <= 0) return double.NaN;
        double cf = cacheType == "q8_0" ? 0.53 : cacheType == "q4_0" ? 0.28 : 1.0;
        double kv = m.Kv32kF16GB * cf * context / 32768.0;
        if (!g.Both)
        {
            if (context > 65536) { text = "[128K needs both GPUs]"; return -1; }
            double w =(m.ModelGB - m.EmbdGB) * (1 - 0.9 * m.CpuMoe / (double)m.Layers);
            double need = w + kv + 0.6, free = g.Devs[0].FreeGB;
            double margin = free - need;
            text = string.Format("[{0}, ~{1:N1} of {2:N1} GB free]", FitWord(margin), need, free);
            return margin;
        }
        if (m.Q4GB <= 0) { text = "[no Q4 file for both GPUs]"; return -1; }
        var ts = SplitFor(g, m);
        double total = m.Q4GB - m.EmbdGB + kv, s0 = ts[0] / (double)(ts[0] + ts[1]);
        double n0 = total * s0 + 0.6, n1 = total * (1 - s0) + 0.6;
        // the MTP head and its own small cache go on the second GPU (2.0 GB file; 28 Dec)
        if (mtp != null && mtp.Checked && m.CanMtp && m.MtpGB > 0) n1 += m.MtpGB + 0.3;
        double mg = Math.Min(g.Devs[0].FreeGB - n0, g.Devs[1].FreeGB - n1);
        text = string.Format("[{0}, ~{1:N1} + {2:N1} GB of {3:N1} + {4:N1} free]", FitWord(mg), n0, n1, g.Devs[0].FreeGB, g.Devs[1].FreeGB);
        return mg;
    }

    // 0.75 GB: Qwen4 on both GPUs at 128K (margin ~0.9) ran without spilling; on the B580 alone (margin ~0.3) it spilled
    // once the desktop held 1.2 GB
    static string FitWord(double margin) { return margin >= 0.75 ? "fits" : margin >= 0 ? "tight: close other GPU programs" : "does not fit"; }

    // rewrite every model's label for the chosen GPU, context and cache
    void RefreshFit()
    {
        var g = SelectedGpu;
        int context = ContextTokens;
        refreshingFit = true;
        try
        {
            int sel = model.SelectedIndex;
            for (int i = 0; i < model.Items.Count; i++)
            {
                var m = (ModelChoice)model.Items[i];
                string text;
                Estimate(m, g, context, CacheTypeFor(g, context, m), out text);
                m.Fit = text;
                model.Items[i] = m;   // re-adding the item redraws its text
            }
            model.SelectedIndex = sel;
        }
        finally { refreshingFit = false; }
    }

    void UpdateThinkBox()
    {
        var m = model.SelectedItem as ModelChoice;
        noThink.Enabled = m != null && m.CanThink && startBtn.Enabled;
        if (m != null && !m.CanThink) noThink.Checked = false;
        var g = SelectedGpu;
        bool both = g != null && g.Both;
        bool ex = (m == null || m.CanExact) && !both;
        exact.Enabled = ex && startBtn.Enabled;
        exactMin.Enabled = ex && exact.Checked && startBtn.Enabled;
        mtp.Enabled = m != null && m.CanMtp && startBtn.Enabled;   // stays checked for when a Qwen4 model is picked again
        // both GPUs use Unsloth's updated head (7 Dec) from its own file, 3 tokens ahead: 47 -> 68 tokens/s at 32K (28 Dec)
        mtp.Text = both && m != null && m.MtpGB > 0
            ? "MTP drafts (both GPUs: ~45% faster, ~2 GB more on the B50)"
            : "MTP drafts (Qwen4, corrections off: ~6% faster code, slower prose)";
        corr.Enabled = !both && (m == null || !m.NoCorr) && startBtn.Enabled;   // both GPUs run the Q4 file: nothing to correct
        if (m != null && m.Xe) { mtp.Enabled = false; cache.Enabled = false; web.Enabled = false; share.Enabled = false; }
        gpu.Enabled = startBtn.Enabled;
    }

    // folders whose llama-server processes are this window's: its own, and any model's separate build
    IEnumerable<string> ServerDirs()
    {
        yield return dir;
        foreach (var o in model.Items)
        {
            var m = o as ModelChoice;
            if (m != null && !string.IsNullOrEmpty(m.Bin)) yield return m.Bin;
            if (m != null && !string.IsNullOrEmpty(m.TwoGpuBin)) yield return m.TwoGpuBin;
        }
    }

    // ---- server state ----

    static int Health(int p)   // 200 ready, 503 loading, -1 nothing listening
    {
        try
        {
            var req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:" + p + "/health");
            req.Timeout = 1200; req.Proxy = null;
            using (var r = (HttpWebResponse)req.GetResponse()) return (int)r.StatusCode;
        }
        catch (WebException e)
        {
            var r = e.Response as HttpWebResponse;
            if (r != null) { int c = (int)r.StatusCode; r.Close(); return c; }
            return -1;
        }
        catch { return -1; }
    }

    // llama-server processes from this llama.cpp build (the folder this exe sits in, or below it)
    List<Process> OurServers()
    {
        var list = new List<Process>();
        foreach (var p in Process.GetProcessesByName("llama-server"))
        {
            bool mine = false;
            try
            {
                string f = p.MainModule.FileName;
                foreach (var d in ServerDirs()) if (f.StartsWith(d, StringComparison.OrdinalIgnoreCase)) { mine = true; break; }
            }
            catch { }
            if (mine) list.Add(p); else p.Dispose();
        }
        return list;
    }

    // The llama-server this window started (the child of its run-kt-server.ps1), and none other: another program
    // (vram-switch.js) runs Qwen4 from the same build, and the spill guard must not measure or stop its server.
    List<Process> OwnServers()
    {
        var list = new List<Process>();
        int own = -1;
        try { if (OwnRunning) own = ps.Id; } catch { }
        foreach (var p in Process.GetProcessesByName("llama-server"))
        {
            if (own > 0 && ParentPid(p) == own) list.Add(p); else p.Dispose();
        }
        return list;
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    struct ProcessBasicInfo { public IntPtr Reserved1, PebBaseAddress, Reserved2a, Reserved2b, UniqueProcessId, InheritedFromUniqueProcessId; }

    [System.Runtime.InteropServices.DllImport("ntdll.dll")]
    static extern int NtQueryInformationProcess(IntPtr handle, int infoClass, ref ProcessBasicInfo info, int size, out int returned);

    static int ParentPid(Process p)
    {
        try
        {
            var pbi = new ProcessBasicInfo(); int n;
            if (NtQueryInformationProcess(p.Handle, 0, ref pbi, System.Runtime.InteropServices.Marshal.SizeOf(pbi), out n) != 0) return -1;
            return pbi.InheritedFromUniqueProcessId.ToInt32();
        }
        catch { return -1; }
    }

    bool OwnRunning { get { return ps != null && !ps.HasExited; } }

    // the main PC's address on the helper's network: the helper's firewall lets its port and SSH in from it only
    string MainPcIp()
    {
        var ips = LanAddresses();
        string net = HelperIp.Substring(0, HelperIp.LastIndexOf('.') + 1);
        foreach (var ip in ips) if (ip.StartsWith(net)) return ip;
        return ips.Count > 0 ? ips[0] : "192.168.8.121";
    }

    // runs one PowerShell command on the RTX 4060 PC over SSH (key login, no prompts) and logs its answer
    void HelperCommand(string what, string command)
    {
        if (helperBusy) return;
        helperBusy = true;
        AppendLog(DateTime.Now.ToString("HH:mm:ss") + " helper: " + what + "...");
        Task.Run(() =>
        {
            try
            {
                var si = new ProcessStartInfo("ssh.exe", "-o BatchMode=yes -o ConnectTimeout=8 " + HelperHost + " \"" + command.Replace("\"", "\\\"") + "\"")
                { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
                using (var p = Process.Start(si))
                {
                    var err = p.StandardError.ReadToEndAsync();
                    string o = p.StandardOutput.ReadToEnd();
                    if (!p.WaitForExit(60000)) { try { p.Kill(); } catch { } return "no answer from the RTX 4060 PC within 60 s"; }
                    var kept = new List<string>(); foreach (var l in err.Result.Split('\n')) if (!System.Text.RegularExpressions.Regex.IsMatch(l, "post-quantum|store now|upgraded|^\\s*$")) kept.Add(l.TrimEnd()); string e = string.Join("\n", kept.ToArray());
                    if (p.ExitCode == 255) return "could not reach the RTX 4060 PC over SSH (is it on, with SSH running?) " + e.Trim();
                    return (o + (e.Length > 0 ? "\n" + e : "")).Trim();
                }
            }
            catch (Exception ex) { return "could not run ssh.exe: " + ex.Message; }
        }).ContinueWith(t =>
        {
            helperBusy = false;
            if (IsDisposed) return;
            foreach (var l in t.Result.Split('\n')) if (l.Trim().Length > 0) AppendLog("  " + l.TrimEnd());
            helperTick = 0;   // check its state again soon
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    // which model the helper runs: llama-server's /v1/models gives the file name (needs the helper's key)
    void FetchHelperModel()
    {
        helperRunning = "";
        Task.Run(() =>
        {
            try
            {
                var req = (HttpWebRequest)WebRequest.Create(HelperUrl + "/v1/models");
                req.Timeout = 3000; req.Proxy = null;
                req.Headers.Add("Authorization", "Bearer " + File.ReadAllText(HelperKeyPath).Trim());
                using (var r = req.GetResponse())
                using (var sr = new StreamReader(r.GetResponseStream()))
                {
                    var mt = System.Text.RegularExpressions.Regex.Match(sr.ReadToEnd(), "\"id\"\\s*:\\s*\"([^\"]+)\"");
                    return mt.Success ? "(" + Path.GetFileNameWithoutExtension(mt.Groups[1].Value) + ")" : "";
                }
            }
            catch { return ""; }
        }).ContinueWith(t => { if (!IsDisposed) helperRunning = t.Result; }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    static int HelperHealth()
    {
        try
        {
            var req = (HttpWebRequest)WebRequest.Create(HelperUrl + "/health");
            req.Timeout = 1500; req.Proxy = null;
            using (var r = (HttpWebResponse)req.GetResponse()) return (int)r.StatusCode;
        }
        catch (WebException e)
        {
            var r = e.Response as HttpWebResponse;
            if (r != null) { int c = (int)r.StatusCode; r.Close(); return c; }
            return -1;
        }
        catch { return -1; }
    }

    void PollHelper()
    {
        if (helperPolling || helperTick-- > 0) return;
        helperTick = 3;   // every ~6 s (the timer ticks every 1.5 s)
        helperPolling = true;
        Task.Run(() => HelperHealth()).ContinueWith(t =>
        {
            helperPolling = false;
            if (IsDisposed) return;
            int c = t.Result;
            if (c == 200) { if (helperRunning == null) FetchHelperModel(); helperStatus.Text = "Helper: running " + (helperRunning ?? "") + ", chat " + HelperUrl + "  API " + HelperUrl + "/v1, needs its key"; helperStatus.ForeColor = Color.SeaGreen; }
            if (c != 200) helperRunning = null;
            if (c == 200) { }
            else if (c > 0) { helperStatus.Text = "Helper: loading the model..."; helperStatus.ForeColor = Color.DarkOrange; }
            else { helperStatus.Text = "Helper: stopped, or the RTX 4060 PC is off"; helperStatus.ForeColor = Color.DimGray; }
            helperStart.Enabled = c == -1 && !helperBusy;
            helperStop.Enabled = c != -1;
            helperChat.Enabled = c == 200;
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    static int ComfyHealth()
    {
        try
        {
            var req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:" + ComfyPort + "/system_stats");
            req.Timeout = 1500; req.Proxy = null;
            using (var r = (HttpWebResponse)req.GetResponse()) return (int)r.StatusCode;
        }
        catch (WebException e)
        {
            var r = e.Response as HttpWebResponse;
            if (r != null) { int c = (int)r.StatusCode; r.Close(); return c; }
            return -1;
        }
        catch { return -1; }
    }

    void StartComfy()
    {
        string py = Path.Combine(ComfyDir, @".venv\Scripts\python.exe");
        if (!File.Exists(py)) { AppendLog("ComfyUI is not at " + ComfyDir + "."); return; }
        if (ComfyHealth() != -1) { AppendLog("ComfyUI is already running at http://127.0.0.1:" + ComfyPort + "/."); return; }
        int g = Math.Max(0, comfyGpu.SelectedIndex);
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(ComfyLog));
            string args = "/c \"\"" + py + "\" -u main.py --oneapi-device-selector " + ComfyGpuArgs[g] +
                          " --enable-dynamic-vram --listen 127.0.0.1 --port " + ComfyPort + " --disable-auto-launch > \"" + ComfyLog + "\" 2>&1\"";
            Process.Start(new ProcessStartInfo("cmd.exe", args) { UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = ComfyDir }).Dispose();
            comfyStartedAt = DateTime.Now;
            comfyTick = 0;
            AppendLog(DateTime.Now.ToString("HH:mm:ss") + " starting ComfyUI on the " + ComfyGpuNames[g] + "; it opens at http://127.0.0.1:" + ComfyPort + "/ (log: " + ComfyLog + ")");
            if (OwnRunning) AppendLog("Note: the LLM server is running too. If it uses the same GPU, one of them may run short of GPU memory and spill into RAM.");
        }
        catch (Exception e) { AppendLog("Could not start ComfyUI: " + e.Message); }
    }

    void StopComfy()
    {
        if (comfyBusy) return;
        comfyBusy = true;
        comfyStartedAt = DateTime.MinValue;
        AppendLog(DateTime.Now.ToString("HH:mm:ss") + " stopping ComfyUI");
        string script = "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'main\\.py' -and $_.CommandLine -match '--port " + ComfyPort + "\\b' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }";
        string enc = Convert.ToBase64String(Encoding.Unicode.GetBytes(script));
        Task.Run(() =>
        {
            try
            {
                var k = Process.Start(new ProcessStartInfo("powershell.exe", "-NoProfile -EncodedCommand " + enc) { UseShellExecute = false, CreateNoWindow = true });
                k.WaitForExit(30000);
            }
            catch { }
        }).ContinueWith(t => { comfyBusy = false; comfyTick = 0; if (!IsDisposed) AppendLog("ComfyUI stopped."); }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    void PollComfy()
    {
        if (comfyPolling || comfyTick-- > 0) return;
        comfyTick = 3;   // every ~6 s
        comfyPolling = true;
        Task.Run(() => ComfyHealth()).ContinueWith(t =>
        {
            comfyPolling = false;
            if (IsDisposed) return;
            int c = t.Result;
            bool starting = (DateTime.Now - comfyStartedAt).TotalSeconds < 180;
            if (c == 200) { comfyStartedAt = DateTime.MinValue; comfyStatus.Text = "ComfyUI: running at http://127.0.0.1:" + ComfyPort; comfyStatus.ForeColor = Color.SeaGreen; }
            else if (c > 0 || starting) { comfyStatus.Text = "ComfyUI: starting..."; comfyStatus.ForeColor = Color.DarkOrange; }
            else { comfyStatus.Text = "ComfyUI: stopped"; comfyStatus.ForeColor = Color.DimGray; }
            comfyStart.Enabled = c == -1 && !starting && !comfyBusy;
            comfyStop.Enabled = (c != -1 || starting) && !comfyBusy;
            comfyOpen.Enabled = c == 200;
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    void Poll()
    {
        PollHelper();
        PollComfy();
        if (polling || stopping) return;
        polling = true;
        int p = (int)port.Value;
        Task.Run(() => Health(p)).ContinueWith(t =>
        {
            polling = false;
            if (IsDisposed || stopping) return;
            int code = t.Result;
            var others = OurServers();
            bool any = others.Count > 0;
            foreach (var o in others) o.Dispose();
            if (code == 200 && OwnRunning && !spillChecked) { spillChecked = true; nextSpillCheck = DateTime.Now.AddSeconds(30); CheckSpill(true); }
            else if (code == 200 && OwnRunning && DateTime.Now >= nextSpillCheck) { nextSpillCheck = DateTime.Now.AddSeconds(30); CheckSpill(false); }
            if (code == 200 && OwnRunning && sharedUrl != null)
                SetStatus("Running and shared: " + sharedUrl + "  (key: Copy key)", Color.SeaGreen, false, true, true);
            else if (code == 200)
                SetStatus("Running: chat at http://127.0.0.1:" + p + "  (API: http://127.0.0.1:" + p + "/v1)", Color.SeaGreen, false, true, true);
            else if (code > 0)
                SetStatus("Loading the model (the first start reads about 25 GB)...", Color.DarkOrange, false, true);
            else if (OwnRunning)
                SetStatus("Starting...", Color.DarkOrange, false, true);
            else if (any)
                SetStatus("A llama-server from this build is running on another port", Color.DarkOrange, false, true);
            else
                SetStatus("Stopped", Color.DimGray, true, false);
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    // The spill guard. How much of the server's GPU memory Windows has put in system RAM, per GPU (the largest).
    // Healthy starts on the B580 showed 90-150 MB there; slow ones 280 MB and up; Qwen4 on both GPUs at 128K with
    // an f16 cache spilled ~440 MB on the B580 and crawled (19 Dec).
    // atLoad: just after the model loaded, before any chat: over the limit, restart one step smaller by itself
    // (at most 3 times). While running (every 30 s, e.g. Roblox Studio took GPU memory): after 2 checks in a row over
    // the limit, ask before restarting, since a restart ends any reply in progress.
    void CheckSpill(bool atLoad)
    {
        if (spillBusy || xeRun) return;   // xe-serve: no per-process GPU counters inside WSL
        spillBusy = true;
        Task.Run(() =>
        {
            var perGpu = new Dictionary<string, double>();
            var servers = OwnServers();
            try
            {
                var cat = new PerformanceCounterCategory("GPU Process Memory");
                var names = cat.GetInstanceNames();
                foreach (var s in servers)
                    foreach (var n in names)
                        if (n.StartsWith("pid_" + s.Id + "_"))
                            using (var c = new PerformanceCounter("GPU Process Memory", "Shared Usage", n, true))
                            {
                                var mt = System.Text.RegularExpressions.Regex.Match(n, @"luid_\w+?_phys");
                                string key = mt.Success ? mt.Value : n;
                                double v; perGpu.TryGetValue(key, out v);
                                perGpu[key] = v + c.NextValue() / (1024 * 1024);
                            }
            }
            catch { return null; }
            finally { foreach (var s in servers) s.Dispose(); }
            return perGpu;
        }).ContinueWith(t =>
        {
            spillBusy = false;
            if (IsDisposed || stopping || t.Result == null || !OwnRunning) return;
            double worst = 0;
            var parts = new List<string>();
            foreach (var v in t.Result.Values) { worst = Math.Max(worst, v); parts.Add(v.ToString("N0")); }
            string each = string.Join(" + ", parts.ToArray());
            if (worst <= SpillLimitMB)
            {
                if (atLoad) AppendLog(string.Format("GPU memory check: OK ({0} MB in system RAM)", each.Length > 0 ? each : "0"));
                if (spillWarned) AppendLog(DateTime.Now.ToString("HH:mm:ss") + " GPU memory check: back to normal (" + each + " MB in system RAM)");
                spillHits = 0; spillWarned = false;
                return;
            }
            string step;
            bool canStep = StepDown(false, out step);
            if (atLoad)
            {
                if (canStep && guardSteps < 3)
                {
                    guardSteps++;
                    GuardRestart(string.Format("Spill guard: {0} MB of the server's GPU memory went to system RAM, which makes replies " +
                        "several times slower. Restarting with {1}.", each, step));
                }
                else
                    AppendLog(string.Format("WARNING: {0} MB of the server's GPU memory is in system RAM, so replies will be slow, and the guard " +
                        "has no smaller setting left to try. Close other programs that use the GPU, then Stop and Start.", each));
                return;
            }
            if (++spillHits < 2 || spillWarned) return;
            spillWarned = true;
            AppendLog(string.Format("{0} WARNING: {1} MB of the server's GPU memory moved to system RAM; replies are slower now.", DateTime.Now.ToString("HH:mm:ss"), each));
            string q = string.Format("{0} MB of the server's GPU memory has moved to system RAM, so replies are several times slower. " +
                "Another program (Roblox Studio, a game, ComfyUI) probably took GPU memory.\n\n", each);
            if (!canStep)
                MessageBox.Show(this, q + "There is no smaller setting to restart with. Close the other program, or Stop the server.", Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            else if (MessageBox.Show(this, q + "Restart now with " + step + "? A reply in progress would be cut off.\n\n" +
                     "No: keep running slowly (closing the other program may fix it).", Text, MessageBoxButtons.YesNo, MessageBoxIcon.Warning) == DialogResult.Yes
                     && OwnRunning && !stopping)
                GuardRestart("Spill guard: restarting with " + step + ".");
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    // One step smaller: f16 -> q8_0 cache; q8_0 -> q4_0 on one GPU; then the next smaller context. apply: set the
    // Cache and Context boxes to it (so a restart uses it, and the window shows it).
    bool StepDown(bool apply, out string text)
    {
        var g = SelectedGpu;
        bool both = g != null && g.Both;
        int ci = Math.Max(0, ctx.SelectedIndex);
        string cur = CacheTypeFor(g, CtxValues[ci], model.SelectedItem as ModelChoice);
        int newCi = ci; string newCache = cur;
        if (cur == "f16") newCache = "q8_0";
        else if (cur == "q8_0" && !both) newCache = "q4_0";
        else if (ci > 0) newCi = ci - 1;
        else { text = null; return false; }
        text = string.Format("{0}K context and a {1} cache", CtxValues[newCi] / 1024, newCache);
        if (apply)
        {
            ctx.SelectedIndex = newCi;
            cache.SelectedIndex = Array.IndexOf(CacheNames, newCache);
        }
        return true;
    }

    void GuardRestart(string why)
    {
        AppendLog(DateTime.Now.ToString("HH:mm:ss") + " " + why);
        string step;
        if (!StepDown(true, out step)) return;
        stopping = true;
        SetStatus("Restarting with a smaller setting...", Color.DarkOrange, false, false);
        Task.Run(() => { KillOwn(); System.Threading.Thread.Sleep(3000); }).ContinueWith(t =>   // the driver frees the memory
        {
            stopping = false;
            StartServer(true);
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    void SetStatus(string text, Color color, bool canStart, bool canStop, bool canChat = false)
    {
        status.Text = text; status.ForeColor = color;
        startBtn.Enabled = canStart && File.Exists(Script);
        stopBtn.Enabled = canStop;
        chatBtn.Enabled = canChat;
        agentBtn.Enabled = canChat && AgentScript != null;
        foreach (Control c in new Control[] { preset, model, corr, ctx, cache, exact, web, port, share }) c.Enabled = canStart;
        web.Enabled = canStart && File.Exists(McpPath);
        exactMin.Enabled = canStart && exact.Checked;
        UpdateThinkBox();
    }

    // ---- start / stop ----

    // auto: the spill guard restarting one step smaller (no questions, and its step count carries on)
    void StartServer(bool auto = false)
    {
        if (Process.GetProcessesByName("LM Studio").Length > 0)
        {
            MessageBox.Show(this, "Close LM Studio first: it holds VRAM the server needs.", Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        if (Health((int)port.Value) != -1)
        {
            MessageBox.Show(this, "Something already answers on port " + port.Value + ". Stop it or pick another port.", Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        SaveSettings();
        var m = (ModelChoice)model.SelectedItem;
        var g = SelectedGpu;
        bool both = g != null && g.Both;
        int context = ContextTokens;
        if (context > 65536 && !both && !m.Xe)
        {
            MessageBox.Show(this, "128K context fits only with the model on both GPUs. Pick 64K or less, or GPU: Both.", Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        string cacheType = CacheTypeFor(g, context, m);
        string fitText;
        double margin = Estimate(m, g, context, cacheType, out fitText);
        if (margin < 0 && !auto && MessageBox.Show(this, "By the estimate this model does not fit on the chosen GPU at this context " + fitText +
                ".\n\nPast the GPU's memory Windows moves buffers to system RAM and replies get several times slower. Start anyway?",
                Text, MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes)
            return;
        spillChecked = false; spillHits = 0; spillWarned = false;
        if (!auto) guardSteps = 0;

        var a = new StringBuilder();   // the script's parameters
        if (m.Config != null) a.Append(" -Config \"").Append(m.Config).Append('"');
        if (both)
        {
            var ts = SplitFor(g, m);
            a.Append(" -TwoGpu -Device \"").Append(g.Devs[0].Name).Append("\" -Device2 \"").Append(g.Devs[1].Name)
             .Append("\" -TensorSplit ").Append(ts[0]).Append(',').Append(ts[1]);
        }
        else
        {
            if (g != null && g.Devs.Count == 1) a.Append(" -Device \"").Append(g.Devs[0].Name).Append('"');
            if (!m.NoCorr) a.Append(" -R ").Append(CorrValues[corr.SelectedIndex]);
        }
        a.Append(" -Context ").Append(context);
        a.Append(" -CacheType ").Append(cacheType);
        a.Append(" -Port ").Append(port.Value);
        if (exact.Checked && m.CanExact && !both) a.Append(" -ExactPrompt -ExactMin ").Append(exactMin.Value);
        if (noThink.Checked && m.CanThink) a.Append(" -NoThinking");
        if (mtp.Checked && m.CanMtp) a.Append(" -Mtp");
        if (web.Checked && File.Exists(McpPath)) a.Append(" -McpConfig \"").Append(McpPath).Append('"');
        if (m.Xe) { a.Clear(); a.Append(" -Context ").Append(context).Append(" -Port ").Append(port.Value); if (m.XeModel != null) a.Append(" -Model ").Append(m.XeModel); }
        xeRun = m.Xe;
        sharedUrl = null;
        if (share.Checked && !m.Xe)
        {
            try { EnsureKey(); }
            catch (Exception e) { MessageBox.Show(this, "Could not create the key file " + KeyPath + ": " + e.Message, Text); return; }
            a.Append(" -ListenHost 0.0.0.0 -ApiKeyFile \"").Append(KeyPath).Append('"');
            var ips = LanAddresses();
            sharedUrl = ips.Count > 0 ? "http://" + ips[0] + ":" + port.Value : "this PC's network address, port " + port.Value;
        }

        log.Clear();
        userStopped = false;
        try { File.WriteAllText(LogPath, ""); } catch { }
        AppendLog(DateTime.Now.ToString("HH:mm:ss") + (m.Xe ? " xe-serve\run-xe-serve.ps1" : " run-kt-server.ps1") + a);
        if (m.Xe) AppendLog("xe-serve runs in WSL; the spill guard does not watch it (WSL's GPU memory is not listed per process).");
        if (share.Checked && !m.Xe)
        {
            AppendLog("Sharing on the network. Other devices open one of these, with the key from Copy key:");
            foreach (var ip in LanAddresses()) AppendLog("    http://" + ip + ":" + port.Value + "/   (API: http://" + ip + ":" + port.Value + "/v1)");
            AppendLog("Programs on this PC need the key too while sharing (the chat page asks for it in Settings).");
        }

        var si = new ProcessStartInfo("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -File \"" + (m.Xe ? XeScript : Script) + "\"" + a)
        {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = dir,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        try
        {
            ps = new Process { StartInfo = si, EnableRaisingEvents = true };
            ps.OutputDataReceived += (s, e) => AppendLog(e.Data);
            ps.ErrorDataReceived += (s, e) => AppendLog(e.Data);
            var me = ps;
            ps.Exited += delegate
            {
                string why = "";
                if (!userStopped) { try { why = " (exit code " + me.ExitCode + "; see the lines above)"; } catch { } }
                AppendLog(DateTime.Now.ToString("HH:mm:ss") + " server stopped" + why);
            };
            ps.Start();
            ps.BeginOutputReadLine();
            ps.BeginErrorReadLine();
            SetStatus("Starting...", Color.DarkOrange, false, true);
        }
        catch (Exception ex)
        {
            AppendLog("Could not start PowerShell: " + ex.Message);
            ps = null;
        }
    }

    // only this window's script and the llama-server it started (the spill guard's restart); Stop uses KillAll
    void KillOwn()
    {
        userStopped = true;
        if (!OwnRunning) return;
        try
        {
            var k = Process.Start(new ProcessStartInfo("taskkill.exe", "/PID " + ps.Id + " /T /F") { UseShellExecute = false, CreateNoWindow = true });
            k.WaitForExit(15000);
            ps.WaitForExit(15000);
        }
        catch { }
    }

    void KillAll()
    {
        userStopped = true;
        if (OwnRunning)
        {
            try
            {
                // the PowerShell script and the llama-server it started
                var k = Process.Start(new ProcessStartInfo("taskkill.exe", "/PID " + ps.Id + " /T /F") { UseShellExecute = false, CreateNoWindow = true });
                k.WaitForExit(15000);
            }
            catch { }
        }
        foreach (var p in OurServers())
        {
            try { p.Kill(); p.WaitForExit(15000); } catch { }
            p.Dispose();
        }
        StopXe();
    }

    // xe-serve keeps running in WSL when its wsl.exe ends, so Stop ends it there too (only xe-serve's own process)
    void StopXe()
    {
        if (!File.Exists(XeScript)) return;
        try
        {
            var q = Process.Start(new ProcessStartInfo("wsl.exe", "-l --running -q") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, StandardOutputEncoding = Encoding.Unicode });
            string running = q.StandardOutput.ReadToEnd(); q.WaitForExit(10000);
            if (running.IndexOf("Ubuntu", StringComparison.OrdinalIgnoreCase) < 0) return;
            var k = Process.Start(new ProcessStartInfo("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -File \"" + XeScript + "\" -Stop") { UseShellExecute = false, CreateNoWindow = true });
            k.WaitForExit(20000);
        }
        catch { }
    }

    void StopServer()
    {
        stopping = true;
        SetStatus("Stopping...", Color.DarkOrange, false, false);
        AppendLog(DateTime.Now.ToString("HH:mm:ss") + " stopping the server");
        Task.Run(() => KillAll()).ContinueWith(t =>
        {
            stopping = false;
            Poll();
            DetectGpus();   // the free memory has changed now that the server let go of it
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        SaveSettings();
        var others = OurServers();
        bool running = OwnRunning || others.Count > 0;
        foreach (var o in others) o.Dispose();
        if (running)
        {
            var r = MessageBox.Show(this, "Stop the server too?\n\nNo leaves it running; you can stop it later from this window.",
                                    Text, MessageBoxButtons.YesNoCancel, MessageBoxIcon.Question);
            if (r == DialogResult.Cancel) { e.Cancel = true; return; }
            if (r == DialogResult.Yes) { Cursor = Cursors.WaitCursor; KillAll(); }
        }
        timer.Stop();
        base.OnFormClosing(e);
    }

    // ---- log ----

    void AppendLog(string line)
    {
        if (line == null || IsDisposed) return;
        if (InvokeRequired)
        {
            try { BeginInvoke(new Action<string>(AppendLog), line); } catch { }
            return;
        }
        if (log.TextLength > 300000) log.Text = log.Text.Substring(log.TextLength - 150000);
        log.AppendText(line + Environment.NewLine);
        try { File.AppendAllText(LogPath, line + Environment.NewLine); } catch { }
    }

    // ---- agent preset ----

    void ApplyAgentPreset()
    {
        applyingPreset = true;
        try
        {
            model.SelectedIndex = 0;                 // Qwen3.5-35B-A3B
            corr.SelectedIndex = 0;                  // r = 3
            ctx.SelectedIndex = Array.IndexOf(CtxValues, 65536);
            cache.SelectedIndex = Array.IndexOf(CacheNames, "q8_0");
            exact.Checked = false;
            noThink.Checked = true;
            web.Checked = false;
        }
        finally { applyingPreset = false; }
        UpdateThinkBox();
        AppendLog("Agent preset: Qwen3.5, r = 3, 64K context with a q8_0 cache, thinking off. Start the server, then Open Qwen Code" +
                  (AgentScript == null ? " (not found: put Start-QwenCode.ps1 beside this exe)." : "."));
    }

    void OpenAgent()
    {
        string s = AgentScript;
        if (s == null) { MessageBox.Show(this, "Start-QwenCode.ps1 was not found beside this exe or in E:\\agents.", Text); return; }
        Process.Start(new ProcessStartInfo("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -STA -File \"" + s + "\"")
            { UseShellExecute = true, WorkingDirectory = Path.GetDirectoryName(s) });
    }

    // ---- sharing on the network ----

    // the key file's text, made on first use: 32 random hex characters, no newline
    static string EnsureKey()
    {
        if (File.Exists(KeyPath))
        {
            string k = File.ReadAllText(KeyPath).Trim();
            if (k.Length >= 16) return k;
        }
        var b = new byte[16];
        using (var rng = new RNGCryptoServiceProvider()) rng.GetBytes(b);
        string key = BitConverter.ToString(b).Replace("-", "").ToLowerInvariant();
        File.WriteAllText(KeyPath, key);
        return key;
    }

    // IPv4 addresses other devices can reach: adapters that are up and have a gateway (home network), then
    // Tailscale's 100.64.0.0/10 range; WSL's and Hyper-V's internal adapters have no gateway and are left out
    static List<string> LanAddresses()
    {
        var lan = new List<string>(); var ts = new List<string>();
        try
        {
            foreach (var ni in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (ni.OperationalStatus != OperationalStatus.Up || ni.NetworkInterfaceType == NetworkInterfaceType.Loopback) continue;
                var props = ni.GetIPProperties();
                bool gw = false;
                foreach (var g in props.GatewayAddresses)
                    if (g.Address.AddressFamily == AddressFamily.InterNetwork && !g.Address.Equals(IPAddress.Any)) gw = true;
                foreach (var u in props.UnicastAddresses)
                {
                    if (u.Address.AddressFamily != AddressFamily.InterNetwork) continue;
                    var o = u.Address.GetAddressBytes();
                    if (o[0] == 100 && o[1] >= 64 && o[1] <= 127) ts.Add(u.Address.ToString());
                    else if (gw) lan.Add(u.Address.ToString());
                }
            }
        }
        catch { }
        lan.AddRange(ts);
        return lan;
    }

    // ---- settings ----

    void SaveSettings()
    {
        try
        {
            var m = (ModelChoice)model.SelectedItem;
            File.WriteAllLines(IniPath, new[]
            {
                "preset=" + preset.SelectedIndex, "model=" + m.Name, "gpu=" + (SelectedGpu != null && SelectedGpu.Devs.Count > 0 ? GpuKey(SelectedGpu) : savedGpu),
                "corr=" + corr.SelectedIndex, "ctx=" + ctx.SelectedIndex, "cache=" + cache.SelectedIndex,
                "exact=" + exact.Checked, "exactMin=" + exactMin.Value, "noThink=" + noThink.Checked, "mtp=" + mtp.Checked, "web=" + web.Checked, "port=" + port.Value, "share=" + share.Checked, "helperModel=" + helperModel.SelectedIndex, "comfyGpu=" + (comfyGpu != null ? comfyGpu.SelectedIndex : 0)
            });
        }
        catch { }
    }

    void LoadSettings()
    {
        if (!File.Exists(IniPath)) return;
        try
        {
            var kv = new Dictionary<string, string>();
            foreach (var l in File.ReadAllLines(IniPath)) { int i = l.IndexOf('='); if (i > 0) kv[l.Substring(0, i)] = l.Substring(i + 1); }
            string v;
            if (kv.TryGetValue("model", out v)) for (int i = 0; i < model.Items.Count; i++) if (((ModelChoice)model.Items[i]).Name == v) model.SelectedIndex = i;
            if (kv.TryGetValue("gpu", out v) && v.Length > 0) savedGpu = v;   // applied once the GPUs are detected
            int n;
            if (kv.TryGetValue("corr", out v) && int.TryParse(v, out n) && n >= 0 && n < corr.Items.Count) corr.SelectedIndex = n;
            if (kv.TryGetValue("ctx", out v) && int.TryParse(v, out n) && n >= 0 && n < ctx.Items.Count) ctx.SelectedIndex = n;
            if (kv.TryGetValue("cache", out v) && int.TryParse(v, out n) && n >= 0 && n < cache.Items.Count) cache.SelectedIndex = n;
            if (kv.TryGetValue("helperModel", out v) && int.TryParse(v, out n) && n >= 0 && n < helperModel.Items.Count) helperModel.SelectedIndex = n;
            if (kv.TryGetValue("comfyGpu", out v) && int.TryParse(v, out n) && n >= 0 && n < comfyGpu.Items.Count) comfyGpu.SelectedIndex = n;
            if (kv.TryGetValue("exact", out v)) exact.Checked = v == "True";
            if (kv.TryGetValue("exactMin", out v) && int.TryParse(v, out n) && n >= 49 && n <= 2048) exactMin.Value = n;
            if (kv.TryGetValue("noThink", out v)) noThink.Checked = v == "True";
            if (kv.TryGetValue("mtp", out v)) mtp.Checked = v == "True";
            if (kv.TryGetValue("web", out v)) web.Checked = v == "True" && File.Exists(McpPath);
            if (kv.TryGetValue("port", out v) && int.TryParse(v, out n) && n >= 1024 && n <= 65535) port.Value = n;
            if (kv.TryGetValue("share", out v)) share.Checked = v == "True";
            if (kv.TryGetValue("preset", out v) && int.TryParse(v, out n) && n >= 0 && n < PresetNames.Length) preset.SelectedIndex = n;
        }
        catch { }
    }
}
