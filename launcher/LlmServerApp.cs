// LLM Server.exe: a small window that starts and stops llama-server through run-kt-server.ps1 (in the exe's folder).
// Build: killtests\launcher\build-launcher.ps1 (the C# 5 compiler that ships with Windows, no SDK needed).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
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
    public bool CanMtp;       // offer "MTP drafts" (the model has an MTP layer: Qwen4)
    public string Bin;        // the settings file's llama.cpp build, when it is not this folder's (Qwen4)
    public override string ToString() { return Name; }
}

class MainForm : Form
{
    readonly string dir = AppDomain.CurrentDomain.BaseDirectory;
    string Script { get { return Path.Combine(dir, "run-kt-server.ps1"); } }
    string IniPath { get { return Path.Combine(dir, "LLM Server.ini"); } }
    string LogPath { get { return Path.Combine(dir, "LLM Server.log"); } }
    string McpPath { get { return Path.Combine(dir, "mcp-search.json"); } }

    ComboBox preset, model, corr, ctx, cache;
    CheckBox exact, noThink, mtp, web;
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
    static readonly string[] CtxNames = { "16K tokens", "32K tokens", "64K tokens" };
    static readonly int[] CtxValues = { 16384, 32768, 65536 };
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

    public MainForm()
    {
        Text = "Local LLM server";
        Font = new Font("Segoe UI", 9f);
        AutoScaleMode = AutoScaleMode.None;
        ClientSize = new Size(620, 620);
        StartPosition = FormStartPosition.CenterScreen;
        try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch { }

        int lx = 14, cx = 150, y = 14, row = 32;
        ClientSize = new Size(620, 620 + row + row - 4);
        preset = AddCombo("Preset", lx, cx, y, 360); preset.Items.AddRange(PresetNames); y += row;
        model = AddCombo("Model", lx, cx, y, 300); y += row;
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
        Controls.Add(port); y += row + 6;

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

        model.Items.Add(new ModelChoice { Name = "Qwen3.5-35B-A3B (everyday)", Config = null, CanThink = true });
        AddModel("Qwen3-30B-A3B Instruct 2507", "kt-config-qwen3-instruct.json", false);
        AddModel("Qwen3-30B-A3B Thinking 2507", "kt-config-qwen3-thinking.json", false);
        AddModel("Qwen4-35B-A3B", "kt-config-qwen4.json", true, false, true);
        AddModel("Qwen4-35B-A3B hybrid (better answers, ~8% slower)", "kt-config-qwen4-hybrid.json", true, false, true);
        model.SelectedIndexChanged += delegate { UpdateThinkBox(); };
        exact.CheckedChanged += delegate { exactMin.Enabled = exact.Checked && startBtn.Enabled; };
        web.Enabled = File.Exists(McpPath);

        model.SelectedIndex = 0; corr.SelectedIndex = 0; ctx.SelectedIndex = 1; cache.SelectedIndex = 0; preset.SelectedIndex = 0;
        LoadSettings();
        preset.SelectedIndexChanged += delegate { if (preset.SelectedIndex == 1) ApplyAgentPreset(); };
        // changing a setting by hand makes it a custom setup again
        EventHandler custom = delegate { if (!applyingPreset && preset.SelectedIndex != 0) preset.SelectedIndex = 0; };
        foreach (var c in new[] { model, corr, ctx, cache }) c.SelectedIndexChanged += custom;
        foreach (var c in new[] { exact, noThink, mtp, web }) c.CheckedChanged += custom;
        UpdateThinkBox();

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

    void AddModel(string name, string file, bool canThink, bool canExact = true, bool canMtp = false)
    {
        string path = Path.Combine(dir, file);
        if (!File.Exists(path)) return;
        string bin = null;
        try
        {
            var mt = System.Text.RegularExpressions.Regex.Match(File.ReadAllText(path), @"""Bin""\s*:\s*""((?:[^""\\]|\\.)*)""");
            if (mt.Success) bin = mt.Groups[1].Value.Replace("\\\\", "\\");
        }
        catch { }
        model.Items.Add(new ModelChoice { Name = name, Config = path, CanThink = canThink, CanExact = canExact, CanMtp = canMtp, Bin = bin });
    }

    void UpdateThinkBox()
    {
        var m = model.SelectedItem as ModelChoice;
        noThink.Enabled = m != null && m.CanThink && startBtn.Enabled;
        if (m != null && !m.CanThink) noThink.Checked = false;
        bool ex = m == null || m.CanExact;
        exact.Enabled = ex && startBtn.Enabled;
        exactMin.Enabled = ex && exact.Checked && startBtn.Enabled;
        mtp.Enabled = m != null && m.CanMtp && startBtn.Enabled;   // stays checked for when a Qwen4 model is picked again
    }

    // folders whose llama-server processes are this window's: its own, and any model's separate build
    IEnumerable<string> ServerDirs()
    {
        yield return dir;
        foreach (var o in model.Items)
        {
            var m = o as ModelChoice;
            if (m != null && !string.IsNullOrEmpty(m.Bin)) yield return m.Bin;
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

    bool OwnRunning { get { return ps != null && !ps.HasExited; } }

    void Poll()
    {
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
            if (code == 200 && OwnRunning && !spillChecked) { spillChecked = true; CheckSpill(); }
            if (code == 200)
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

    // Once the model is loaded: how much of the server's GPU memory Windows put in system RAM. Healthy starts on
    // the B580 showed 90-150 MB there; slow ones 280 MB and up.
    void CheckSpill()
    {
        Task.Run(() =>
        {
            double shared = 0;
            var servers = OurServers();
            try
            {
                var cat = new PerformanceCounterCategory("GPU Process Memory");
                var names = cat.GetInstanceNames();
                foreach (var s in servers)
                    foreach (var n in names)
                        if (n.StartsWith("pid_" + s.Id + "_"))
                            using (var c = new PerformanceCounter("GPU Process Memory", "Shared Usage", n, true)) shared += c.NextValue();
            }
            catch { return -1.0; }
            finally { foreach (var s in servers) s.Dispose(); }
            return shared / (1024 * 1024);
        }).ContinueWith(t =>
        {
            if (IsDisposed || t.Result < 0) return;
            if (t.Result > 200)
                AppendLog(string.Format("WARNING: {0:N0} MB of the server's GPU memory is in system RAM, so replies will be slow. " +
                    "Stop and start again with a smaller context or KV cache (Auto picks one that fits), and close other programs that use the GPU.", t.Result));
            else
                AppendLog(string.Format("GPU memory check: OK ({0:N0} MB in system RAM)", t.Result));
        }, TaskScheduler.FromCurrentSynchronizationContext());
    }

    void SetStatus(string text, Color color, bool canStart, bool canStop, bool canChat = false)
    {
        status.Text = text; status.ForeColor = color;
        startBtn.Enabled = canStart && File.Exists(Script);
        stopBtn.Enabled = canStop;
        chatBtn.Enabled = canChat;
        agentBtn.Enabled = canChat && AgentScript != null;
        foreach (Control c in new Control[] { preset, model, corr, ctx, cache, exact, web, port }) c.Enabled = canStart;
        web.Enabled = canStart && File.Exists(McpPath);
        exactMin.Enabled = canStart && exact.Checked;
        UpdateThinkBox();
    }

    // ---- start / stop ----

    void StartServer()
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
        int context = CtxValues[ctx.SelectedIndex];
        string cacheType = cache.SelectedIndex == 0 ? (context > 32768 ? "q4_0" : context > 16384 ? "q8_0" : "f16") : (string)cache.SelectedItem;
        spillChecked = false;

        var a = new StringBuilder();   // the script's parameters
        if (m.Config != null) a.Append(" -Config \"").Append(m.Config).Append('"');
        a.Append(" -R ").Append(CorrValues[corr.SelectedIndex]);
        a.Append(" -Context ").Append(context);
        a.Append(" -CacheType ").Append(cacheType);
        a.Append(" -Port ").Append(port.Value);
        if (exact.Checked && m.CanExact) a.Append(" -ExactPrompt -ExactMin ").Append(exactMin.Value);
        if (noThink.Checked && m.CanThink) a.Append(" -NoThinking");
        if (mtp.Checked && m.CanMtp) a.Append(" -Mtp");
        if (web.Checked && File.Exists(McpPath)) a.Append(" -McpConfig \"").Append(McpPath).Append('"');

        log.Clear();
        userStopped = false;
        try { File.WriteAllText(LogPath, ""); } catch { }
        AppendLog(DateTime.Now.ToString("HH:mm:ss") + " run-kt-server.ps1" + a);

        var si = new ProcessStartInfo("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -File \"" + Script + "\"" + a)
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

    // ---- settings ----

    void SaveSettings()
    {
        try
        {
            var m = (ModelChoice)model.SelectedItem;
            File.WriteAllLines(IniPath, new[]
            {
                "preset=" + preset.SelectedIndex, "model=" + m.Name, "corr=" + corr.SelectedIndex, "ctx=" + ctx.SelectedIndex, "cache=" + cache.SelectedIndex,
                "exact=" + exact.Checked, "exactMin=" + exactMin.Value, "noThink=" + noThink.Checked, "mtp=" + mtp.Checked, "web=" + web.Checked, "port=" + port.Value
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
            if (kv.TryGetValue("model", out v)) for (int i = 0; i < model.Items.Count; i++) if (model.Items[i].ToString() == v) model.SelectedIndex = i;
            int n;
            if (kv.TryGetValue("corr", out v) && int.TryParse(v, out n) && n >= 0 && n < corr.Items.Count) corr.SelectedIndex = n;
            if (kv.TryGetValue("ctx", out v) && int.TryParse(v, out n) && n >= 0 && n < ctx.Items.Count) ctx.SelectedIndex = n;
            if (kv.TryGetValue("cache", out v) && int.TryParse(v, out n) && n >= 0 && n < cache.Items.Count) cache.SelectedIndex = n;
            if (kv.TryGetValue("exact", out v)) exact.Checked = v == "True";
            if (kv.TryGetValue("exactMin", out v) && int.TryParse(v, out n) && n >= 49 && n <= 2048) exactMin.Value = n;
            if (kv.TryGetValue("noThink", out v)) noThink.Checked = v == "True";
            if (kv.TryGetValue("mtp", out v)) mtp.Checked = v == "True";
            if (kv.TryGetValue("web", out v)) web.Checked = v == "True" && File.Exists(McpPath);
            if (kv.TryGetValue("port", out v) && int.TryParse(v, out n) && n >= 1024 && n <= 65535) port.Value = n;
            if (kv.TryGetValue("preset", out v) && int.TryParse(v, out n) && n >= 0 && n < PresetNames.Length) preset.SelectedIndex = n;
        }
        catch { }
    }
}
