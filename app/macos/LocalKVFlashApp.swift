import AppKit
import Foundation
import WebKit

final class NativeBridge: NSObject, WKScriptMessageHandler {
    var onRetryLaunch: (() -> Void)?

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        if message.name == "copyText", let str = message.body as? String {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(str, forType: .string)
        } else if message.name == "openExternal", let raw = message.body as? String,
                  let url = URL(string: raw),
                  (url.scheme == "https" || url.scheme == "http") {
            NSWorkspace.shared.open(url)
        } else if message.name == "retryLaunch" {
            onRetryLaunch?()
        }
    }
}

private struct LaunchCommand {
    let executable: String
    let arguments: [String]
    let label: String
}

final class LocalKVFlashAppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private let nativeBridge = NativeBridge()
    private var serverProcess: Process?
    private let port: Int = 8100
    private var baseURL: URL { URL(string: "http://127.0.0.1:\(port)/")! }
    private var healthURL: URL { URL(string: "http://127.0.0.1:\(port)/health")! }
    private var logFileURL: URL {
        let logDir = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".localkvflash")
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        return logDir.appendingPathComponent("desktop-app.log")
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMenus()
        setupWindow()
        ensureServerRunningAndLoad()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        terminateManagedServer()
    }

    private func terminateManagedServer() {
        if let proc = serverProcess, proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(3.0)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
        }
        serverProcess = nil
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        // App menu
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu(title: "LocalKVFlash")
        appMenu.addItem(withTitle: "Reload Console", action: #selector(reloadPage), keyEquivalent: "r")
        appMenu.addItem(withTitle: "Open in Browser", action: #selector(openInBrowser), keyEquivalent: "o")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "Quit LocalKVFlash", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu

        // Edit menu (enables ⌘C / ⌘V / ⌘X / ⌘A in WKWebView inputs)
        let editMenuItem = NSMenuItem()
        mainMenu.addItem(editMenuItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu

        NSApp.mainMenu = mainMenu
    }

    private func setupWindow() {
        nativeBridge.onRetryLaunch = { [weak self] in
            self?.showSplash(status: "Retrying local engine startup...")
            self?.ensureServerRunningAndLoad()
        }

        let contentController = WKUserContentController()
        contentController.add(nativeBridge, name: "copyText")
        contentController.add(nativeBridge, name: "openExternal")
        contentController.add(nativeBridge, name: "retryLaunch")
        let config = WKWebViewConfiguration()
        config.userContentController = contentController

        let rect = NSRect(x: 0, y: 0, width: 1020, height: 760)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "LocalKVFlash"
        window.minSize = NSSize(width: 760, height: 560)
        window.backgroundColor = NSColor(calibratedRed: 0.96, green: 0.96, blue: 0.97, alpha: 1.0)
        window.center()

        webView = WKWebView(frame: rect, configuration: config)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.autoresizingMask = [.width, .height]
        window.contentView = webView

        showSplash(status: "Starting local engine...")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func showSplash(status: String) {
        let escaped = escapeHTML(status)
        let splash = """
        <!doctype html><html><body style="margin:0;height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;font-family:-apple-system,sans-serif;background:#f5f5f7;color:#1d1d1f;">
        <svg width="74" height="74" viewBox="0 0 100 100" fill="none" stroke="#1d1d1f" stroke-linecap="round" stroke-linejoin="round" style="margin-bottom:8px;">
          <path d="M24 77 C24 53 41 36 61 30" stroke-width="3.6"/>
          <path d="M58 20 Q72 11 84 15 Q80 29 69 36" stroke-width="3.4"/>
          <path d="M58 20 Q60 30 69 36" stroke-width="3.4"/>
          <circle cx="71" cy="21.5" r="2.4" stroke-width="2.4"/>
          <path d="M82 19 Q89 22 89 29" stroke-width="1.9"/>
          <path d="M56 33 Q47 25 37 21 M56 33 Q61 42 62 53" stroke-width="2.8"/>
          <path d="M48 39 Q38 32 28 29 M48 39 Q53 49 53 60" stroke-width="2.6"/>
          <path d="M40 46 Q30 41 21 40 M40 46 Q45 56 45 65" stroke-width="2.4"/>
          <path d="M33 55 Q25 51 17 52 M33 55 Q37 63 38 70" stroke-width="2.2"/>
          <path d="M28 65 Q21 63 15 64 M28 65 Q32 71 34 75" stroke-width="2.0"/>
          <path d="M47 17 Q30 19 21 35" stroke-width="1.9"/>
          <path d="M24 77 Q15 76 9 68 M24 77 Q24 88 37 90" stroke-width="3.2"/>
          <path d="M23 78 L12 79 M24 78 L17 87 M25 78 L25 90" stroke-width="1.8"/>
        </svg>
        <div style="font-size:20px;font-weight:600;letter-spacing:-0.02em;">LocalKVFlash</div>
        <div id="status" style="margin-top:6px;font-size:13px;color:#6e6e73;">\(escaped)</div>
        </body></html>
        """
        DispatchQueue.main.async {
            self.webView.loadHTMLString(splash, baseURL: nil)
        }
    }

    private func showErrorPage(title: String, detail: String) {
        let t = escapeHTML(title)
        let d = escapeHTML(detail)
        let lp = escapeHTML(logFileURL.path)
        let html = """
        <!doctype html><html><body style="margin:0;height:100vh;display:flex;align-items:center;justify-content:center;font-family:-apple-system,sans-serif;background:#f5f5f7;color:#1d1d1f;">
        <div style="max-width:540px;background:#fff;border:1px solid #e5e5ea;border-radius:16px;padding:28px 30px;box-shadow:0 8px 24px rgba(0,0,0,.06);">
          <div style="font-size:18px;font-weight:600;margin-bottom:8px;">\(t)</div>
          <div style="font-size:13px;line-height:1.55;color:#48484a;margin-bottom:16px;">\(d)</div>
          <div style="font-size:12px;color:#6e6e73;margin-bottom:6px;">Install or repair runtime in Terminal:</div>
          <pre style="margin:0 0 14px;padding:10px 12px;background:#1d1d1f;color:#f5f5f7;border-radius:10px;font-size:12px;overflow:auto;">pip install "localkvflash[mlx]"</pre>
          <div style="font-size:11px;color:#8e8e93;margin-bottom:18px;word-break:break-all;">Log: \(lp)</div>
          <div style="display:flex;gap:10px;">
            <button onclick="window.webkit.messageHandlers.retryLaunch.postMessage('retry')" style="padding:8px 16px;border-radius:8px;border:none;background:#1d1d1f;color:#fff;font-size:13px;font-weight:500;cursor:pointer;">Retry</button>
            <button onclick="window.webkit.messageHandlers.copyText.postMessage('pip install &quot;localkvflash[mlx]&quot;')" style="padding:8px 14px;border-radius:8px;border:1px solid #d1d1d6;background:#fff;color:#1d1d1f;font-size:13px;cursor:pointer;">Copy Install Command</button>
          </div>
        </div></body></html>
        """
        DispatchQueue.main.async {
            self.webView.loadHTMLString(html, baseURL: nil)
        }
    }

    private func escapeHTML(_ text: String) -> String {
        return text
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
    }

    private func runQuickProbe(executable: String, arguments: [String], timeout: TimeInterval = 3.0) -> Bool {
        guard FileManager.default.isExecutableFile(atPath: executable) else { return false }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
        } catch {
            return false
        }
        let deadline = Date().addingTimeInterval(timeout)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if proc.isRunning {
            proc.terminate()
            return false
        }
        return proc.terminationStatus == 0
    }

    private func canImportLocalKVFlash(pythonPath: String) -> Bool {
        return runQuickProbe(executable: pythonPath, arguments: ["-c", "import localkvflash"])
    }

    private func standardRunArguments() -> [String] {
        return ["run", "--async-load", "--draft-model", "auto", "--host", "127.0.0.1", "--port", "\(port)"]
    }

    private func resolveLaunchCommand() -> LaunchCommand? {
        let runArgs = standardRunArguments()
        let home = NSHomeDirectory()

        // 1. Managed LocalKVFlash virtualenv Python (highest priority)
        let managedPy = home + "/.localkvflash/venv/bin/python"
        if canImportLocalKVFlash(pythonPath: managedPy) {
            return LaunchCommand(
                executable: managedPy,
                arguments: ["-m", "localkvflash.cli"] + runArgs,
                label: "managed venv python"
            )
        }

        // 2. Build-time configured Python (local dev builds only; skipped if missing or broken)
        if let configured = Bundle.main.object(forInfoDictionaryKey: "LKVFPythonExecutable") as? String,
           !configured.isEmpty,
           canImportLocalKVFlash(pythonPath: configured) {
            return LaunchCommand(
                executable: configured,
                arguments: ["-m", "localkvflash.cli"] + runArgs,
                label: "configured python"
            )
        }

        // 3. Standalone CLI entrypoints (`lkvf run ...`, NEVER `-m localkvflash.cli`)
        let cliCandidates = [
            home + "/.localkvflash/venv/bin/lkvf",
            home + "/.local/bin/lkvf",
            "/opt/homebrew/bin/lkvf",
            "/usr/local/bin/lkvf",
        ]
        for cli in cliCandidates where runQuickProbe(executable: cli, arguments: ["--version"]) {
            return LaunchCommand(
                executable: cli,
                arguments: runArgs,
                label: "standalone lkvf CLI"
            )
        }

        // 4. System / Homebrew Python with localkvflash installed
        let pyCandidates = [
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
        ]
        for py in pyCandidates where canImportLocalKVFlash(pythonPath: py) {
            return LaunchCommand(
                executable: py,
                arguments: ["-m", "localkvflash.cli"] + runArgs,
                label: "system python3"
            )
        }

        return nil
    }

    private func bootstrapManagedVenv() -> LaunchCommand? {
        let home = NSHomeDirectory()
        let venvDir = home + "/.localkvflash/venv"
        let venvPy = venvDir + "/bin/python"

        let uvCandidates = [
            home + "/.local/bin/uv",
            "/opt/homebrew/bin/uv",
            "/usr/local/bin/uv",
        ]
        let uvBin = uvCandidates.first { FileManager.default.isExecutableFile(atPath: $0) }
        let sysPy = ["/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"]
            .first { FileManager.default.isExecutableFile(atPath: $0) }

        showSplash(status: "First-time setup: installing LocalKVFlash runtime (PyPI)...")
        appendLog("[LocalKVFlashApp] No installed localkvflash runtime found; bootstrapping \(venvDir)\n")

        let createOk: Bool
        if let uv = uvBin {
            createOk = runLoggedCommand(executable: uv, arguments: ["venv", venvDir])
        } else if let py = sysPy {
            createOk = runLoggedCommand(executable: py, arguments: ["-m", "venv", venvDir])
        } else {
            appendLog("[LocalKVFlashApp] Neither uv nor python3 found on PATH.\n")
            return nil
        }
        guard createOk else { return nil }

        let installOk: Bool
        if let uv = uvBin {
            installOk = runLoggedCommand(
                executable: uv,
                arguments: ["pip", "install", "--python", venvPy, "localkvflash[mlx]"]
            )
        } else {
            installOk = runLoggedCommand(
                executable: venvPy,
                arguments: ["-m", "pip", "install", "--upgrade", "localkvflash[mlx]"]
            )
        }
        guard installOk, canImportLocalKVFlash(pythonPath: venvPy) else { return nil }

        return LaunchCommand(
            executable: venvPy,
            arguments: ["-m", "localkvflash.cli"] + standardRunArguments(),
            label: "bootstrapped venv python"
        )
    }

    private func appendLog(_ message: String) {
        let url = logFileURL
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        if let fh = try? FileHandle(forWritingTo: url), let data = message.data(using: .utf8) {
            fh.seekToEndOfFile()
            fh.write(data)
            try? fh.close()
        }
    }

    private func runLoggedCommand(executable: String, arguments: [String]) -> Bool {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        let url = logFileURL
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        if let fh = try? FileHandle(forWritingTo: url) {
            fh.seekToEndOfFile()
            proc.standardOutput = fh
            proc.standardError = fh
        }
        do {
            try proc.run()
            proc.waitUntilExit()
            return proc.terminationStatus == 0
        } catch {
            appendLog("[LocalKVFlashApp] Failed to run \(executable): \(error)\n")
            return false
        }
    }

    private func checkHealthSync() -> Bool {
        let sem = DispatchSemaphore(value: 0)
        var ok = false
        var req = URLRequest(url: healthURL)
        req.timeoutInterval = 0.4
        URLSession.shared.dataTask(with: req) { _, resp, _ in
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                ok = true
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 0.5)
        return ok
    }

    private func ensureServerRunningAndLoad() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }
            if self.checkHealthSync() {
                DispatchQueue.main.async {
                    self.webView.load(URLRequest(url: self.baseURL))
                }
                return
            }

            let launchCmd = self.resolveLaunchCommand() ?? self.bootstrapManagedVenv()
            guard let cmd = launchCmd else {
                self.showErrorPage(
                    title: "LocalKVFlash Runtime Not Found",
                    detail: "Could not locate or automatically install the Python `localkvflash` runtime on this Mac. Install it once in Terminal, then click Retry."
                )
                return
            }

            self.showSplash(status: "Starting local engine (\(cmd.label))...")
            guard self.spawnEngine(command: cmd) else {
                self.showErrorPage(
                    title: "Failed to Start Local Engine",
                    detail: "Unable to launch `\(cmd.executable)`. Check the desktop app log below for details."
                )
                return
            }

            var healthy = false
            for _ in 0..<75 {
                if self.checkHealthSync() {
                    healthy = true
                    break
                }
                if let proc = self.serverProcess, !proc.isRunning {
                    break
                }
                Thread.sleep(forTimeInterval: 0.2)
            }

            if healthy {
                DispatchQueue.main.async {
                    self.webView.load(URLRequest(url: self.baseURL))
                }
            } else {
                self.showErrorPage(
                    title: "Local Engine Did Not Become Ready",
                    detail: "The background process exited or timed out before responding on http://127.0.0.1:\(self.port)/health. Inspect the log below and click Retry."
                )
            }
        }
    }

    private func spawnEngine(command: LaunchCommand) -> Bool {
        terminateManagedServer()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: command.executable)
        proc.arguments = command.arguments
        appendLog("[LocalKVFlashApp] Launching (\(command.label)): \(command.executable) \(command.arguments.joined(separator: " "))\n")

        let url = logFileURL
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        if let fh = try? FileHandle(forWritingTo: url) {
            fh.seekToEndOfFile()
            proc.standardOutput = fh
            proc.standardError = fh
        }
        do {
            try proc.run()
            self.serverProcess = proc
            return true
        } catch {
            appendLog("[LocalKVFlashApp] Launch error: \(error)\n")
            NSLog("LocalKVFlash failed to launch engine: \(error)")
            return false
        }
    }

    @objc private func reloadPage() {
        if checkHealthSync() {
            webView.load(URLRequest(url: baseURL))
        } else {
            showSplash(status: "Reconnecting to local engine...")
            ensureServerRunningAndLoad()
        }
    }

    @objc private func openInBrowser() {
        NSWorkspace.shared.open(baseURL)
    }

    // Open any external http(s) link (e.g. GitHub repos) in the user's default browser
    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        if let url = navigationAction.request.url,
           let scheme = url.scheme?.lowercased(),
           (scheme == "https" || scheme == "http"),
           let host = url.host?.lowercased(),
           host != "127.0.0.1" && host != "localhost" {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if let url = navigationAction.request.url,
           let scheme = url.scheme?.lowercased(),
           (scheme == "https" || scheme == "http") {
            NSWorkspace.shared.open(url)
        }
        return nil
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = LocalKVFlashAppDelegate()
app.delegate = delegate
app.run()
