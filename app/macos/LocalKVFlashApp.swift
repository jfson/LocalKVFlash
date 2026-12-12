import AppKit
import Foundation
import WebKit

final class NativeBridge: NSObject, WKScriptMessageHandler {
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        if message.name == "copyText", let str = message.body as? String {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(str, forType: .string)
        } else if message.name == "openExternal", let raw = message.body as? String,
                  let url = URL(string: raw),
                  (url.scheme == "https" || url.scheme == "http") {
            NSWorkspace.shared.open(url)
        }
    }
}

final class LocalKVFlashAppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var serverProcess: Process?
    private let port: Int = 8100
    private var baseURL: URL { URL(string: "http://127.0.0.1:\(port)/")! }
    private var healthURL: URL { URL(string: "http://127.0.0.1:\(port)/health")! }

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMenus()
        setupWindow()
        ensureServerRunningAndLoad()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let proc = serverProcess, proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(3.0)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
        }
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
        let bridge = NativeBridge()
        let contentController = WKUserContentController()
        contentController.add(bridge, name: "copyText")
        contentController.add(bridge, name: "openExternal")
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
        <div style="margin-top:6px;font-size:13px;color:#6e6e73;">Starting local engine...</div>
        </body></html>
        """
        webView.loadHTMLString(splash, baseURL: nil)
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func resolvePythonExecutable() -> String {
        let managed = NSHomeDirectory() + "/.localkvflash/venv/bin/python"
        if FileManager.default.isExecutableFile(atPath: managed) {
            return managed
        }
        if let configured = Bundle.main.object(forInfoDictionaryKey: "LKVFPythonExecutable") as? String,
           FileManager.default.isExecutableFile(atPath: configured) {
            return configured
        }
        let candidates = [
            NSHomeDirectory() + "/.local/bin/lkvf",
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
        ]
        for c in candidates where FileManager.default.isExecutableFile(atPath: c) {
            return c
        }
        return "/usr/bin/python3"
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
            if !self.checkHealthSync() {
                self.spawnEngine()
                for _ in 0..<60 {
                    if self.checkHealthSync() { break }
                    Thread.sleep(forTimeInterval: 0.2)
                }
            }
            DispatchQueue.main.async {
                self.webView.load(URLRequest(url: self.baseURL))
            }
        }
    }

    private func spawnEngine() {
        let python = resolvePythonExecutable()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: python)
        proc.arguments = ["-m", "localkvflash.cli", "run", "--async-load", "--draft-model", "auto", "--host", "127.0.0.1", "--port", "\(port)"]

        let logDir = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".localkvflash")
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        let logFile = logDir.appendingPathComponent("desktop-app.log")
        FileManager.default.createFile(atPath: logFile.path, contents: nil)
        if let fh = try? FileHandle(forWritingTo: logFile) {
            fh.seekToEndOfFile()
            proc.standardOutput = fh
            proc.standardError = fh
        }
        do {
            try proc.run()
            self.serverProcess = proc
        } catch {
            NSLog("LocalKVFlash failed to launch engine: \(error)")
        }
    }

    @objc private func reloadPage() {
        webView.load(URLRequest(url: baseURL))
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
