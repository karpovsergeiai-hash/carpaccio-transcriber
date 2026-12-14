import Cocoa

let app = NSApplication.shared
let fm = FileManager.default
let resources = Bundle.main.resourceURL!
let base = fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/CarpaccioTranscriber")
let log = base.appendingPathComponent("startup.log")
let ready = base.appendingPathComponent(".installed")
let build = Bundle.main.infoDictionary!["CFBundleVersion"] as! String
let checkOnly = CommandLine.arguments.contains("--check-install")
let python = base.appendingPathComponent(".venv/bin/python")
let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 510, height: 148),
                      styleMask: [.titled, .miniaturizable], backing: .buffered, defer: false)
let label = NSTextField(labelWithString: "Готовим Carpaccio Transcriber…")
let progress = NSProgressIndicator()
var child: Process?
var timer: Timer?

func fail(_ reason: String) -> Never {
    if checkOnly {
        fputs(reason + "\n", stderr)
        exit(1)
    }
    let alert = NSAlert()
    alert.messageText = reason
    alert.informativeText = "Проверьте интернет и свободное место. Чтобы повторить попытку, запустите программу ещё раз."
    alert.addButton(withTitle: "Открыть журнал")
    alert.addButton(withTitle: "Закрыть")
    if alert.runModal() == .alertFirstButtonReturn { NSWorkspace.shared.open(log) }
    exit(1)
}

func launch(_ executable: URL, _ args: [String], installing: Bool) {
    do {
        let p = Process()
        p.executableURL = executable
        p.arguments = args
        p.currentDirectoryURL = base
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = base.path + "/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        env["PYTHONUTF8"] = "1"
        env.removeValue(forKey: "PYTHONHOME")
        env.removeValue(forKey: "PYTHONPATH")
        p.environment = env
        let out = try FileHandle(forWritingTo: log)
        out.seekToEndOfFile()
        p.standardOutput = out
        p.standardError = out
        p.terminationHandler = { process in
            DispatchQueue.main.async {
                timer?.invalidate()
                if process.terminationStatus != 0 {
                    fail(installing ? "Установка прервалась" : "Не удалось запустить программу")
                }
                if installing {
                    do { try build.write(to: ready, atomically: true, encoding: .utf8) }
                    catch { fail(error.localizedDescription) }
                    if checkOnly { exit(0) }
                    window.orderOut(nil)
                    app.setActivationPolicy(.accessory)
                    launch(python, ["gui.py"], installing: false)
                } else { exit(0) }
            }
        }
        child = p
        try p.run()
        out.closeFile()
    } catch { fail(error.localizedDescription) }
}

do {
    try fm.createDirectory(at: base, withIntermediateDirectories: true)
    try Data().write(to: log)
} catch { fail(error.localizedDescription) }
let installed = (try? String(contentsOf: ready, encoding: .utf8)) == build
if checkOnly || !installed || !fm.isExecutableFile(atPath: python.path) || !fm.fileExists(atPath: base.appendingPathComponent("gui.py").path) {
    if !checkOnly {
        app.setActivationPolicy(.regular)
        window.title = "Carpaccio Transcriber"
        window.center()
        label.frame = NSRect(x: 24, y: 92, width: 462, height: 30)
        label.font = .boldSystemFont(ofSize: 14)
        let note = NSTextField(labelWithString: "Первый запуск требует интернета. Загрузка может занять несколько минут.")
        note.frame = NSRect(x: 24, y: 16, width: 465, height: 36)
        note.maximumNumberOfLines = 2
        note.lineBreakMode = .byWordWrapping
        progress.frame = NSRect(x: 24, y: 58, width: 462, height: 22)
        progress.startAnimation(nil)
        for item in [label, note, progress] as [NSView] { window.contentView?.addSubview(item) }
        window.makeKeyAndOrderFront(nil)
        app.activate(ignoringOtherApps: true)
        timer = Timer.scheduledTimer(withTimeInterval: 0.6, repeats: true) { _ in
            if let text = try? String(contentsOf: log, encoding: .utf8),
               let status = text.split(separator: "\n").last(where: { $0.contains("/5] ") }) {
                label.stringValue = String(status)
            }
        }
    }
    launch(URL(fileURLWithPath: "/bin/bash"), [resources.appendingPathComponent("setup_mac.sh").path, base.path], installing: true)
} else {
    app.setActivationPolicy(.accessory)
    launch(python, ["gui.py"], installing: false)
}
app.run()
