import AppKit
import Foundation

struct LaunchOptions: Equatable, Sendable {
    enum Mode: String, CaseIterable, Identifiable {
        case gpu, ane, baseline
        var id: Self { self }
        var title: String {
            switch self {
            case .gpu: "GPU"
            case .ane: "GPU + NPU（實驗）"
            case .baseline: "純 GPU 基準"
            }
        }
    }
    static let windows = [32, 64, 128, 192]
    var model = ""
    var adapter = ""
    var mode = Mode.gpu
    var contextK = 32
    var portText = "8089"
    var documents = false
    var metalTiles = false

    var port: UInt16? {
        guard portText.allSatisfy({ $0.isASCII && $0.isNumber }),
              let value = UInt16(portText), value >= 1024 else { return nil }
        return value
    }
    var displayModel: String { URL(fileURLWithPath: model).lastPathComponent }

    mutating func restoreBaseline() {
        mode = .baseline
        documents = false
        metalTiles = false
    }

    func arguments() throws -> [String] {
        guard let port else { throw LocalFailure.message("連接埠請填 1024 到 65535 的整數。") }
        guard Self.windows.contains(contextK) else { throw LocalFailure.message("請重新選擇上下文長度。") }
        guard !model.isEmpty else { throw LocalFailure.message("請選擇本機模型資料夾。") }
        if mode == .ane && adapter.isEmpty {
            throw LocalFailure.message("GPU + NPU 需要混合 6/8-bit 模型和 v3.2 錯字補丁。請選擇補丁或使用 GPU。")
        }
        var args = ["local", "--model", model]
        if !adapter.isEmpty { args += ["--adapter", adapter] }
        args += ["--mode", mode.rawValue, "--context", "\(contextK * 1024)", "--port", "\(port)"]
        if documents && mode != .baseline { args.append("--documents") }
        if mode == .ane && metalTiles {
            args += ["--ht35-tail", "--ht35-wide"]
        }
        return args
    }

    // Mirrors ht_config.hpp. Neither a file name nor text_config determines mixed mode.
    // Tensor layout, all scaling options and the actual patch remain engine checks.
    func validateQuantization(_ config: [String: Any]) throws {
        let groups = ["quantization", "quantization_config"].compactMap { config[$0] as? [String: Any] }
        func bits(_ group: [String: Any]) -> Double? { (group["bits"] as? NSNumber)?.doubleValue }
        guard groups.contains(where: { bits($0) == 6 }) else {
            if !adapter.isEmpty || mode == .ane {
                let model = groups.contains(where: { bits($0) == 4 }) ? "4-bit 模型" : "這份模型設定"
                throw LocalFailure.message("\(model)不支援這個輸出補丁。請選擇混合 6/8-bit 模型，或移除補丁並改用 GPU。")
            }
            return
        }
        func valid(_ q: [String: Any], root: Bool) -> Bool {
            (bits(q) == 6 || (!root && bits(q) == 8)) &&
                (q["group_size"] as? NSNumber)?.doubleValue == 64 &&
                (q["mode"] == nil || (q["mode"] as? String) == "affine")
        }
        for group in groups {
            let layers = group.values.compactMap { $0 as? [String: Any] }
            guard valid(group, root: true), layers.allSatisfy({ valid($0, root: false) }) else {
                throw LocalFailure.message("混合精度設定不相容。請選擇 MLX affine、每組 64 個數值的 6/8-bit 模型。")
            }
        }
    }

    func validateFiles() throws {
        let fm = FileManager.default
        func regular(_ url: URL) -> Bool {
            let resolved = url.resolvingSymlinksInPath()
            return (try? resolved.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true
                && fm.isReadableFile(atPath: resolved.path)
        }
        func json(_ url: URL) throws -> [String: Any] {
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe),
                  let dict = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
                throw LocalFailure.message("無法讀取 \(url.lastPathComponent)，請確認檔案完整且格式正確。")
            }
            return dict
        }
        for (label, path) in [("模型", model), ("補丁", adapter)] where !path.isEmpty {
            var isDir: ObjCBool = false
            guard path.hasPrefix("/"), FileManager.default.fileExists(atPath: path, isDirectory: &isDir),
                  isDir.boolValue else {
                throw LocalFailure.message("找不到\(label)資料夾，請確認磁碟已連接並重新選擇。")
            }
        }
        let root = URL(fileURLWithPath: model, isDirectory: true)
        let config = root.appendingPathComponent("config.json")
        guard regular(config), regular(root.appendingPathComponent("tokenizer.json")),
              let files = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil),
              files.contains(where: { $0.pathExtension == "safetensors" && regular($0) }) else {
            throw LocalFailure.message("模型資料夾需要 config.json、tokenizer.json 和 .safetensors 權重。請選到檔案所在的那一層。")
        }
        try validateQuantization(json(config))
        if !adapter.isEmpty {
            let patch = URL(fileURLWithPath: adapter, isDirectory: true)
            let metadata = patch.appendingPathComponent("adapter_config.json")
            guard regular(metadata), regular(patch.appendingPathComponent("adapter_model.safetensors")) else {
                throw LocalFailure.message("補丁資料夾需要 adapter_config.json 和 adapter_model.safetensors。")
            }
            let info = try json(metadata)
            guard info["base_model_name_or_path"] as? String == "Qwen/Qwen4-35B-A3B",
                  info["peft_type"] as? String == "LORA",
                  info["target_modules"] as? [String] == ["lm_head"] else {
                throw LocalFailure.message("補丁不相容。請選擇 Qwen4-35B-A3B 專用的 lm_head LoRA 輸出補丁。")
            }
        }
    }

    func preflight() throws {
        try validateFiles()
        if let port { try LocalAPI.checkPort(port) }
    }
}

// A single retained pipe, drained throughout inference. Discard the startup tail once ready,
// so messages aren't retained in a diagnostic buffer or written to disk.
private final class StartupTail: @unchecked Sendable {
    private let lock = NSLock()
    private var data: Data? = Data()

    func append(_ bytes: Data) {
        lock.withLock {
            guard data != nil else { return }
            data?.append(bytes)
            if let count = data?.count, count > 4096 { data?.removeFirst(count - 4096) }
        }
    }

    func take() -> String {
        lock.withLock {
            defer { data = nil }
            guard let data else { return "" }
            return String(decoding: data, as: UTF8.self)
                .split(whereSeparator: \.isNewline).suffix(2)
                .map { String($0.prefix(240)) }.joined(separator: "\n")
        }
    }
}

@MainActor
final class Runtime: ObservableObject {
    enum Phase { case idle, loading, online, stopping }
    @Published var options: LaunchOptions
    @Published private(set) var phase: Phase = .idle
    @Published private(set) var retryStop = false
    var enginePID: pid_t? { child?.processIdentifier }
    @Published private(set) var model: LocalModel?
    @Published private(set) var chat: [ChatLine] = []
    @Published private(set) var replying = false
    @Published private(set) var since = Date()
    @Published var draft = ""
    @Published var lookup = TableLookup()
    @Published private(set) var readingTable = false
    private(set) var reachedLimit = false
    @Published var notice = ""

    private var child: Process?
    private var tail: StartupTail?
    private var startup: Task<Void, Never>?
    private var reply: Task<Void, Never>?
    private var watchdog: Task<Void, Never>?
    private var restart = false
    private var quitting = false
    private var pendingQuit = false
    private var api: LocalAPI?

    init() {
        let prefs = UserDefaults.standard
        var saved = LaunchOptions()
        saved.model = prefs.string(forKey: "modelDirectory") ?? ""
        saved.adapter = prefs.string(forKey: "adapterDirectory") ?? ""
        options = saved
    }

    var endpoint: String { "http://127.0.0.1:\(options.port.map(String.init) ?? "…")/v1" }

    func folder(adapter: Bool) {
        guard phase == .idle else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = false
        panel.message = adapter ? "選擇 v3.2 PEFT 補丁資料夾" : "選擇含 config.json 和權重的 MLX 模型資料夾"
        panel.prompt = "選擇"
        panel.treatsFilePackagesAsDirectories = true
        guard panel.runModal() == .OK, let url = panel.url, url.isFileURL else { return }
        if adapter { options.adapter = url.path }
        else if options.model != url.path {
            readingTable = false
            lookup = TableLookup()
            clear()
            options.model = url.path
        }
        rememberFolders()
    }

    func clearModel() {
        guard phase == .idle else { return }
        readingTable = false
        lookup = TableLookup()
        clear()
        options.model = ""
        options.adapter = ""
        rememberFolders()
    }

    func clearAdapter() {
        guard phase == .idle else { return }
        options.adapter = ""
        rememberFolders()
    }

    private func rememberFolders() {
        notice = ""
        UserDefaults.standard.set(options.model, forKey: "modelDirectory")
        UserDefaults.standard.set(options.adapter, forKey: "adapterDirectory")
    }

    func start() {
        guard phase == .idle, !quitting else { return }
        if options.model.isEmpty {
            folder(adapter: false)
            guard !options.model.isEmpty else { return }
        }
        restart = false
        let chosen = options
        notice = ""
        since = Date()
        phase = .loading
        startup = Task {
            do {
                try Task.checkCancellation()
                let args = try chosen.arguments()
                try await Task.detached { try chosen.preflight() }.value
                try Task.checkCancellation()
                guard let port = chosen.port else { throw LocalFailure.malformed }
                let client = try launch(args, port)
                let engine = try await Self.waitUntilReady(client)
                try Task.checkCancellation()
                _ = tail?.take()
                model = engine
                api = client
                phase = .online
            } catch {
                guard !Task.isCancelled else { return }
                notice = error.localizedDescription
                stop()
            }
        }
    }

    private func launch(_ args: [String], _ port: UInt16) throws -> LocalAPI {
        guard let exe = Bundle.main.executableURL else { throw LocalFailure.message("找不到Lunamica主程式。") }
        let program = exe.deletingLastPathComponent().appendingPathComponent("lunamica")
        guard FileManager.default.isExecutableFile(atPath: program.path) else {
            throw LocalFailure.message("找不到推理引擎，請重新解壓縮整份Lunamica App。")
        }
        let task = Process()
        task.executableURL = program
        task.arguments = args
        let environment = ProcessInfo.processInfo.environment
        task.environment = [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": environment["HOME"] ?? NSHomeDirectory(),
            "TMPDIR": environment["TMPDIR"] ?? NSTemporaryDirectory(),
            "LUNAMICA_APP_PARENT": String(getpid())
        ]
        task.standardInput = FileHandle.nullDevice
        let pipe = Pipe()
        let tail = StartupTail()
        pipe.fileHandleForReading.readabilityHandler = { input in
            let data = input.availableData
            if data.isEmpty { input.readabilityHandler = nil }
            else { tail.append(data) }
        }
        task.standardError = pipe
        task.standardOutput = pipe
        task.terminationHandler = { [weak self] process in
            Task { @MainActor in self?.ended(process) }
        }
        do { try task.run() }
        catch {
            pipe.fileHandleForReading.readabilityHandler = nil
            throw error
        }
        self.child = task
        self.tail = tail
        return LocalAPI(port: port, pid: task.processIdentifier)
    }

    private nonisolated static func waitUntilReady(_ client: LocalAPI) async throws -> LocalModel {
        let deadline = ContinuousClock.now + .seconds(1800)
        var unverified = 0
        while .now < deadline {
            try Task.checkCancellation()
            do { return try client.model(until: deadline) }
            catch LocalFailure.waiting { }
            catch LocalFailure.unrelated where unverified < 3 {
                // Allow transient inspection failures only. No bytes were sent.
                unverified += 1
            }
            try await Task.sleep(for: .milliseconds(450))
        }
        throw LocalFailure.message("載入時間超過 30 分鐘。請改用純 GPU 基準或縮短上下文。")
    }

    func baseline() {
        cancelReply()
        readingTable = false
        options.restoreBaseline()
        notice = ""
        if phase == .online || phase == .loading { stop(restart: true) }
    }

    func stop(restart: Bool = false) {
        self.restart = restart
        if phase == .stopping && !retryStop { return }
        if retryStop { notice = "" }
        retryStop = false
        startup?.cancel()
        cancelReply()
        readingTable = false
        api = nil
        model = nil
        guard let child else {
            phase = .idle
            if restart { start() }
            return
        }
        phase = .stopping
        if child.isRunning { child.terminate() }
        // AppKit can be in its termination run loop. Keep the stop deadline off the UI actor.
        watchdog = Task.detached { [weak self] in
            try? await Task.sleep(for: .seconds(8))
            guard !Task.isCancelled else { return }
            // A stuck warmup may delay a graceful stop. Never signal a listener found by port.
            var info = proc_bsdinfo()
            let size = Int32(MemoryLayout<proc_bsdinfo>.size)
            let pid = child.processIdentifier
            if child.isRunning, pid > 0, proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
               info.pbi_ppid == UInt32(getpid()), !Task.isCancelled, child.isRunning {
                kill(pid, SIGKILL)
            }
            try? await Task.sleep(for: .seconds(3))
            guard !Task.isCancelled else { return }
            await self?.stopDeadline(child)
        }
    }

    private func stopDeadline(_ process: Process) {
        guard process === child, phase == .stopping else { return }
        if !process.isRunning { ended(process); return }
        // Keep ownership until the exit callback. Never start a second server over a stuck one.
        restart = false
        retryStop = true
        notice = "引擎尚未結束。請再試一次停止，或結束Lunamica。"
        if quitting { replyToQuit() }
    }

    private func replyToQuit() {
        guard pendingQuit else { return }
        pendingQuit = false
        NSApp.reply(toApplicationShouldTerminate: true)
    }

    private func ended(_ process: Process) {
        guard process === child else { return }
        let expected = phase == .stopping
        startup?.cancel()
        watchdog?.cancel()
        cancelReply()
        readingTable = false
        child = nil
        model = nil
        api = nil
        if !expected {
            let detail = tail?.take() ?? ""
            notice = "引擎已結束（\(process.terminationStatus)）。" +
                (detail.isEmpty ? "請檢查模型、補丁和可用記憶體。" : "\n" + detail)
        }
        tail = nil
        if retryStop { notice = "" }
        retryStop = false
        phase = .idle
        if quitting { replyToQuit() }
        else if restart { restart = false; start() }
    }

    func quit() -> NSApplication.TerminateReply {
        quitting = true
        restart = false
        if retryStop { return .terminateNow }
        stop()
        guard child != nil else { return .terminateNow }
        pendingQuit = true
        return .terminateLater
    }

    var allowsLookup: Bool { options.documents && options.mode != .baseline }

    func setLookup(_ enabled: Bool) {
        guard !replying, !enabled || allowsLookup else { return }
        readingTable = enabled
        notice = ""
    }

    func clear() {
        cancelReply()
        if readingTable { lookup = TableLookup() }
        else {
            chat.removeAll()
            draft = ""
        }
        notice = ""
    }

    func cancelReply() {
        reply?.cancel()
        reply = nil
        if replying, !readingTable, chat.last?.isUser == false, chat.last?.text.isEmpty == true {
            chat.removeLast()
            if let line = chat.last, line.isUser {
                if draft.isEmpty { draft = line.text }
                chat.removeLast()
            }
        }
        replying = false
    }

    func send(chatSettings: ReplySettings = .chat) {
        guard phase == .online, !replying, let api, let model, child?.isRunning == true else { return }
        let table = readingTable
        let settings: ReplySettings = table ? .lookup : chatSettings
        let lines: [ChatLine]
        var dropped = 0
        if table {
            guard allowsLookup, let request = lookup.request() else {
                notice = "請先貼上文件並輸入問題。"
                return
            }
            lookup.answer = ""
            lines = request
        } else {
            let input = draft.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !input.isEmpty else { return }
            draft = ""
            chat.append(ChatLine(isUser: true, text: input))
            let recent = LocalAPI.recentHistory(chat, context: model.context_length ?? options.contextK * 1024,
                                                reply: settings.limit)
            lines = recent.lines
            dropped = recent.dropped
            chat.append(ChatLine(isUser: false, text: ""))
        }
        reachedLimit = false
        notice = dropped > 0 ? "對話較長，最早的 \(dropped) 則訊息已不再送給模型。" : ""
        replying = true
        since = Date()
        reply = Task {
            guard !Task.isCancelled else { return }
            // Publish complete snapshots, not one UI invalidation per token. Even when the UI
            // falls behind, the latest snapshot always contains every byte of the answer.
            let (parts, writer) = AsyncStream<String>.makeStream(bufferingPolicy: .bufferingNewest(1))
            let work = Task.detached {
                var answer = ""
                var next = ContinuousClock.now
                defer {
                    if !answer.isEmpty { writer.yield(answer) }
                    writer.finish()
                }
                return try api.chat(model: model.id, lines: lines, settings: settings) { part in
                    answer.append(part)
                    let now = ContinuousClock.now
                    if now >= next {
                        writer.yield(answer)
                        next = now + .milliseconds(50)
                    }
                }
            }
            await withTaskCancellationHandler {
                do {
                    for await answer in parts {
                        try Task.checkCancellation()
                        if table { lookup.answer = answer }
                        else { chat[chat.count - 1].text = answer }
                    }
                    let clipped = try await work.value
                    try Task.checkCancellation()
                    reachedLimit = clipped
                    if clipped {
                        notice = table ? "回答已達 24 tokens。可改問一個更短的問題。"
                            : "回覆已達長度限制。可以請模型接著寫，或開啟新對話。"
                    }
                    replying = false
                    reply = nil
                } catch {
                    guard !Task.isCancelled else { return }
                    notice = error.localizedDescription
                    cancelReply()
                }
            } onCancel: { work.cancel() }
        }
    }
}
