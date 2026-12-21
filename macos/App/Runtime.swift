import AppKit
import Foundation

// A file inventory, not a load test. Tensor layout and adapter weights remain engine checks.
struct ModelPreview: Sendable {
    enum Format: String, Sendable {
        case q4 = "4-bit"
        case mixed = "6-bit 設定"
        case undeclared = "未標示量化位元"
    }
    let format: Format
    let weightBytes: UInt64
    let shards: Int
    private let maxContext: Int
    private let bytesPerToken: UInt64

    init(format: Format, weightBytes: UInt64, shards: Int, text: [String: Any]) throws {
        self.format = format
        self.weightBytes = weightBytes
        self.shards = shards
        // Match qwen4_load.mm defaults and its explicit layer_types override. Bound all inputs
        // before multiplying. Only count the two FP16 arrays in Branches::kv_bytes.
        let invalid = LocalFailure.message("config.json 的層數或注意力設定有誤。請確認模型檔案完整。")
        func positive(_ key: String, _ fallback: Int, upTo limit: Int = 4096) throws -> Int {
            guard let raw = text[key] else { return fallback }
            guard let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(),
                  let value = raw as? Int, (1...limit).contains(value) else { throw invalid }
            return value
        }
        maxContext = try positive("max_position_embeddings", 1_048_576, upTo: Int(Int32.max))
        let count = try positive("num_hidden_layers", 40)
        let heads = try positive("num_key_value_heads", 2)
        let width = try positive("head_dim", 256)
        let attention: Int
        if let types = text["layer_types"] as? [Any], !types.isEmpty {
            guard types.count == count,
                  let kinds = types as? [String],
                  kinds.allSatisfy({ ["linear_attention", "full_attention", "indexed_attention"].contains($0) })
            else { throw invalid }
            attention = kinds.filter { $0 != "linear_attention" }.count
        } else {
            attention = count / (try positive("full_attention_interval", 4))
        }
        bytesPerToken = UInt64(attention * heads * width * 4)
    }

    func tokens(contextK: Int) -> Int {
        min(maxContext, min(max(0, contextK), LaunchOptions.windows.last ?? 192) * 1024)
    }

    func kvBytes(contextK: Int) -> UInt64 {
        bytesPerToken * UInt64(tokens(contextK: contextK))
    }

    func share(contextK: Int, physical: UInt64) -> Double {
        (Double(weightBytes) + Double(kvBytes(contextK: contextK))) / Double(max(physical, 1))
    }
}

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

    // A Finder path is a literal argument. Never expand shell syntax or parse it as a URL.
    // Keep disk checks in the existing asynchronous inspection and launch preflight.
    static func manualFolder(_ input: String) throws -> String {
        var path = input.trimmingCharacters(in: .newlines)
        guard path.hasPrefix("/"), !path.hasPrefix("//"), path.utf8.count < 1024,
              !path.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) }) else {
            throw LocalFailure.message("請貼上以 / 開頭的單一資料夾路徑，不需加引號。")
        }
        if path.last == "/" { path.removeLast() }
        guard !path.isEmpty, !path.split(separator: "/").contains(where: { $0 == "." || $0 == ".." }) else {
            throw LocalFailure.message("請指定存放模型或補丁的資料夾。")
        }
        return path
    }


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
            throw LocalFailure.message("GPU + NPU 需要混合 6/8-bit 模型和 v3.2 繁中補丁。請選擇補丁或使用 GPU。")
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

    // Only top-level 6-bit metadata selects ht_mixed. Legacy GPU exports without
    // quantization metadata still need the native loader to identify their layout.
    @discardableResult
    func validateQuantization(_ config: [String: Any]) throws -> ModelPreview.Format {
        typealias Group = [String: Any]
        let invalid = LocalFailure.message("不支援這種量化格式。請選擇 MLX affine 4-bit 或混合 6/8-bit，每組 64 個數值。")
        func groups(_ source: Group) throws -> [Group] {
            try ["quantization", "quantization_config"].compactMap { key in
                guard let value = source[key], !(value is NSNull) else { return nil }
                guard let group = value as? Group else { throw invalid }
                return group
            }
        }
        let roots = try groups(config)
        let all = roots + (try groups(config["text_config"] as? Group ?? [:]))
        let mixed = roots.contains { $0["bits"] as? Int == 6 }
        func valid(_ q: Group, bits: [Int]) -> Bool {
            if let method = q["quant_method"] as? String,
               ["gptq", "awq", "bitsandbytes", "mxfp4", "nvfp4"].contains(method.lowercased()) { return false }
            return (q["bits"] == nil && !mixed || bits.contains(q["bits"] as? Int ?? 0)) &&
                (q["group_size"] == nil && !mixed || q["group_size"] as? Int == 64) &&
                (q["mode"] == nil || q["mode"] as? String == "affine")
        }
        for group in all {
            guard valid(group, bits: mixed ? [6] : [4]) else { throw invalid }
            if mixed {
                for case let layer as Group in group.values where !valid(layer, bits: [6, 8]) { throw invalid }
            }
        }
        if mixed {
            if mode == .ane && adapter.isEmpty {
                throw LocalFailure.message("GPU + NPU 需要 v3.2 輸出層補丁。請選擇補丁或改用 GPU。")
            }
            return .mixed
        }
        let q4 = all.contains { $0["bits"] as? Int == 4 }
        guard adapter.isEmpty, mode != .ane else {
            let name = q4 ? "4-bit 模型" : "未標示混合精度的模型"
            let fix = adapter.isEmpty ? "改用 GPU" : "移除補丁並使用 GPU"
            throw LocalFailure.message("\(name)無法使用輸出層補丁或 NPU。請\(fix)，或選擇混合 6/8-bit 模型。")
        }
        return q4 ? .q4 : .undeclared
    }

    @discardableResult
    func validateFiles() throws -> ModelPreview {
        let fm = FileManager.default
        func size(_ url: URL) -> UInt64? {
            let resolved = url.resolvingSymlinksInPath()
            guard let info = try? resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  info.isRegularFile == true, let bytes = info.fileSize, bytes > 0,
                  fm.isReadableFile(atPath: resolved.path) else { return nil }
            return UInt64(bytes)
        }
        func json(_ url: URL) throws -> [String: Any] {
            guard let bytes = size(url), bytes <= 64 * 1024 * 1024,
                  let data = try? Data(contentsOf: url),
                  let dict = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
                throw LocalFailure.message("無法讀取 \(url.lastPathComponent)，請確認檔案完整且格式正確。")
            }
            return dict
        }
        guard !model.isEmpty else { throw LocalFailure.message("請選擇本機模型資料夾。") }
        for (label, path) in [("模型", model), ("補丁", adapter)] where !path.isEmpty {
            var isDir: ObjCBool = false
            guard path.hasPrefix("/"), fm.fileExists(atPath: path, isDirectory: &isDir), isDir.boolValue else {
                throw LocalFailure.message("找不到\(label)資料夾，請確認磁碟已連接並重新選擇。")
            }
        }
        let root = URL(fileURLWithPath: model, isDirectory: true)
        guard let files = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else {
            throw LocalFailure.message("無法列出模型檔案，請確認資料夾的讀取權限。")
        }
        let weights = files.filter { $0.pathExtension == "safetensors" }
        if weights.isEmpty && files.contains(where: { $0.pathExtension.lowercased() == "gguf" }) {
            throw LocalFailure.message("這版 App 無法載入 GGUF。請選擇 Qwen4 MoE 的 MLX 模型資料夾。")
        }
        guard files.contains(where: { $0.lastPathComponent == "config.json" }) else {
            throw LocalFailure.message("找不到 config.json。請選擇同時包含 config.json、tokenizer.json 和 .safetensors 權重的資料夾。")
        }
        let config = try json(root.appendingPathComponent("config.json"))
        let text = config["text_config"] as? [String: Any] ?? config
        let family = config["model_type"] as? String ?? ""
        let supported = ["qwen4_moe", "qwen4_moe_text"]
        if ["gemma4", "gemma4_text"].contains(family) {
            throw LocalFailure.message("Gemma 4 E2B 僅供研究版測試文字推理。這版 App 只支援 Qwen4 MoE。")
        }
        guard supported.contains(family), config["text_config"] == nil || config["text_config"] is [String: Any],
              text["model_type"] == nil || supported.contains(text["model_type"] as? String ?? "") else {
            throw LocalFailure.message("無法辨識為 Qwen4 MoE。請確認 config.json 的 model_type，並選擇相容的 MLX 模型。")
        }
        let format = try validateQuantization(config)
        guard size(root.appendingPathComponent("tokenizer.json")) != nil else {
            throw LocalFailure.message("找不到可讀的 tokenizer.json。請選到模型檔案所在的資料夾。")
        }

        // Match index entries to children, never form paths from index contents. Follow
        // Hugging Face snapshot symlinks and count each shard once, excluding extra drafts.
        let shards: [URL]
        if let index = files.first(where: { $0.lastPathComponent == "model.safetensors.index.json" }) {
            guard let map = try json(index)["weight_map"] as? [String: String], !map.isEmpty else {
                throw LocalFailure.message("權重索引缺少有效的 weight_map，請確認模型檔案完整。")
            }
            let names = Set(map.values)
            shards = weights.filter { names.contains($0.lastPathComponent) }
            guard shards.count == names.count else {
                throw LocalFailure.message("找不到索引列出的全部權重分片，請將同一版的 .safetensors 檔放在模型資料夾內。")
            }
        } else {
            shards = weights.filter { !$0.lastPathComponent.contains("mtp") }
        }
        guard !shards.isEmpty else {
            throw LocalFailure.message("缺少 .safetensors 權重，請選到 MLX 模型檔案所在的資料夾。")
        }
        var total: UInt64 = 0
        for url in shards {
            guard let bytes = size(url), bytes > 8, total <= UInt64.max - bytes else {
                throw LocalFailure.message("權重分片無法讀取或不完整。請檢查檔案和連結。")
            }
            total += bytes
        }
        if !adapter.isEmpty {
            let patch = URL(fileURLWithPath: adapter, isDirectory: true)
            guard let length = size(patch.appendingPathComponent("adapter_model.safetensors")), length > 8 else {
                throw LocalFailure.message("補丁資料夾需要 adapter_config.json 和 adapter_model.safetensors。")
            }
            let info = try json(patch.appendingPathComponent("adapter_config.json"))
            guard info["base_model_name_or_path"] as? String == "Qwen/Qwen4-35B-A3B",
                  info["peft_type"] as? String == "LORA",
                  info["target_modules"] as? [String] == ["lm_head"],
                  info["inference_mode"] as? Bool == true, info["fan_in_fan_out"] as? Bool == false,
                  info["bias"] as? String == "none", info["lora_dropout"] as? Double == 0,
                  let rank = info["r"] as? Int, (1...2048).contains(rank),
                  let alpha = info["lora_alpha"] as? Double, alpha.isFinite, alpha > 0 else {
                throw LocalFailure.message("補丁不相容。請選擇 Qwen4-35B-A3B 專用的 v3.2 輸出層補丁（lm_head LoRA）。")
            }
        }
        return try ModelPreview(format: format, weightBytes: total, shards: shards.count, text: text)
    }

    @discardableResult
    func preflight() throws -> ModelPreview {
        let preview = try validateFiles()
        if let port { try LocalAPI.checkPort(port) }
        return preview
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
    enum Phase { case idle, loading, online, reloadRequired, stopping }
    enum Selection {
        case empty, checking, invalid(String), ready(ModelPreview)
    }
    @Published private(set) var selection: Selection = .empty
    @Published var options: LaunchOptions
    @Published private(set) var phase: Phase = .idle
    @Published private(set) var retryStop = false
    var enginePID: pid_t? { child?.processIdentifier }
    @Published private(set) var model: LocalModel?
    @Published private(set) var chat: [ChatLine] = []
    @Published private(set) var replying = false
    @Published private(set) var since = Date()
    @Published var draft = ""
    @Published var solve = false
    @Published var lookup = TableLookup()
    @Published private(set) var readingTable = false
    private(set) var reachedLimit = false
    @Published var notice = ""

    private var child: Process?
    private var inspection: Task<Void, Never>?
    private var tail: StartupTail?
    private var startup: Task<Void, Never>?
    private var reply: Task<Void, Never>?
    private var watchdog: Task<Void, Never>?
    private var healthMonitor: Task<Void, Never>?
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
        chooseFolder(url.path, adapter: adapter)
    }

    func useFolderPath(_ input: String, adapter: Bool) throws {
        guard phase == .idle, !quitting else {
            throw LocalFailure.message("請先停止引擎再變更資料夾。")
        }
        chooseFolder(try LaunchOptions.manualFolder(input), adapter: adapter)
    }

    private func chooseFolder(_ path: String, adapter: Bool) {
        guard phase == .idle, !quitting else { return }
        if adapter { options.adapter = path }
        else if options.model != path {
            readingTable = false
            lookup = TableLookup()
            clear()
            options.model = path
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
        inspect()
    }

    // A slow, previously selected volume must not overwrite a more recent selection.
    @discardableResult
    func inspect() -> Task<Void, Never>? {
        guard phase == .idle else { return nil }
        inspection?.cancel()
        let chosen = options
        guard !chosen.model.isEmpty else { selection = .empty; return nil }
        selection = .checking
        inspection = Task {
            guard !Task.isCancelled else { return }
            let result = await Task.detached(priority: .userInitiated) {
                do { return Selection.ready(try chosen.validateFiles()) }
                catch { return Selection.invalid(error.localizedDescription) }
            }.value
            guard !Task.isCancelled, phase == .idle else { return }
            selection = result
            if case .invalid(let reason) = result, notice == reason { notice = "" }
        }
        return inspection
    }

    func start() {
        guard phase == .idle, !quitting else { return }
        if options.model.isEmpty {
            folder(adapter: false)
            return
        }
        inspection?.cancel()
        restart = false
        let chosen = options
        notice = ""
        since = Date()
        phase = .loading
        startup = Task {
            do {
                try Task.checkCancellation()
                let args = try chosen.arguments()
                let verified = try await Task.detached { try chosen.preflight() }.value
                try Task.checkCancellation()
                selection = .ready(verified)
                guard let port = chosen.port else { throw LocalFailure.malformed }
                let client = try launch(args, port)
                let engine = try await Self.waitUntilReady(client)
                try Task.checkCancellation()
                _ = tail?.take()
                model = engine
                api = client
                phase = .online
                if chosen.mode == .ane, let child { monitorHealth(client, child) }
            } catch {
                guard !Task.isCancelled else { return }
                notice = (error as? LocalFailure)?.localizedDescription ?? "引擎啟動失敗。請確認 App 和模型檔案完整。"
                stop()
                if child == nil { inspect() }
            }
        }
    }

    private func launch(_ args: [String], _ port: UInt16) throws -> LocalAPI {
        guard let exe = Bundle.main.executableURL else { throw LocalFailure.message("找不到 Lunamica 主程式。") }
        let program = exe.deletingLastPathComponent().appendingPathComponent("lunamica")
        guard FileManager.default.isExecutableFile(atPath: program.path) else {
            throw LocalFailure.message("找不到推理引擎，請重新解壓縮整份 Lunamica App。")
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

    // A different local client can retire the engine while this window is idle.
    // Keep at most one read-only probe in flight, off the UI actor. Never retry a prompt.
    private func monitorHealth(_ client: LocalAPI, _ process: Process) {
        healthMonitor = Task.detached(priority: .utility) { [weak self] in
            while !Task.isCancelled {
                do {
                    try await Task.sleep(for: .seconds(10), tolerance: .seconds(1))
                    guard process.isRunning else { return }
                    try client.checkHealth()
                } catch LocalFailure.reloadRequired {
                    guard !Task.isCancelled else { return }
                    await self?.requireReload(process)
                    return
                } catch {
                    // A transient disconnect, timeout or busy server cannot prove retirement.
                }
            }
        }
    }

    private func requireReload(_ process: Process) {
        guard process === child, process.isRunning, phase == .online else { return }
        healthMonitor?.cancel()
        cancelReply()
        readingTable = false
        phase = .reloadRequired
        notice = LocalFailure.reloadRequired.localizedDescription
    }

    func baseline() {
        cancelReply()
        readingTable = false
        options.restoreBaseline()
        notice = ""
        if phase == .online || phase == .loading || phase == .reloadRequired { stop(restart: true) }
    }

    func stop(restart: Bool = false) {
        self.restart = restart
        if phase == .stopping && !retryStop { return }
        if retryStop { notice = "" }
        retryStop = false
        startup?.cancel()
        healthMonitor?.cancel()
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
        healthMonitor?.cancel()
        watchdog?.cancel()
        cancelReply()
        readingTable = false
        child = nil
        model = nil
        api = nil
        if !expected && process.terminationReason == .exit && process.terminationStatus == 125 && options.mode == .ane {
            notice = "長文運算停止回應，引擎已退出。請選「回到純 GPU 基準」再啟動。這一題不會自動重送。"
        } else if !expected {
            let detail = tail?.take() ?? ""
            notice = "引擎已結束（\(process.terminationStatus)）。" +
                (detail.isEmpty ? "請檢查模型、補丁和可用記憶體。" : LocalFailure.engineReason(detail))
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
        if readingTable { lookup.finish(interrupted: true) }
        else if replying { ChatLine.interrupt(&chat, draft: &draft) }
        replying = false
    }

    func settingsForSend(chatSettings: ReplySettings = .chat) -> ReplySettings {
        if readingTable { return .lookup }
        return solve ? .solve : chatSettings
    }

    func send(chatSettings: ReplySettings = .chat) {
        guard phase == .online, !replying, let api, let model, child?.isRunning == true else { return }
        let table = readingTable
        let settings = settingsForSend(chatSettings: chatSettings)
        let lines: [ChatLine]
        let pending: TableLookup.Pending?
        if table {
            guard allowsLookup, let request = lookup.request() else {
                notice = "請先貼上文件並輸入問題。"
                return
            }
            pending = lookup.begin()
            lines = request
        } else {
            pending = nil
            let input = draft.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !input.isEmpty else { return }
            draft = ""
            chat.append(ChatLine(isUser: true, text: input))
            lines = chat
            chat.append(ChatLine(isUser: false, text: ""))
        }
        reachedLimit = false
        notice = ""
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
                    pending?.record(answer)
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
                        if table { lookup.refresh() }
                        else { chat[chat.count - 1].text = answer }
                    }
                    let clipped = try await work.value
                    try Task.checkCancellation()
                    if table { lookup.finish(interrupted: false) }
                    reachedLimit = clipped
                    if clipped {
                        notice = table ? "回答已達 24 tokens。可改問一個更短的問題。"
                            : "回覆已達長度限制。可以請模型接著寫，或開啟新對話。"
                    }
                    replying = false
                    reply = nil
                } catch {
                    guard !Task.isCancelled else { return }
                    if error as? LocalFailure == .reloadRequired, let child {
                        requireReload(child)
                        return
                    }
                    reachedLimit = error as? LocalFailure == .solveLimit
                    notice = (error as? LocalFailure)?.localizedDescription ?? "回覆中斷，請重試。"
                    cancelReply()
                }
            } onCancel: { work.cancel() }
        }
    }
}
