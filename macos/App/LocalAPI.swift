import Darwin
import Foundation
import Synchronization

enum LocalFailure: LocalizedError, Equatable {
    case waiting, unrelated, timeout, disconnected, malformed, reloadRequired, solveLimit
    case message(String)

    var errorDescription: String? {
        switch self {
        case .waiting: "引擎還沒就緒，請稍後再試。"
        case .unrelated: "無法確認這個連線屬於 Lunamica，已停止傳送。請換一個連接埠。"
        case .timeout: "等待回應逾時，請減少輸入或開新對話。"
        case .disconnected: "和本機引擎的連線中斷了。"
        case .malformed: "本機引擎的回應不完整。"
        case .solveLimit: "解題已達回覆上限，還沒有答案。請把問題拆小，或關閉「解題」後再送出。"
        case .reloadRequired: "引擎需要重新載入。請按「用純 GPU 基準重啟」。這一題不會自動重送。"
        case .message(let text): text
        }
    }

    // Only a protocol marker at the start of the server's error may retire
    // this session. A model reply, path or echoed prompt is not a marker.
    static func serverFailure(_ message: String, prefix: String) -> LocalFailure {
        if message.hasPrefix("reload_required:") { return .reloadRequired }
        return .message(prefix + engineReason(message))
    }

    // Engine diagnostics can include paths, request text or credentials. Only display fixed labels.
    static func engineReason(_ diagnostic: String) -> String {
        let text = diagnostic.prefix(4096).lowercased()
        if text.hasPrefix("reload_required:") || text.contains("ane did not drain") {
            return LocalFailure.reloadRequired.localizedDescription
        }
        if text.contains("ane prefill") && (text.contains("timeout") || text.contains("timed out")) {
            return "讀取長文時加速運算逾時。請用純 GPU 基準重啟，確認工具是否已執行後再試。"
        }
        if ["max_seq_len", "no room for a reply", "context length", "context window"].contains(where: text.contains) {
            return "上下文已滿。請縮短輸入或開新對話。"
        }
        if text.contains("kv pool exhausted") || text.contains("kv cache capacity") {
            return "KV 快取空間不足。請縮短輸入或關閉文件快照後重啟。"
        }
        if ["out of memory", "bad_alloc", "cannot allocate", "failed to allocate", "memory limit"].contains(where: text.contains) {
            return "記憶體不足。請關閉其他模型，或縮短上下文後重啟。"
        }
        if text.contains("timeout") || text.contains("timed out") {
            return "引擎逾時。請減少輸入後重試。"
        }
        if text.contains("peft") || text.contains("lora") {
            return "請核對輸出層補丁，或移除補丁後改用 GPU。"
        }
        if ["embed_tokens", "lm_head", "embedding", "quantization", "safetensors"].contains(where: text.contains) {
            return "請確認權重為完整的 MLX 4-bit 或混合 6/8-bit。純 6-bit 不適用。"
        }
        return "請重試，或改用純 GPU 基準。"
    }
}

struct ChatLine: Identifiable, Sendable {
    let id = UUID()
    let isUser: Bool
    var text: String
    var interrupted = false

    // Keep an interrupted answer visible for copying, but never replay either half of that turn.
    static func interrupt(_ lines: inout [ChatLine], draft: inout String) {
        let end = lines.count
        guard end >= 2, lines[end - 2].isUser, !lines[end - 1].isUser else { return }
        if draft.isEmpty {
            draft = lines[end - 2].text
            if lines[end - 1].text.isEmpty {
                lines.removeLast(2)
                return
            }
        }
        lines[end - 2].interrupted = true
        lines[end - 1].interrupted = true
    }
}

struct ReplySettings: Sendable, Equatable {
    let limit: Int
    let temperature: Double
    var solving = false
    static let chat = ReplySettings(limit: 2048, temperature: 0.25)
    static let solve = ReplySettings(limit: 2048, temperature: 0, solving: true)
    static let lookup = ReplySettings(limit: 24, temperature: 0)
}

// Keep the source separate from the conversation. Only the question changes between lookups.
struct TableLookup {
    // One buffer per request. A stop can arrive between receiving text and the next UI update.
    final class Pending: Sendable {
        private let latest = Mutex("")
        func record(_ snapshot: String) { latest.withLock { $0 = snapshot } }
        var text: String { latest.withLock { $0 } }
    }

    var document = "" { didSet { if document != oldValue { reset() } } }
    var question = "" { didSet { if question != oldValue { reset() } } }
    private(set) var answer = ""
    private(set) var interrupted = false
    private var pending: Pending?

    private mutating func reset() {
        pending = nil
        answer = ""
        interrupted = false
    }

    mutating func begin() -> Pending {
        reset()
        let buffer = Pending()
        pending = buffer
        return buffer
    }

    mutating func refresh() {
        if let pending { answer = pending.text }
    }

    mutating func finish(interrupted: Bool) {
        guard let pending else { return }
        answer = pending.text
        self.interrupted = interrupted
        self.pending = nil
    }

    func request() -> [ChatLine]? {
        let q = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !document.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !q.isEmpty else { return nil }
        return [ChatLine(isUser: true, text: document + "\n\n" + q)]
    }
}

struct LocalModel: Decodable, Sendable {
    let id: String
    let context_length: Int?
}

// The embedded backend uses HTTP/1.1 with Connection: close and one JSON object per SSE line.
// Never pass these requests through proxies, caches, redirects or a shared URLSession.
struct LocalAPI: Sendable {
    let port: UInt16
    let pid: pid_t

    static func checkPort(_ port: UInt16) throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw LocalFailure.disconnected }
        defer { close(fd) }
        var reuse: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout.size(ofValue: reuse)))
        guard withAddress(port, { Darwin.bind(fd, $0, $1) }) == 0 else {
            throw LocalFailure.message("無法使用連接埠 \(port)。請改用其他連接埠。")
        }
    }

    static func chatBody(model: String, lines: [ChatLine], settings: ReplySettings = .chat) throws -> Data {
        if settings == .lookup && (lines.count != 1 || lines.first?.isUser != true) {
            throw LocalFailure.message("單次查表一次只能送出一題。")
        }
        var messages = [["role": "system", "content": "請使用台灣繁體中文回答，除非使用者明確指定其他語言。"]]
        for line in lines where !line.interrupted {
            messages.append(["role": line.isUser ? "user" : "assistant", "content": line.text])
        }
        return try JSONSerialization.data(withJSONObject: [
            "model": model, "messages": messages, "max_tokens": settings.limit, "temperature": settings.temperature,
            "stream": true, "reasoning_effort": settings.solving ? "medium" : "none",
            "chat_template_kwargs": ["enable_thinking": settings.solving]
        ])
    }

    func model(until deadline: ContinuousClock.Instant) throws -> LocalModel {
        struct Models: Decodable { let data: [LocalModel] }
        var body = Data()
        try exchange(.models, warmup: deadline) { chunk in body.append(chunk) }
        guard let model = try JSONDecoder().decode(Models.self, from: body).data.first, !model.id.isEmpty
        else { throw LocalFailure.malformed }
        return model
    }

    func chat(model: String, lines: [ChatLine], settings: ReplySettings, onText: (String) -> Void) throws -> Bool {
        var stream = ReplyStream(solving: settings.solving)
        try exchange(.chat(Self.chatBody(model: model, lines: lines, settings: settings))) { data in
            try stream.append(data, onText: onText)
        }
        return try stream.finish()
    }

    func checkHealth() throws {
        try exchange(.health) { _ in }
    }

    private static func withAddress(_ port: UInt16, _ f: (UnsafePointer<sockaddr>, socklen_t) -> Int32) -> Int32 {
        var a = sockaddr_in()
        a.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        a.sin_family = sa_family_t(AF_INET)
        a.sin_port = port.bigEndian
        a.sin_addr.s_addr = in_addr_t(INADDR_LOOPBACK).bigEndian
        return withUnsafePointer(to: &a) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { f($0, socklen_t($0.pointee.sa_len)) }
        }
    }

    enum ConnectionProof { case unrelated, listening, accepted }

    // Only an established connection with the exact reverse endpoints authorizes a write.
    // A listener by itself can extend the warmup wait, but never authorizes any request.
    func proof(_ tcp: tcp_sockinfo, from localPort: in_port_t) -> ConnectionProof {
        let loopback = in_addr_t(INADDR_LOOPBACK).bigEndian
        let a = tcp.tcpsi_ini
        guard a.insi_lport == Int32(port.bigEndian),
              a.insi_laddr.ina_46.i46a_addr4.s_addr == loopback else { return .unrelated }
        if tcp.tcpsi_state == TSI_S_LISTEN { return .listening }
        guard tcp.tcpsi_state == TSI_S_ESTABLISHED,
              a.insi_fport == Int32(localPort),
              a.insi_faddr.ina_46.i46a_addr4.s_addr == loopback else { return .unrelated }
        return .accepted
    }

    private func connection(by child: pid_t, from localPort: in_port_t) -> ConnectionProof {
        var parent = proc_bsdinfo()
        let parentSize = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard child > 0, proc_pidinfo(child, PROC_PIDTBSDINFO, 0, &parent, parentSize) == parentSize,
              parent.pbi_ppid == UInt32(getpid()) else { return .unrelated }
        let stride = MemoryLayout<proc_fdinfo>.stride
        let hint = proc_pidinfo(child, PROC_PIDLISTFDS, 0, nil, 0)
        var fds = [proc_fdinfo](repeating: proc_fdinfo(), count: max(256, min(Int(hint) / stride + 32, 65_536)))
        let bytes = fds.withUnsafeMutableBytes { buf in
            proc_pidinfo(child, PROC_PIDLISTFDS, 0, buf.baseAddress, Int32(buf.count))
        }
        guard bytes > 0 else { return .unrelated }
        var found: ConnectionProof = .unrelated
        for item in fds.prefix(Int(bytes) / stride) where item.proc_fdtype == PROX_FDTYPE_SOCKET {
            var info = socket_fdinfo()
            let size = Int32(MemoryLayout<socket_fdinfo>.size)
            guard proc_pidfdinfo(child, item.proc_fd, PROC_PIDFDSOCKETINFO, &info, size) == size,
                  info.psi.soi_family == AF_INET, info.psi.soi_kind == SOCKINFO_TCP else { continue }
            switch proof(info.psi.soi_proto.pri_tcp, from: localPort) {
            case .accepted: return .accepted
            case .listening: found = .listening
            case .unrelated: break
            }
        }
        return found
    }

    private func connect(_ fd: Int32, warmup: ContinuousClock.Instant?) throws {
        var one: Int32 = 1
        guard setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout.size(ofValue: one))) == 0,
              fcntl(fd, F_SETFL, O_NONBLOCK) == 0 else { throw LocalFailure.disconnected }
        if Self.withAddress(port, { Darwin.connect(fd, $0, $1) }) < 0 {
            guard errno == EINPROGRESS else { throw LocalFailure.waiting }
            try wait(fd, for: POLLOUT, until: .now + .seconds(3))
            var error: Int32 = 0
            var n = socklen_t(MemoryLayout.size(ofValue: error))
            guard getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &n) == 0, error == 0 else {
                throw LocalFailure.waiting
            }
        }
        var local = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let ok = withUnsafeMutablePointer(to: &local) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &len) }
        }
        guard ok == 0, local.sin_port != 0 else { throw LocalFailure.unrelated }
        var unverifiedUntil = ContinuousClock.now + .seconds(2)
        while true {
            try Task.checkCancellation()
            let state = connection(by: pid, from: local.sin_port)
            if state == .accepted { return }
            if state == .listening, let warmup {
                // Metal warmup follows listen() and precedes accept(). Keep this same socket
                // pending instead of filling the backlog with repeated readiness probes.
                guard .now < warmup else { throw LocalFailure.waiting }
                unverifiedUntil = .now + .seconds(2)
                // A dropped connection or unsolicited input is not evidence of readiness.
                var pending = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                let n = poll(&pending, 1, 100)
                if n > 0 || (n < 0 && errno != EINTR) { throw LocalFailure.waiting }
            } else {
                guard .now < unverifiedUntil else { throw LocalFailure.unrelated }
                usleep(20_000)
            }
        }
    }

    private func wait(_ fd: Int32, for event: Int32, until deadline: ContinuousClock.Instant) throws {
        var p = pollfd(fd: fd, events: Int16(event), revents: 0)
        while .now < deadline {
            try Task.checkCancellation()
            let count = poll(&p, 1, 200)
            if count > 0 { return }
            if count < 0 && errno != EINTR { throw LocalFailure.disconnected }
        }
        throw LocalFailure.timeout
    }

    private enum Request { case models, health, chat(Data) }

    private func exchange(_ request: Request, warmup: ContinuousClock.Instant? = nil,
                          receive: (Data) throws -> Void) throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw LocalFailure.disconnected }
        defer { close(fd) }
        try Task.checkCancellation()
        try connect(fd, warmup: warmup)
        let path: String
        var body: Data?
        switch request {
        case .models: path = "GET /v1/models"
        case .health: path = "GET /health"
        case .chat(let data):
            path = "POST /v1/chat/completions"
            body = data
        }
        var header = "\(path) HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nConnection: close\r\n"
        if let body { header += "Content-Type: application/json\r\nContent-Length: \(body.count)\r\n" }
        var packet = Data((header + "\r\n").utf8)
        if let body { packet.append(body) }
        let end = ContinuousClock.now + .seconds(body == nil ? 6 : 900)
        try packet.withUnsafeBytes { buffer in
            guard let start = buffer.baseAddress else { throw LocalFailure.malformed }
            var offset = 0
            while offset < buffer.count {
                try wait(fd, for: POLLOUT, until: end)
                let n = Darwin.send(fd, start.advanced(by: offset), buffer.count - offset, 0)
                if n < 0 && (errno == EAGAIN || errno == EINTR) { continue }
                guard n > 0 else { throw LocalFailure.disconnected }
                offset += n
            }
        }
        var input = [UInt8](repeating: 0, count: 16_384)
        var remainder = Data()
        var status: Int?
        var total = 0
        while true {
            try wait(fd, for: POLLIN, until: end)
            let n = recv(fd, &input, input.count, 0)
            if n < 0 && (errno == EAGAIN || errno == EINTR) { continue }
            guard n >= 0 else { throw LocalFailure.disconnected }
            if n == 0 { break }
            total += n
            guard total <= 4 * 1_024 * 1_024 else { throw LocalFailure.malformed }
            remainder.append(contentsOf: input.prefix(n))
            if status == nil {
                guard let marker = remainder.range(of: Data("\r\n\r\n".utf8)) else {
                    guard remainder.count < 32_768 else { throw LocalFailure.malformed }
                    continue
                }
                let fields = String(decoding: remainder[..<marker.lowerBound], as: UTF8.self)
                    .split(separator: " ", maxSplits: 2)
                guard fields.count == 3, fields[0] == "HTTP/1.1", let code = Int(fields[1]) else {
                    throw LocalFailure.malformed
                }
                status = code
                remainder.removeSubrange(..<marker.upperBound)
            }
            if status == 200 {
                try receive(remainder)
                remainder.removeAll(keepingCapacity: true)
            }
        }
        guard let status else { throw LocalFailure.malformed }
        if status != 200 {
            if case .health = request {
                // Overload also returns 503. Health has its own schema, separate from chat errors.
                struct Health: Decodable { let status: String }
                guard status == 503, let health = try? JSONDecoder().decode(Health.self, from: remainder),
                      health.status == "reload_required" else { throw LocalFailure.malformed }
                throw LocalFailure.reloadRequired
            }
            struct Problem: Decodable {
                struct Details: Decodable { let message: String }
                let error: Details
            }
            let problem = try? JSONDecoder().decode(Problem.self, from: remainder)
            guard let problem else { throw LocalFailure.message("HTTP \(status) · 請求失敗，請再試一次。") }
            throw LocalFailure.serverFailure(problem.error.message, prefix: "HTTP \(status) · ")
        }
    }
}

struct ReplyStream {
    private struct Frame: Decodable {
        struct Choice: Decodable {
            // Only the public answer can reach the transcript or a later request.
            struct Delta: Decodable { let content: String? }
            let delta: Delta?
            let finish_reason: String?
        }
        struct Problem: Decodable { let message: String }
        let choices: [Choice]?
        let error: Problem?
    }

    private var pending = Data()
    private var done = false
    private var reason: String?
    private var visible = false
    private let solving: Bool

    init(solving: Bool = false) { self.solving = solving }

    mutating func append(_ data: Data, onText: (String) -> Void) throws {
        pending.append(data)
        while let end = pending.firstIndex(of: 10) {
            let line = pending[..<end]
            defer { pending.removeSubrange(...end) }
            guard line.starts(with: "data:".utf8) else { continue }
            var payload = line.dropFirst(5).drop(while: { $0 == 32 })
            if payload.last == 13 { payload = payload.dropLast() }
            guard !done else { throw LocalFailure.malformed }
            if payload == Data("[DONE]".utf8) { done = true; continue }
            guard let frame = try? JSONDecoder().decode(Frame.self, from: payload) else { throw LocalFailure.malformed }
            if let problem = frame.error {
                throw LocalFailure.serverFailure(problem.message, prefix: "回覆中斷。")
            }
            guard let choices = frame.choices else { throw LocalFailure.malformed }
            for choice in choices {
                if let delta = choice.delta?.content, !delta.isEmpty {
                    if !visible { visible = !solving || !delta.allSatisfy(\.isWhitespace) }
                    onText(delta)
                }
                if let end = choice.finish_reason { reason = end }
            }
        }
    }

    func finish() throws -> Bool {
        guard pending.allSatisfy({ $0 == 13 || $0 == 32 }),
              done, let reason, reason == "length" || reason == "stop" else {
            throw LocalFailure.malformed
        }
        if solving && !visible && reason == "length" { throw LocalFailure.solveLimit }
        guard visible else { throw LocalFailure.malformed }
        return reason == "length"
    }
}
