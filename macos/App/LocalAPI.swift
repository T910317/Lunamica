import Darwin
import Foundation

enum LocalFailure: LocalizedError, Equatable {
    case waiting, unrelated, timeout, disconnected, malformed
    case message(String)

    var errorDescription: String? {
        switch self {
        case .waiting: "引擎還沒就緒，請稍後再試。"
        case .unrelated: "無法確認這個連線屬於Lunamica，已停止傳送。請換一個連接埠。"
        case .timeout: "等待回應逾時，請減少輸入或開新對話。"
        case .disconnected: "和本機引擎的連線中斷了。"
        case .malformed: "本機引擎的回應不完整。"
        case .message(let text): text
        }
    }
}

struct ChatLine: Identifiable, Sendable {
    let id = UUID()
    let isUser: Bool
    var text: String
}

struct ReplySettings: Sendable, Equatable {
    let limit: Int
    let temperature: Double
    static let chat = ReplySettings(limit: 2048, temperature: 0.25)
    static let lookup = ReplySettings(limit: 24, temperature: 0)
}

// Keep the source separate from the conversation. Only the question changes between lookups.
struct TableLookup {
    var document = "" { didSet { answer = "" } }
    var question = "" { didSet { answer = "" } }
    var answer = ""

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
        for line in lines {
            messages.append(["role": line.isUser ? "user" : "assistant", "content": line.text])
        }
        return try JSONSerialization.data(withJSONObject: [
            "model": model, "messages": messages, "max_tokens": settings.limit, "temperature": settings.temperature,
            "stream": true, "reasoning_effort": "none", "chat_template_kwargs": ["enable_thinking": false]
        ])
    }

    // The client has no tokenizer. Count at most one token per two UTF-8 bytes (CJK is about
    // three bytes a token, English about four) and drop the oldest turns so the system prompt,
    // the kept history and the reply all fit. The newest message is always sent.
    static func recentHistory(_ lines: [ChatLine], context: Int, reply: Int) -> (lines: [ChatLine], dropped: Int) {
        guard !lines.isEmpty else { return (lines, 0) }
        let budget = context - reply - 256
        var used = 0
        var start = lines.count
        while start > 0 {
            let cost = lines[start - 1].text.utf8.count / 2 + 8
            if start < lines.count && used + cost > budget { break }
            used += cost
            start -= 1
        }
        // Never open the history with an orphan reply.
        while start < lines.count - 1 && !lines[start].isUser { start += 1 }
        return (Array(lines[start...]), start)
    }

    func model(until deadline: ContinuousClock.Instant) throws -> LocalModel {
        struct Models: Decodable { let data: [LocalModel] }
        var body = Data()
        try exchange(body: nil, warmup: deadline) { chunk in body.append(chunk) }
        guard let model = try JSONDecoder().decode(Models.self, from: body).data.first, !model.id.isEmpty
        else { throw LocalFailure.malformed }
        return model
    }

    func chat(model: String, lines: [ChatLine], settings: ReplySettings, onText: (String) -> Void) throws -> Bool {
        var stream = ReplyStream()
        try exchange(body: Self.chatBody(model: model, lines: lines, settings: settings)) { data in
            try stream.append(data, onText: onText)
        }
        return try stream.finish()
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

    private func exchange(body: Data?, warmup: ContinuousClock.Instant? = nil,
                          receive: (Data) throws -> Void) throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw LocalFailure.disconnected }
        defer { close(fd) }
        try Task.checkCancellation()
        try connect(fd, warmup: warmup)
        let path = body == nil ? "GET /v1/models" : "POST /v1/chat/completions"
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
            struct Problem: Decodable {
                struct Details: Decodable { let message: String }
                let error: Details
            }
            let problem = try? JSONDecoder().decode(Problem.self, from: remainder)
            let reason = problem.map { String($0.error.message.prefix(240)) } ?? "請求失敗，請再試一次。"
            throw LocalFailure.message("HTTP \(status) · \(reason)")
        }
    }
}

struct ReplyStream {
    private struct Frame: Decodable {
        struct Choice: Decodable {
            struct Delta: Decodable { let content: String? }
            let delta: Delta?
            let finish_reason: String?
        }
        // A stream that already sent headers reports a late failure as {"error":{"message":…}}.
        struct Problem: Decodable { let message: String? }
        let choices: [Choice]?
        let error: Problem?
    }

    private var pending = Data()
    private var done = false
    private var reason: String?
    private var visible = false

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
            let frame = try JSONDecoder().decode(Frame.self, from: payload)
            if let problem = frame.error {
                let reason = problem.message?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                guard !reason.isEmpty else { throw LocalFailure.malformed }
                throw LocalFailure.message("引擎中途停止 · \(reason.prefix(240))")
            }
            guard let choices = frame.choices else { throw LocalFailure.malformed }
            for choice in choices {
                if let delta = choice.delta?.content, !delta.isEmpty {
                    visible = true
                    onText(delta)
                }
                if let end = choice.finish_reason { reason = end }
            }
        }
    }

    func finish() throws -> Bool {
        guard pending.allSatisfy({ $0 == 13 || $0 == 32 }),
              done, visible, let reason, reason == "length" || reason == "stop" else {
            throw LocalFailure.malformed
        }
        return reason == "length"
    }
}
