// Compile with Runtime.swift and LocalAPI.swift. No application, child process, port or model.
import Foundation

@main
struct Offline {
    struct Failure: Error { let test: String }

    static func check(_ condition: Bool, _ name: String) throws {
        if !condition { throw Failure(test: name) }
    }

    static func rejects(_ name: String, _ test: () throws -> Void) throws {
        do { try test() }
        catch { return }
        throw Failure(test: name)
    }

    static func files() throws {
        let fm = FileManager.default
        let temp = ProcessInfo.processInfo.environment["TMPDIR"] ?? NSTemporaryDirectory()
        let dir = URL(fileURLWithPath: temp, isDirectory: true)
            .appendingPathComponent("lunamica-\(UUID().uuidString)", isDirectory: true)
        let model = dir.appendingPathComponent("model")
        let patch = dir.appendingPathComponent("patch")
        try fm.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: dir) }
        try fm.createDirectory(at: model, withIntermediateDirectories: false)
        try fm.createDirectory(at: patch, withIntermediateDirectories: false)

        var pick = LaunchOptions(model: model.path)
        try rejects("missing weights") { try pick.validateFiles() }
        // File presence only. No tensor data, no model load and no socket operations.
        try Data("{}".utf8).write(to: model.appendingPathComponent("tokenizer.json"))
        let empty = dir.appendingPathComponent("empty")
        try Data().write(to: empty)
        try fm.createSymbolicLink(at: model.appendingPathComponent("model.safetensors"), withDestinationURL: empty)
        let config = model.appendingPathComponent("config.json")
        try Data("invalid".utf8).write(to: config)
        try rejects("invalid config") { try pick.validateFiles() }
        try Data(#"{"quantization":{"bits":4}}"#.utf8).write(to: config)
        try pick.validateFiles()
        try pick.validateQuantization([:]) // GPU without a patch defers unknown metadata to the engine.
        pick.adapter = patch.path
        try rejects("4-bit with PEFT") { try pick.validateFiles() }
        try rejects("nested text_config does not make this a mixed model") {
            try pick.validateQuantization(["text_config": ["quantization": ["bits": 6, "group_size": 64]]])
        }
        let q6 = ["bits": 6, "group_size": 64]
        let q8 = ["bits": 8, "group_size": 64]
        try pick.validateQuantization(["quantization": q6, "quantization_config": q6])
        try rejects("conflicting roots") {
            try pick.validateQuantization(["quantization": q6, "quantization_config": q8])
        }
        try rejects("bad mode") {
            try pick.validateQuantization(["quantization": ["bits": 6, "group_size": 64, "mode": "unknown"]])
        }
        try rejects("bad layer") {
            try pick.validateQuantization(["quantization": ["bits": 6, "group_size": 64, "layer": ["bits": 8]]])
        }
        let mixed = #"{"quantization_config":{"bits":6,"group_size":64,"layer":{"mode":"affine","bits":8,"group_size":64}}}"#
        try Data(mixed.utf8).write(to: config)
        try rejects("missing adapter") { try pick.validateFiles() }
        let adapterConfig = patch.appendingPathComponent("adapter_config.json")
        try Data().write(to: patch.appendingPathComponent("adapter_model.safetensors"))
        try Data("{}".utf8).write(to: adapterConfig)
        try rejects("adapter metadata") { try pick.validateFiles() }
        let header = #"{"base_model_name_or_path":"Qwen/Qwen4-35B-A3B","peft_type":"LORA","target_modules":["lm_head"]}"#
        try Data(header.utf8).write(to: adapterConfig)
        try pick.validateFiles()
        pick.mode = .ane
        try pick.validateFiles()
        print("PASS local file checks, symlink, GPU 4-bit, mixed metadata and PEFT selection")
    }

    static func endpointProof() throws {
        let api = LocalAPI(port: 8089, pid: 0)
        let sender = UInt16(54123).bigEndian
        var t = tcp_sockinfo()
        let loopback = in_addr_t(INADDR_LOOPBACK).bigEndian
        t.tcpsi_ini.insi_lport = Int32(api.port.bigEndian)
        t.tcpsi_ini.insi_laddr.ina_46.i46a_addr4.s_addr = loopback
        t.tcpsi_state = TSI_S_LISTEN
        try check(api.proof(t, from: sender) == .listening, "listen alone cannot authorize writes")
        t.tcpsi_state = TSI_S_ESTABLISHED
        try check(api.proof(t, from: sender) == .unrelated, "missing peer")
        t.tcpsi_ini.insi_faddr.ina_46.i46a_addr4.s_addr = loopback
        t.tcpsi_ini.insi_fport = Int32(sender)
        try check(api.proof(t, from: sender) == .accepted, "exact peer")
        try check(api.proof(t, from: sender ^ 1) == .unrelated, "wrong client port")
        t.tcpsi_ini.insi_faddr.ina_46.i46a_addr4.s_addr = 0
        try check(api.proof(t, from: sender) == .unrelated, "wrong client host")
        t.tcpsi_state = TSI_S_LISTEN
        t.tcpsi_ini.insi_laddr.ina_46.i46a_addr4.s_addr = 0
        try check(api.proof(t, from: sender) == .unrelated, "unknown listener")
        print("PASS listener, exact accepted client and unrelated TCP endpoints")
    }

    @MainActor static func main() throws {
        try files()
        try endpointProof()
        var pick = LaunchOptions()
        try check(pick.mode == .gpu && !pick.documents && pick.contextK == 32 && pick.port == 8089, "defaults")
        try rejects("missing model") { _ = try pick.arguments() }
        pick.model = "/Model data/測試 $model 'A'"
        try check(try pick.arguments() == [
            "local", "--model", pick.model, "--mode", "gpu", "--context", "32768", "--port", "8089"
        ], "argument boundaries")
        for p in ["", "1", "1023", "65536", "80.89", "+8089", "8089 ", "1e3", "８０８９", "8\n089"] {
            pick.portText = p
            try rejects("bad port") { _ = try pick.arguments() }
        }
        pick.mode = .ane
        pick.portText = "1024"
        try rejects("NPU adapter") { _ = try pick.arguments() }
        pick.adapter = "/Adapter data/繁體 v3.2"
        pick.documents = true
        for k in LaunchOptions.windows {
            pick.contextK = k
            for port in ["1024", "65535"] {
                pick.portText = port
                try check(try pick.arguments() == [
                    "local", "--model", pick.model, "--adapter", pick.adapter, "--mode", "ane",
                    "--context", String(k * 1024), "--port", port, "--documents"
                ], "model, adapter and context")
            }
        }
        try check(!pick.metalTiles, "HT35 is opt-in")
        pick.metalTiles = true
        try check(try pick.arguments().suffix(2) == ["--ht35-tail", "--ht35-wide"], "HT35 pair")
        pick.mode = .gpu
        try check(try !pick.arguments().contains("--ht35-wide"), "no HT35 in standard GPU mode")
        pick.mode = .ane
        pick.restoreBaseline()
        try check(!pick.metalTiles, "baseline resets HT35")
        try check(try pick.arguments() == [
            "local", "--model", pick.model, "--adapter", pick.adapter, "--mode", "baseline",
            "--context", "196608", "--port", "65535"
        ], "rollback")
        pick.documents = true
        try check(try !pick.arguments().contains("--documents"), "baseline skips experiments")
        pick.contextK = Int.max
        try rejects("invalid context") { _ = try pick.arguments() }

        let lines = [ChatLine(isUser: true, text: "標題\n多行🌘"), ChatLine(isUser: false, text: "回覆"),
                     ChatLine(isUser: true, text: "追問？")]
        let body = try LocalAPI.chatBody(model: "lunamica-qwen4", lines: lines)
        guard let obj = try JSONSerialization.jsonObject(with: body) as? [String: Any],
              let messages = obj["messages"] as? [[String: String]],
              let template = obj["chat_template_kwargs"] as? [String: Bool] else {
            throw Failure(test: "payload")
        }
        try check(messages.compactMap { $0["role"] } == ["system", "user", "assistant", "user"], "history")
        try check(messages.dropFirst().compactMap { $0["content"] } == lines.map(\.text), "UTF-8")
        try check(obj["reasoning_effort"] as? String == "none" && template["enable_thinking"] == false, "reasoning")
        try check(obj["stream"] as? Bool == true && obj["model"] as? String == "lunamica-qwen4", "model and stream")

        let all = LocalAPI.recentHistory(lines, context: 32_768, reply: 2048)
        try check(all.dropped == 0 && all.lines.map(\.id) == lines.map(\.id), "short history kept")
        let long = (0..<7).map { ChatLine(isUser: $0 % 2 == 0, text: String(repeating: "字", count: 200)) }
        // 600 bytes count as 308 tokens each. A 1,280-token budget fits the last four, then drops
        // the reply that would open the history, so three lines remain and start with a question.
        let kept = LocalAPI.recentHistory(long, context: 3584, reply: 2048)
        try check(kept.dropped == 4 && kept.lines.map(\.id) == long.suffix(3).map(\.id) &&
                  kept.lines.first?.isUser == true, "oldest turns dropped")
        let huge = LocalAPI.recentHistory(long, context: 512, reply: 2048)
        try check(huge.dropped == 6 && huge.lines.map(\.id) == [long[6].id], "newest message always sent")
        try check(LocalAPI.recentHistory([], context: 512, reply: 24).lines.isEmpty, "empty history")

        try check(obj["max_tokens"] as? Int == 2048 && obj["temperature"] as? Double == 0.25, "ordinary chat")
        let probeBody = try LocalAPI.chatBody(model: "fixture", lines: lines,
                                             settings: ReplySettings(limit: 4, temperature: 0))
        let short = try JSONSerialization.jsonObject(with: probeBody) as? [String: Any]
        try check(short?["max_tokens"] as? Int == 4 && short?["temperature"] as? Double == 0, "synthetic settings")

        let state = Runtime()
        state.draft = "原本的對話草稿"
        state.setLookup(true)
        try check(!state.readingTable, "no lookup without document snapshots")
        state.options.documents = true
        try check(!state.readingTable, "lookup is opt in")
        state.setLookup(true)
        try check(state.readingTable && state.lookup.request() == nil, "empty lookup")
        let document = String(repeating: "A", count: 16_384) + "\n正式代碼 002901\n"
        state.lookup.document = document
        try check(state.lookup.request() == nil, "empty question")
        for q in ["請輸出代碼。", "請反向輸出。"] {
            state.lookup.question = q
            guard let request = state.lookup.request() else { throw Failure(test: "lookup request") }
            let body = try LocalAPI.chatBody(model: "test", lines: request, settings: .lookup)
            guard let obj = try JSONSerialization.jsonObject(with: body) as? [String: Any],
                  let messages = obj["messages"] as? [[String: String]] else { throw Failure(test: "lookup JSON") }
            try check(messages.count == 2 && messages[0]["role"] == "system", "no transcript")
            try check(messages[1] == ["role": "user", "content": document + "\n\n" + q], "document then question")
            try check(obj["max_tokens"] as? Int == 24 && obj["temperature"] as? Double == 0, "short lookup")
            try check(obj["tools"] == nil && obj["tool_choice"] == nil && obj["reasoning_effort"] as? String == "none",
                      "no tools or reasoning")
            try check(state.lookup.answer.isEmpty, "stale answer cleared")
            state.lookup.answer = "002901"
        }
        try rejects("lookup disallows multi-turn history") {
            _ = try LocalAPI.chatBody(model: "test", lines: lines, settings: .lookup)
        }
        state.setLookup(false)
        try check(!state.readingTable && state.lookup.document == document && state.draft == "原本的對話草稿",
                  "independent conversation and lookup")
        state.setLookup(true)
        state.clear()
        try check(state.lookup.document.isEmpty && state.draft == "原本的對話草稿", "clear table only")
        state.baseline()
        state.setLookup(true)
        try check(!state.readingTable && !state.allowsLookup && !state.options.documents, "rollback disables lookup")
        print("PASS independent table mode, settings, two single-turn requests, reset and baseline")

        let frames = [
            ": ping", "",
            #"data: {"choices":[{"delta":{"role":"assistant","content":""}}]}"#,
            #"data: {"choices":[{"delta":{"reasoning_content":"private"}}]}"#,
            #"data: {"choices":[{"delta":{"content":"月雲母"}}]}"#,
            #"data: {"choices":[{"delta":{"content":"\n🌙 "}}]}"#,
            #"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            #"data: {"choices":[],"usage":{}}"#,
            "data: [DONE]", "", ""
        ]
        for separator in ["\n", "\r\n"] {
            let fixture = Data(frames.joined(separator: separator).utf8)
            for step in [1, 2, 3, 7, 13, 80, fixture.count] {
                var stream = ReplyStream()
                var text = ""
                for i in stride(from: 0, to: fixture.count, by: step) {
                    try stream.append(fixture[i..<min(i + step, fixture.count)]) { text += $0 }
                }
                try check(try !stream.finish() && text == "月雲母\n🌙 ", "fragmented stream")
            }
        }
        func parse(_ input: String) throws -> Bool {
            var stream = ReplyStream()
            try stream.append(Data(input.utf8)) { _ in }
            return try stream.finish()
        }
        let s = frames.joined(separator: "\n")
        try check(try parse(s.replacingOccurrences(of: "stop", with: "length")), "token limit")
        for bad in [
            "data: [DONE]\n", "data: invalid\n", "data: {\"error\":{}}\n", s + "data: [DONE]\n",
            s.replacingOccurrences(of: "[DONE]", with: ""), s.replacingOccurrences(of: "stop", with: "other"),
            String(s.dropLast(3)), s + "data: "
        ] {
            try rejects("invalid stream") { _ = try parse(bad) }
        }
        // A late engine failure keeps its reason instead of reading as an incomplete reply.
        do {
            _ = try parse(frames[4] + "\n" + #"data: {"error":{"message":"out of memory","type":"server_error"}}"# +
                          "\ndata: [DONE]\n")
            throw Failure(test: "stream error")
        } catch LocalFailure.message(let text) {
            try check(text.hasSuffix("out of memory"), "stream error reason")
        }
        print("PASS app defaults, local launch, rollback, chat history, trimming, 14 fragmented SSE cases, 8 bad streams, 1 engine error")
    }
}
