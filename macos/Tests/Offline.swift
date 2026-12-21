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

    static func rejects(_ name: String, mentioning text: String, _ test: () throws -> Void) throws {
        do { try test() }
        catch LocalFailure.message(let reason) where reason.contains(text) { return }
        throw Failure(test: name)
    }

    @MainActor static func files() async throws {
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
        let gguf = model.appendingPathComponent("model.gguf")
        try Data().write(to: gguf)
        try rejects("GGUF", mentioning: "GGUF") { try pick.validateFiles() }
        try fm.removeItem(at: gguf)
        // File presence only. No tensor data, no model load and no socket operations.
        try Data("{}".utf8).write(to: model.appendingPathComponent("tokenizer.json"))
        let blob = dir.appendingPathComponent("blob")
        try Data(count: 1024).write(to: blob)
        try fm.createSymbolicLink(at: model.appendingPathComponent("model.safetensors"), withDestinationURL: blob)
        let config = model.appendingPathComponent("config.json")
        try Data("invalid".utf8).write(to: config)
        try rejects("invalid config") { try pick.validateFiles() }
        func writeConfig(_ json: String) throws { try Data(json.utf8).write(to: config) }
        for family in ["gemma4", "gemma4_text"] {
            try writeConfig(#"{"model_type":"\#(family)"}"#)
            try rejects("research only", mentioning: "Gemma 4 E2B") { try pick.validateFiles() }
        }
        for bad in [#"{}"#, #"{"model_type":"qwen3_5"}"#,
                    #"{"model_type":"qwen4_moe","text_config":{"model_type":"lfm3"}}"#] {
            try writeConfig(bad)
            try rejects("unsupported family", mentioning: "Qwen4 MoE") { try pick.validateFiles() }
        }
        try writeConfig(#"{"model_type":"qwen4_moe"}"#)
        try check(try pick.validateFiles().format == .undeclared, "legacy layout deferred to engine")
        let q4 = #"{"model_type":"qwen4_moe","quantization":{"bits":4,"group_size":64}}"#
        try writeConfig(q4)
        let state = Runtime()
        state.options = LaunchOptions(model: dir.path)
        let obsolete = state.inspect()
        state.options = pick
        await state.inspect()?.value
        await obsolete?.value
        guard case .ready(let current) = state.selection, current.format == .q4 else {
            throw Failure(test: "older selection overwrote the new one")
        }
        let report = try pick.validateFiles()
        try check(report.format == .q4 && report.shards == 1 && report.weightBytes == 1024, "Q4 size follows symlink")
        try check(report.kvBytes(contextK: 32) == 671_088_640 && report.kvBytes(contextK: 192) == 4_026_531_840,
                  "KV16, ten full-attention layers, two KV heads, 256 dimensions")
        let estimate = try ModelPreview(format: .q4, weightBytes: 30 << 30, shards: 7, text: [:])
        try check(estimate.share(contextK: 32, physical: 32 << 30) == 30.625 / 32 &&
                  estimate.share(contextK: 192, physical: 32 << 30) > 1, "advisory uses RAM and selected window")
        try check(estimate.kvBytes(contextK: Int.max) == estimate.kvBytes(contextK: 192), "bounded estimate")
        for bits in [2, 3, 5, 8] {
            try rejects("unsupported bits") { try pick.validateQuantization(["quantization": ["bits": bits]]) }
        }
        try rejects("bad Q4 mode") { try pick.validateQuantization(["quantization": ["bits": 4, "mode": "mxfp4"]]) }
        try rejects("bad Q4 group") { try pick.validateQuantization(["quantization": ["bits": 4, "group_size": 32]]) }
        try rejects("non-MLX Q4") { try pick.validateQuantization(["quantization_config": ["bits": 4, "quant_method": "gptq"]]) }
        try pick.validateQuantization(["quantization": ["bits": 4, "quant_method": "mlx"]])
        try rejects("bad nested quantization") {
            try pick.validateQuantization(["text_config": ["quantization": ["bits": 6, "group_size": 64]]])
        }
        try rejects("conflicting text_config") {
            try pick.validateQuantization(["quantization": ["bits": 4], "text_config": ["quantization": ["bits": 8]]])
        }
        let index = model.appendingPathComponent("model.safetensors.index.json")
        try Data(count: 2048).write(to: model.appendingPathComponent("model-mtp.safetensors"))
        try check(try pick.validateFiles().weightBytes == 1024, "unindexed draft ignored")
        for invalid in [#"{}"#, #"{"weight_map":{"a":"../blob.safetensors"}}"#,
                        #"{"weight_map":{"a":"missing.safetensors"}}"#] {
            try Data(invalid.utf8).write(to: index)
            try rejects("incomplete or unsafe index") { try pick.validateFiles() }
        }
        let part = model.appendingPathComponent("part.safetensors")
        let map = #"{"weight_map":{"a":"model.safetensors","b":"model.safetensors","c":"part.safetensors"}}"#
        try Data(map.utf8).write(to: index)
        try Data(count: 16).write(to: part)
        let indexed = try pick.validateFiles()
        try check(indexed.shards == 2 && indexed.weightBytes == 1040, "unique indexed files only")
        try Data().write(to: part)
        try rejects("truncated after selection") { try pick.validateFiles() }
        await state.inspect()?.value
        guard case .invalid = state.selection else { throw Failure(test: "stale preview after removing a shard") }
        state.options = LaunchOptions()
        await state.inspect()?.value
        guard case .empty = state.selection else { throw Failure(test: "cleared preview") }
        try fm.removeItem(at: index)
        try fm.removeItem(at: part)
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
        let mixed = """
        {"model_type":"qwen4_moe_text","text_config":{"model_type":"qwen4_moe","num_hidden_layers":2,
        "layer_types":["linear_attention","indexed_attention"],"max_position_embeddings":32768},
        "quantization_config":{"bits":6,"group_size":64,"layer":{"mode":"affine","bits":8,"group_size":64}}}
        """
        try Data(mixed.utf8).write(to: config)
        try rejects("missing adapter") { try pick.validateFiles() }
        let adapterConfig = patch.appendingPathComponent("adapter_config.json")
        try Data(count: 16).write(to: patch.appendingPathComponent("adapter_model.safetensors"))
        try Data("{}".utf8).write(to: adapterConfig)
        try rejects("adapter metadata") { try pick.validateFiles() }
        let header = """
        {"base_model_name_or_path":"Qwen/Qwen4-35B-A3B","peft_type":"LORA","target_modules":["lm_head"],
         "r":1,"lora_alpha":1,"lora_dropout":0,"inference_mode":true,"fan_in_fan_out":false,"bias":"none"}
        """
        try Data(header.replacingOccurrences(of: "lm_head", with: "mlp").utf8).write(to: adapterConfig)
        try rejects("wrong patch target") { try pick.validateFiles() }
        try Data(header.utf8).write(to: adapterConfig)
        try pick.validateFiles()
        pick.mode = .ane
        let twoLayer = try pick.validateFiles()
        try check(twoLayer.format == .mixed && twoLayer.kvBytes(contextK: 192) == 67_108_864,
                  "indexed attention and model context cap")
        pick.adapter = ""
        try rejects("NPU without patch at selection") { try pick.validateFiles() }
        pick.mode = .gpu
        try pick.validateFiles()
        try writeConfig(#"{"model_type":"qwen4_moe","full_attention_interval":0}"#)
        try rejects("invalid layer interval") { try pick.validateFiles() }
        print("PASS model family, shard index and symlinks, Q4, mixed PEFT, context cap and KV16 estimates")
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

    @MainActor static func solving() throws {
        let run = Runtime()
        try check(!run.solve && run.settingsForSend() == .chat, "solve defaults off")
        run.solve = true
        let question = ChatLine(isUser: true, text: "計算答案")
        let selected = run.settingsForSend()
        let body = try LocalAPI.chatBody(model: "fixture", lines: [question], settings: selected)
        let obj = try JSONSerialization.jsonObject(with: body) as? [String: Any]
        let template = obj?["chat_template_kwargs"] as? [String: Bool]
        try check(obj?["reasoning_effort"] as? String == "medium" && template?["enable_thinking"] == true &&
                  obj?["max_tokens"] as? Int == 2048 && obj?["temperature"] as? Double == 0 &&
                  obj?["stream"] as? Bool == true, "solve payload")
        run.options.documents = true
        run.setLookup(true)
        try check(run.settingsForSend() == .lookup && !run.settingsForSend().solving, "lookup ignores solve")
        run.setLookup(false)
        try check(run.settingsForSend() == .solve && !Runtime().solve, "in-memory chat choice only")
        run.solve = false
        try check(run.settingsForSend() == .chat && selected.solving, "send snapshots current mode")

        let hidden = #"data: {"choices":[{"delta":{"reasoning_content":"private-fixture"}}]}"# + "\n\n"
        let answer = #"data: {"choices":[{"delta":{"reasoning":"private-fixture","content":"答案"}}]}"# + "\n\n"
        let end = #"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"# + "\n\ndata: [DONE]\n\n"
        var stream = ReplyStream(solving: true)
        var text = ""
        for byte in (hidden + answer + end).utf8 {
            try stream.append(Data([byte])) { text += $0 }
        }
        try check(try stream.finish() && text == "答案", "only visible answer survives fragmented solve")
        let lines = [question, ChatLine(isUser: false, text: text), ChatLine(isUser: true, text: "追問")]
        let history = try LocalAPI.chatBody(model: "fixture", lines: lines)
        let json = String(decoding: history, as: UTF8.self)
        try check(json.contains("答案") && !json.contains("private-fixture") && !json.contains("reasoning_content"),
                  "no private fields in next turn")

        let blank = #"data: {"choices":[{"delta":{"content":" \n\t"}}]}"# + "\n\n"
        for input in [hidden + end, hidden + blank + end] {
            var limited = ReplyStream(solving: true)
            try limited.append(Data(input.utf8)) { _ in }
            do {
                _ = try limited.finish()
                throw Failure(test: "empty answer succeeded")
            } catch LocalFailure.solveLimit {
                try check(LocalFailure.solveLimit.localizedDescription.contains("上限"), "empty answer limit notice")
            }
        }
        var stopped = ReplyStream(solving: true)
        var pair = [question, ChatLine(isUser: false, text: "")]
        try stopped.append(Data(hidden.utf8)) { pair[1].text += $0 }
        var draft = ""
        ChatLine.interrupt(&pair, draft: &draft)
        try check(pair.isEmpty && draft == question.text, "stop before answer restores question")
        try rejects("missing DONE must not finish") { _ = try stopped.finish() }
        let failure = #"data: {"error":{"message":"reload_required: private-fixture"}}"# + "\n\n"
        do {
            var broken = ReplyStream(solving: true)
            try broken.append(Data((hidden + failure + end).utf8)) { _ in }
            throw Failure(test: "solve ignored stream error")
        } catch LocalFailure.reloadRequired {}
        print("PASS solve opt-in, lookup isolation, fragmented answer, history, empty limit, stop and retirement")
    }

    static func manualPaths() throws {
        let model = "/Model data/繁體 日文 $MODEL 'A' %20"
        let patch = "/Other data/v3.2 (copy)"
        let path = try LaunchOptions.manualFolder(model + "/\r\n")
        try check(path == model, "model path changed")
        let options = LaunchOptions(model: path, adapter: try LaunchOptions.manualFolder(patch))
        let args = try options.arguments()
        try check(Array(args.prefix(5)) == ["local", "--model", model, "--adapter", patch],
                  "two paths must remain separate literal arguments")
        for input in ["", "/", "//example/folder", "/../bad", "/a/./b", "relative", "~/Name",
                      "/a\n/b", "/a\0/b", "file:///folder", "https://example.org", "/a\tb",
                      "/" + String(repeating: "a", count: 1024)] {
            try rejects("malformed manual path") { _ = try LaunchOptions.manualFolder(input) }
        }
        print("PASS manual path selection, Unicode, literal arguments and invalid input")
    }

    @MainActor static func main() async throws {
        try manualPaths()
        try await files()
        try endpointProof()
        try solving()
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
            let pending = state.lookup.begin()
            pending.record("002901")
            state.lookup.finish(interrupted: false)
            state.cancelReply()
            try check(!state.lookup.interrupted && state.lookup.answer == "002901", "idle stop keeps completed answer")
        }
        // Cancel after a second fragment has arrived but before the next UI refresh.
        let stopped = state.lookup.begin()
        stopped.record("片")
        state.lookup.refresh()
        stopped.record("片段")
        state.cancelReply()
        state.setLookup(false)
        state.setLookup(true)
        try check(state.lookup.interrupted && state.lookup.answer == "片段", "stop preserves unpainted bytes and status")
        try check(state.lookup.request()?.first?.text == document + "\n\n請反向輸出。", "partial answer never replayed")
        let retryLookup = state.lookup.begin()
        try check(!state.lookup.interrupted && state.lookup.answer.isEmpty, "same question retry clears prior result")
        stopped.record("舊請求")
        retryLookup.record("新答案")
        state.lookup.finish(interrupted: false)
        try check(!state.lookup.interrupted && state.lookup.answer == "新答案", "late fragments cannot affect retry")
        state.lookup.begin().record("部分答案")
        state.cancelReply()
        state.lookup.question = "另一題"
        try check(!state.lookup.interrupted && state.lookup.answer.isEmpty, "new question clears interrupted result")
        state.lookup.begin().record("片段")
        state.cancelReply()
        state.lookup.document = document + "!"
        try check(!state.lookup.interrupted && state.lookup.answer.isEmpty, "new document clears interrupted result")
        state.lookup.document = document
        let failedLookup = state.lookup.begin()
        var broken = ReplyStream()
        do {
            let frame = #"data: {"choices":[{"delta":{"content":"測試字"}}]}"# + "\n\n"
            try broken.append(Data(frame.utf8)) { failedLookup.record($0) }
            _ = try broken.finish()
            throw Failure(test: "truncated lookup succeeded")
        } catch LocalFailure.malformed {
            state.cancelReply()
        }
        try check(state.lookup.interrupted && state.lookup.answer == "測試字", "disconnect keeps partial lookup")
        state.stop()
        try check(!state.readingTable && state.lookup.interrupted && state.lookup.answer == "測試字",
                  "stopping the engine retains the interrupted answer for copying")
        try rejects("lookup disallows multi-turn history") {
            _ = try LocalAPI.chatBody(model: "test", lines: lines, settings: .lookup)
        }
        state.setLookup(false)
        try check(!state.readingTable && state.lookup.document == document && state.draft == "原本的對話草稿",
                  "independent conversation and lookup")
        state.setLookup(true)
        state.clear()
        try check(state.lookup.document.isEmpty && state.lookup.answer.isEmpty && !state.lookup.interrupted &&
                  state.draft == "原本的對話草稿", "clear table only")
        state.baseline()
        state.setLookup(true)
        try check(!state.readingTable && !state.allowsLookup && !state.options.documents, "rollback disables lookup")
        print("PASS independent lookup, cancel, disconnect, no partial replay, retry, reset and baseline")

        let frames = [
            ": ping", "",
            #"data: {"choices":[{"delta":{"role":"assistant","content":""}}]}"#,
            #"data: {"choices":[{"delta":{"reasoning_content":"private"}}]}"#,
            #"data: {"choices":[{"delta":{"content":"測試字"}}]}"#,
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
                try check(try !stream.finish() && text == "測試字\n🌙 ", "fragmented stream")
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
        // The backend may send an SSE error after a 200 response and partial output.
        let sampleDetail = "/fixture/sample-model\nprivate prompt\nsample-credential"
        let fatal = "reload_required: ANE prefill did not drain. Restart the engine."
        try check(LocalFailure.engineReason(fatal + " timeout " + sampleDetail).contains("純 GPU 基準"),
                  "a retired model needs a restart even if the original error was a timeout")
        try check(LocalFailure.engineReason("normal timeout").contains("減少輸入"),
                  "a normal request timeout does not retire a working engine")
        try check(LocalFailure.serverFailure(fatal, prefix: "HTTP 503 · ") == .reloadRequired &&
                  LocalFailure.serverFailure("error reading " + fatal, prefix: "") != .reloadRequired,
                  "only a server marker retires the model")
        try check(LocalFailure.engineReason("Metal qwen4 ANE prefill failed (code=2 [Timeout])")
                  .contains("純 GPU 基準"), "diagnose a device timeout separately from request limits")
        let retiredBody = try JSONSerialization.data(withJSONObject: ["error": ["message": fatal + " " + sampleDetail]])
        var interruptedReply = ReplyStream()
        var seen = ""
        do {
            let input = Data((frames[4] + "\r\ndata: ").utf8) + retiredBody + Data("\r\n\r\ndata: [DONE]\r\n".utf8)
            for b in input { try interruptedReply.append(Data([b])) { seen += $0 } }
            throw Failure(test: "missed reload marker")
        } catch let failure as LocalFailure {
            try check(failure == .reloadRequired && seen == "測試字" && failure.localizedDescription.contains("純 GPU 基準")
                      && !failure.localizedDescription.contains("sample-model"), "late reload indication")
        }
        for (message, expected) in [("out of memory", "記憶體不足"), ("Prompt length exceeds max_seq_len", "上下文"),
                                    ("qwen4: paged COW Radix KV pool exhausted (needed=3)", "KV 快取"),
                                    ("unknown failure", "重試")] {
            let data = try JSONSerialization.data(withJSONObject: ["error": ["message": message + " " + sampleDetail]])
            let failed = Data((frames[4] + "\r\ndata: ").utf8) + data + Data("\r\n\r\ndata: [DONE]\r\n".utf8)
            var stream = ReplyStream()
            var partial = ""
            do {
                for byte in failed { try stream.append(Data([byte])) { partial += $0 } }
                throw Failure(test: "missed late SSE error")
            } catch LocalFailure.message(let text) {
                try check(partial == "測試字" && text.contains(expected) && text.count < 100 &&
                          !text.contains("private") && !text.contains("sample-credential") && !text.contains("/fixture"),
                          "safe, actionable late error")
            }
        }
        var interrupted = lines + [ChatLine(isUser: false, text: "未完成的回答")]
        var draft = ""
        ChatLine.interrupt(&interrupted, draft: &draft)
        let question = ChatLine(isUser: true, text: "另一題")
        let retry = try LocalAPI.chatBody(model: "test", lines: interrupted + [question])
        let object = try JSONSerialization.jsonObject(with: retry) as? [String: Any]
        let clean = object?["messages"] as? [[String: String]]
        try check(draft == lines.last?.text && clean?.dropFirst().compactMap { $0["content"] } ==
                  [lines[0].text, lines[1].text, question.text], "retry restores input and omits failed pair only")
        draft = "未送出的草稿"
        interrupted = lines + [ChatLine(isUser: false, text: "")]
        ChatLine.interrupt(&interrupted, draft: &draft)
        try check(draft == "未送出的草稿", "failed reply never overwrites a new draft")
        print("PASS app defaults, rollback, chat, 14 fragmented SSE cases, 8 bad streams, safe late errors and retry")
    }
}
