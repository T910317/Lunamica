// Optional integration probe. Standalone executable, never linked into the app.
// Place it in an isolated directory next to a symlink named lunamica pointing to
// the packaged Contents/MacOS/lunamica. Use only with local weights and an unused port.
import Foundation

@main @MainActor
struct ClientProbe {
    struct Failure: LocalizedError {
        let why: String
        init(_ why: String) { self.why = why }
        var errorDescription: String? { why }
    }

    static func wait(seconds: Int, until ready: () -> Bool) async throws {
        let end = ContinuousClock.now + .seconds(seconds)
        while !ready() {
            if .now >= end { throw Failure("deadline") }
            try await Task.sleep(for: .milliseconds(100))
        }
    }

    static func ready(_ run: Runtime) async throws {
        try await wait(seconds: 1850) { run.phase == .online || run.phase == .idle }
        guard run.phase == .online, let model = run.model,
              model.id == "lunamica-qwen4", model.context_length == run.options.contextK * 1024 else {
            throw Failure("readiness or context mismatch. " + run.notice)
        }
        print("PASS child ownership, model list, \(run.options.mode.rawValue), \(run.options.contextK)K")
    }

    static func chat(_ run: Runtime, synthetic: Bool) async throws {
        run.clear()
        let expected = synthetic ? "AAAA" : "482931"
        let settings = synthetic ? ReplySettings(limit: 4, temperature: 0) : .chat
        let prompts = synthetic ? ["First test", "Second test"] : [
            "請只輸出六位數 482931，不要加標點或解釋。",
            "只重複你上一則回覆的六位數，不要加標點或解釋。"
        ]
        for (index, text) in prompts.enumerated() {
            run.draft = text
            run.send(chatSettings: settings)
            try await wait(seconds: 940) { !run.replying }
            guard run.phase == .online, run.notice.isEmpty || (synthetic && run.reachedLimit),
                  run.chat.count == 2 * (index + 1),
                  let answer = run.chat.last, !answer.isUser else {
                throw Failure("turn \(index + 1) failed. " + run.notice)
            }
            let text = synthetic ? answer.text : answer.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard text == expected else {
                throw Failure("turn \(index + 1) wrong text. \(answer.text.prefix(100))")
            }
            print("PASS \(synthetic ? "synthetic transport" : "model") streaming reply \(index + 1)")
        }
        run.clear()
        guard run.chat.isEmpty, run.draft.isEmpty else { throw Failure("conversation reset") }
    }

    static func lookup(_ run: Runtime, synthetic: Bool) async throws {
        run.setLookup(true)
        let filler = String(repeating: "前往北館的來賓請領取入場證並依序入座。\n", count: 520)
        run.lookup.document = "會議編號清單。\n" + filler +
            "【正式公告】青松會議編號是 561744。白雲會議編號是 973115。\n" + filler
        for (name, code) in [("青松", "561744"), ("白雲", "973115")] {
            run.lookup.question = "請只輸出\(name)會議的六位數編號，不加標點。"
            run.send()
            try await wait(seconds: 240) { !run.replying }
            let expected = synthetic ? String(repeating: "A", count: 24) : code
            guard run.lookup.answer.trimmingCharacters(in: .whitespacesAndNewlines) == expected,
                  run.chat.isEmpty, run.phase == .online else {
                throw Failure("document reply mismatch. " + run.notice + " " + run.lookup.answer.prefix(48))
            }
            print("PASS independent one-shot lookup \(name)")
        }
        run.clear()
        run.setLookup(false)
    }

    static func solve(_ run: Runtime) async throws {
        guard !run.readingTable, !run.solve else { throw Failure("unexpected default reasoning") }
        run.clear()
        run.solve = true
        defer { run.solve = false }
        guard run.settingsForSend() == .solve else { throw Failure("reasoning option not applied") }
        run.draft = "I have 4 trays. Each tray has 7 pears. I give 3 pears away. How many pears remain? Return just the decimal integer."
        run.send()
        guard run.replying else { throw Failure("reasoning did not start") }
        try await wait(seconds: 150) { !run.replying }
        guard run.phase == .online, run.chat.count == 2, run.notice.isEmpty,
              let last = run.chat.last, !last.isUser, !last.interrupted,
              last.text.trimmingCharacters(in: .whitespacesAndNewlines) == "25" else {
            throw Failure("reasoning transport or final answer mismatch")
        }
        run.clear()
        print("PASS opt-in solve, final content only")
    }

    static func test(_ run: Runtime) async throws {
        let argv = CommandLine.arguments
        let flags = Set(argv.dropFirst(6))
        guard argv.count >= 6, let mode = LaunchOptions.Mode(rawValue: argv[1]),
              argv[2].hasPrefix("/"), argv[3] == "-" || argv[3].hasPrefix("/"),
              let k = Int(argv[5]), LaunchOptions.windows.contains(k),
              flags.isSubset(of: ["--documents", "--baseline", "--cancel", "--synthetic", "--exit-ready", "--solve"]) else {
            throw Failure("Usage: ClientProbe gpu|ane|baseline /absolute/model /absolute/adapter|- PORT 32|64|128|192 [--documents] [--baseline] [--cancel] [--synthetic] [--exit-ready] [--solve]")
        }
        let chosen = LaunchOptions(model: argv[2], adapter: argv[3] == "-" ? "" : argv[3], mode: mode,
                                   contextK: k, portText: argv[4], documents: flags.contains("--documents"))
        _ = try chosen.arguments()
        run.options = chosen
        if flags.contains("--cancel") {
            run.start()
            try await Task.sleep(for: .milliseconds(260))
            guard run.phase == .loading || run.phase == .online else { throw Failure("early exit. " + run.notice) }
            run.stop()
            run.stop()
            try await wait(seconds: 20) { run.phase == .idle }
            try chosen.preflight()
            print("PASS early stop, repeated stop, port released")
        }
        run.start()
        try await ready(run)
        if flags.contains("--exit-ready") {
            guard let pid = run.enginePID, pid > 0 else { throw Failure("missing engine PID") }
            // Abrupt exit is isolated to this probe. The backend must notice the missing parent.
            print("CHILD_PID=\(pid)")
            fflush(nil)
            _exit(70)
        }
        if flags.contains("--cancel") {
            run.draft = String(repeating: "請稍後再處理這段長文。", count: 680)
            run.send()
            guard run.replying else { throw Failure("generation never started") }
            try await Task.sleep(for: .milliseconds(100))
            run.cancelReply()
            guard !run.replying else { throw Failure("generation not cancelled") }
            run.clear()
            print("PASS cancelled in-flight reply")
        }
        try await chat(run, synthetic: flags.contains("--synthetic"))
        if flags.contains("--solve") {
            try await solve(run)
            guard run.settingsForSend() == .chat else { throw Failure("normal chat settings not restored") }
        }
        if chosen.documents {
            try await lookup(run, synthetic: flags.contains("--synthetic"))
        }
        if flags.contains("--baseline") {
            run.baseline()
            try await ready(run)
            var expected = chosen
            expected.restoreBaseline()
            guard expected == run.options else { throw Failure("rollback arguments") }
            try await chat(run, synthetic: flags.contains("--synthetic"))
            print("PASS GPU baseline restart with original adapter and context")
        }
        run.stop()
        run.stop()
        try await wait(seconds: 20) { run.phase == .idle }
        try chosen.preflight()
        print("PASS engine stopped and port released")
    }

    static func main() async {
        let run = Runtime()
        do { try await test(run) }
        catch {
            run.stop()
            try? await wait(seconds: 20) { run.phase == .idle }
            print("FAIL \(error.localizedDescription)")
            exit(1)
        }
    }
}
