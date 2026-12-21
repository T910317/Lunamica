// Run with HealthMock.py. Uses only the mock in a private temporary directory.
import Foundation

@main @MainActor
struct HealthProbe {
    struct Failure: Error { let reason: String }

    static func wait(_ reason: String, until done: () -> Bool) async throws {
        let end = ContinuousClock.now + .seconds(16)
        while !done() {
            if .now >= end { throw Failure(reason: reason) }
            try await Task.sleep(for: .milliseconds(100))
        }
    }

    static func test(_ run: Runtime) async throws {
        let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        func scenario(_ name: String) throws {
            try name.write(to: root.appendingPathComponent("scenario"), atomically: true, encoding: .utf8)
        }
        func polls() -> [String] {
            let log = try? String(contentsOf: root.appendingPathComponent("polls"), encoding: .utf8)
            return (log ?? "").split(separator: "\n").map(String.init)
        }
        func exists(_ name: String) -> Bool {
            FileManager.default.fileExists(atPath: root.appendingPathComponent(name).path)
        }
        let selected = LaunchOptions(model: root.path, adapter: root.path, mode: .ane,
                                     contextK: 192, portText: CommandLine.arguments[1],
                                     documents: true, metalTiles: true)
        try scenario("busy")
        run.options = selected
        run.start()
        try await wait("mock startup") { run.phase == .online }
        guard let first = run.enginePID, let port = selected.port else { throw Failure(reason: "first PID") }
        run.draft = "未送出的草稿"
        for control in ["busy", "disconnect", "wrong-schema", "wrong-code"] {
            try scenario(control)
            try await wait(control) { polls().contains("ane \(control)") }
            try await Task.sleep(for: .milliseconds(300))
            guard run.phase == .online, run.notice.isEmpty else { throw Failure(reason: "false retirement") }
        }
        print("PASS busy 503, disconnect, different schema and 200 do not retire")
        try scenario("retired")
        try await wait("external retirement missed") { run.phase == .reloadRequired }
        run.send()
        guard !run.replying, run.draft == "未送出的草稿", run.notice.contains("純 GPU 基準") else {
            throw Failure(reason: "blocked send or notice")
        }
        print("PASS external retirement with no chat request")
        run.baseline()
        try await wait("manual restart") { run.phase == .online }
        var baseline = selected
        baseline.restoreBaseline()
        guard let second = run.enginePID, first != second, run.options == baseline else {
            throw Failure(reason: "restart ownership or options")
        }
        let old = LocalAPI(port: port, pid: first)
        do {
            try await Task.detached { try old.checkHealth() }.value
            throw Failure(reason: "stale PID verified")
        } catch LocalFailure.unrelated {}
        try await Task.sleep(for: .seconds(11))
        guard run.phase == .online, run.draft == "未送出的草稿", !polls().contains("baseline retired") else {
            throw Failure(reason: "baseline polled, retired or lost draft")
        }
        print("PASS manual baseline, new PID, old PID blocked, no baseline polling")
        run.stop()
        try await wait("stop baseline") { run.phase == .idle }
        try scenario("exit")
        run.options = selected
        run.start()
        try await wait("exit 125") { run.phase == .idle && run.notice.contains("已退出") }
        guard run.enginePID == nil else { throw Failure(reason: "stale child on exit") }
        print("PASS child exit 125 stays idle")
        try scenario("late")
        run.start()
        try await wait("pending probe") { exists("in-flight") }
        run.baseline()
        try await wait("replacement") { run.phase == .online }
        try await Task.sleep(for: .milliseconds(400))
        guard run.phase == .online, run.options == baseline, exists("stopping"), !exists("unexpected-post") else {
            throw Failure(reason: "late response, missing shutdown or automatic chat")
        }
        print("PASS delayed retirement during restart, no POST or stale response")
    }

    static func main() async {
        let run = Runtime()
        var failed = false
        do { try await test(run) }
        catch { print("FAIL \(error) \(run.notice)"); failed = true }
        run.stop()
        try? await wait("child exit") { run.phase == .idle }
        if failed || run.enginePID != nil { exit(1) }
    }
}
