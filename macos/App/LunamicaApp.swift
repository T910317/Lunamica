import SwiftUI
import AppKit

@MainActor
private final class AppDelegate: NSObject, NSApplicationDelegate {
    let runtime = Runtime()
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply { runtime.quit() }
}

@main
struct LunamicaApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("Lunamica", id: "main") {
            HStack(spacing: 0) {
                Sidebar().frame(width: 300)
                Divider()
                Conversation()
            }
            .environmentObject(delegate.runtime)
            .tint(.mica)
            .frame(minWidth: 810, minHeight: 535)
        }
        .windowResizability(.contentMinSize)
        .defaultSize(width: 988, height: 660)
        .restorationBehavior(.disabled)
        .commands {
            CommandGroup(replacing: .help) {
                Button("Lunamica 使用說明") {
                    if let url = Bundle.main.url(forResource: "QuickStart", withExtension: "txt") {
                        NSWorkspace.shared.open(url)
                    }
                }
            }
            CommandGroup(replacing: .newItem) {
                Button("清空目前內容") { delegate.runtime.clear() }.keyboardShortcut("n")
            }
        }
    }
}

private extension Color {
    static let mica = Color(nsColor: NSColor(name: nil) { appearance in
        if appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua {
            return NSColor(srgbRed: 0.34, green: 0.84, blue: 0.73, alpha: 1)
        }
        return NSColor(srgbRed: 0.02, green: 0.42, blue: 0.36, alpha: 1)
    })
}

private struct Sidebar: View {
    @EnvironmentObject private var run: Runtime
    @State private var pathTarget: PathTarget?

    private struct PathTarget: Identifiable {
        let title: String
        let adapter: Bool
        var id: Bool { adapter }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 9) {
                Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 44, height: 44)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Lunamica").font(.title2.weight(.semibold))
                    let version = Bundle.main.object(forInfoDictionaryKey: "LunamicaVersion") as? String ?? "Preview"
                    let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String
                    let label = build.map { "\(version) (\($0))" } ?? version
                    Text(label).font(.caption).foregroundStyle(.secondary)
                        .lineLimit(1).minimumScaleFactor(0.8).help(label)
                }
                Spacer()
                Status()
            }
            .padding(18)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 15) {
                    folderRow("MLX 模型", adapter: false)
                    folderRow("v3.2 繁中補丁", adapter: true)
                    Divider()
                    HStack {
                        Text("推理模式")
                        Spacer()
                        Picker("推理模式", selection: $run.options.mode) {
                            ForEach(LaunchOptions.Mode.allCases) { mode in Text(mode.title).tag(mode) }
                        }
                        .labelsHidden().fixedSize()
                        .onChange(of: run.options.mode) { _, mode in
                            if mode == .baseline { run.options.documents = false }
                            if mode != .ane { run.options.metalTiles = false }
                            run.inspect()
                        }
                    }
                    Text(modeDescription)
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    if run.options.mode == .ane {
                        Toggle("HT35 Metal 分塊加速（實驗）", isOn: $run.options.metalTiles)
                            .help("調整 GPU 處理專家的分塊方式。取消勾選後重啟即可還原。")
                    }
                    VStack(alignment: .leading, spacing: 7) {
                        Text("上下文長度 · KV16")
                        Picker("上下文長度", selection: $run.options.contextK) {
                            ForEach(LaunchOptions.windows, id: \.self) { Text("\($0)K").tag($0) }
                        }
                        .labelsHidden().pickerStyle(.segmented)
                        Text("對話紀錄、這次的輸入和回覆共用上限。")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Toggle("最多保留四份文件快照（實驗）", isOn: $run.options.documents)
                        .disabled(run.options.mode == .baseline)
                        .help("額外在記憶體保留長文件快照，供「單次查表」反覆使用。空間不足時會重算。")
                    HStack {
                        Text("連接埠")
                        Spacer()
                        TextField("8089", text: $run.options.portText)
                            .multilineTextAlignment(.trailing).frame(width: 69)
                            .accessibilityLabel("本機連接埠")
                            .help("請使用 1024 至 65535 的整數")
                    }
                    if run.options.port == nil {
                        Text("請輸入 1024 至 65535。").foregroundStyle(.red).font(.callout)
                    }
                }
                .disabled(run.phase != .idle)
                .padding(19)
            }
            Divider()
            VStack(spacing: 11) {
                if case .invalid(let reason) = run.selection, !run.chat.isEmpty && run.phase == .idle {
                    Text(reason).font(.callout).fixedSize(horizontal: false, vertical: true)
                }
                Button {
                    if run.phase != .idle { run.stop() }
                    else if case .invalid = run.selection { run.notice = ""; run.inspect() }
                    else { run.start() }
                } label: {
                    Label(action.title, systemImage: action.icon)
                        .fontWeight(.medium).frame(maxWidth: .infinity)
                }
                .controlSize(.large).buttonStyle(.borderedProminent)
                .disabled(action.disabled)
                Button { run.baseline() } label: {
                    Label(run.phase == .idle ? "回到純 GPU 基準" : "用純 GPU 基準重啟", systemImage: "arrow.uturn.backward")
                }
                .buttonStyle(.link).font(.callout)
                .disabled(run.phase == .stopping || run.options.mode == .baseline)
                .help("保留模型、補丁、KV16、上下文和連接埠，停用 NPU、快速核心、研究排程與文件快照。")
            }
            .padding(17)
        }
        .background(.regularMaterial)
        .onAppear { run.inspect() }
        .sheet(item: $pathTarget) { target in
            PathEditor(target: target, path: target.adapter ? run.options.adapter : run.options.model)
        }
    }

    private struct PathEditor: View {
        @EnvironmentObject private var run: Runtime
        @Environment(\.dismiss) private var dismiss
        let target: PathTarget
        @State var path: String
        @State private var message = ""
        @FocusState private var editing: Bool

        var body: some View {
            VStack(alignment: .leading, spacing: 12) {
                Text("\(target.title)資料夾路徑").font(.headline)
                Text("在 Finder 選取資料夾，按 ⌥⌘C 複製完整路徑，再貼到下方。")
                    .foregroundStyle(.secondary)
                TextField("完整路徑", text: $path)
                    .accessibilityLabel("\(target.title)資料夾路徑")
                    .focused($editing)
                    .disabled(run.phase != .idle)
                    .onChange(of: path) { _, _ in message = "" }
                    .onSubmit { apply() }
                if !message.isEmpty {
                    Text(message).font(.callout).foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                }
                HStack {
                    Spacer()
                    Button("取消") { dismiss() }.keyboardShortcut(.cancelAction)
                    Button("套用") { apply() }
                        .keyboardShortcut(.defaultAction)
                        .disabled(run.phase != .idle)
                }
            }
            .padding(20)
            .frame(width: 460)
            .onAppear { editing = true }
        }

        private func apply() {
            guard run.phase == .idle else { return }
            do {
                try run.useFolderPath(path, adapter: target.adapter)
                dismiss()
            } catch {
                message = error.localizedDescription
                editing = true
            }
        }
    }

    private var modeDescription: String {
        switch run.options.mode {
        case .gpu: "使用 GPU 快速核心。前綴快取能重用相同的對話開頭，減少重算。"
        case .ane: "讀取長文時可能中斷。長時間使用建議選 GPU。部分運算交給 Core ML，實際裝置由系統決定。35B 實測投影檔約 2.64 GiB。"
        case .baseline: "保留模型、補丁和 KV16，停用 NPU、快速核心、研究排程與文件快照。"
        }
    }

    private var action: (title: String, icon: String, disabled: Bool) {
        switch run.phase {
        case .idle:
            switch run.selection {
            case .empty: ("選擇模型資料夾…", "folder", false)
            case .checking: ("正在檢查檔案…", "arrow.clockwise", true)
            case .invalid: ("重新檢查", "arrow.clockwise", false)
            case .ready: ("啟動引擎", "play.fill", run.options.port == nil)
            }
        case .loading: ("取消啟動", "stop.fill", false)
        case .online, .reloadRequired: ("停止引擎", "stop.fill", false)
        case .stopping: (run.retryStop ? "再次停止引擎" : "正在停止…", "stop.fill", !run.retryStop)
        }
    }

    private func folderRow(_ title: String, adapter: Bool) -> some View {
        let path = adapter ? run.options.adapter : run.options.model
        let required = adapter && run.options.mode == .ane
        return VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 6) {
                Text(title).fontWeight(.medium).fixedSize()
                Text(adapter ? (required ? "必選" : "選填") : "Qwen4 MoE")
                    .font(.caption).foregroundStyle(.secondary)
                    .lineLimit(1).minimumScaleFactor(0.8)
                Spacer(minLength: 2)
                Button("輸入路徑") {
                    pathTarget = PathTarget(title: title, adapter: adapter)
                }
                .buttonStyle(.link).font(.caption).fixedSize()
                .accessibilityLabel("輸入\(title)資料夾路徑")
                if !path.isEmpty {
                    Button("移除") {
                        if adapter { run.clearAdapter() } else { run.clearModel() }
                    }
                    .buttonStyle(.link).font(.caption)
                    .help(adapter ? "清除補丁選擇，保留磁碟上的檔案。" : "清空目前內容與兩個資料夾選擇，保留磁碟上的檔案。")
                }
            }
            Button { run.folder(adapter: adapter) } label: {
                HStack(spacing: 8) {
                    Image(systemName: path.isEmpty ? "folder.badge.plus" : "folder.fill").foregroundStyle(Color.mica)
                    Text(path.isEmpty ? "選擇資料夾…" : URL(fileURLWithPath: path).lastPathComponent)
                        .lineLimit(1).truncationMode(.middle)
                        .foregroundStyle(path.isEmpty ? .secondary : .primary)
                    Spacer(minLength: 2)
                    Image(systemName: "chevron.right").font(.caption).foregroundStyle(.secondary)
                }
                .padding(10).background(.background.opacity(0.8), in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(.separator.opacity(0.7)))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("選擇\(title)資料夾")
            .help(path.isEmpty ? "可用 ⇧⌘G 前往指定資料夾" : path)
            if adapter {
                Text("限混合 6/8-bit。PEFT 在輸出層調整選字，保留原始權重。")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

private struct ModelCheck: View {
    @EnvironmentObject private var run: Runtime

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                switch run.selection {
                case .empty, .checking:
                    ProgressView("正在檢查本機檔案…").frame(maxWidth: .infinity)
                case .invalid(let reason):
                    Label("請調整模型設定", systemImage: "exclamationmark.triangle")
                        .font(.title2.weight(.semibold))
                    Text(reason).lineSpacing(3).textSelection(.enabled)
                    Text("更換資料夾或推理模式後會自動檢查。若已補齊檔案，請按「重新檢查」。")
                        .foregroundStyle(.secondary)
                case .ready(let info):
                    HStack {
                        Label("Qwen4 MoE · \(info.format.rawValue)", systemImage: "cpu")
                            .font(.title2.weight(.semibold))
                        Spacer()
                        Button("重新檢查", systemImage: "arrow.clockwise") { run.inspect() }
                            .labelStyle(.iconOnly).buttonStyle(.borderless).help("重新檢查模型檔案")
                    }
                    Text(run.options.displayModel).lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
                    memory(info)
                    switch info.format {
                    case .q4:
                        Text("4-bit 使用 GPU，補丁欄請留空。啟動時引擎會再核對權重格式。")
                    case .mixed:
                        Text("只支援混合 6/8-bit。啟動時引擎會確認詞嵌入和輸出層是否為 8-bit。")
                    case .undeclared:
                        Text("設定檔未標示量化位元。請先確認是 MLX 4-bit，啟動時再由引擎核對。")
                    }
                }
            }
            .frame(maxWidth: 460, alignment: .leading).padding(24)
            .frame(maxWidth: .infinity)
        }
        .defaultScrollAnchor(.center, for: .alignment)
    }

    @ViewBuilder private func memory(_ info: ModelPreview) -> some View {
        let tokens = info.tokens(contextK: run.options.contextK)
        let kv = info.kvBytes(contextK: run.options.contextK)
        let physical = ProcessInfo.processInfo.physicalMemory
        let share = info.share(contextK: run.options.contextK, physical: physical)
        VStack(alignment: .leading, spacing: 11) {
            LabeledContent("權重檔案（\(info.shards) 個分片）", value: capacity(info.weightBytes))
            LabeledContent("KV16 用滿 \(tokens) tokens 時", value: "約 " + capacity(kv))
            Divider()
            LabeledContent("這台 Mac 的統一記憶體總量", value: capacity(physical))
        }
        .monospacedDigit().padding(15)
        .background(Color.mica.opacity(0.065), in: RoundedRectangle(cornerRadius: 12))
        if share >= 0.9 {
            Label {
                Text("權重檔與滿載 KV 合計約為記憶體容量的 \(share, format: .percent.precision(.fractionLength(0)))。建議改用較小的權重，或縮短上下文。")
            } icon: {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            }
        }
        Text("KV16 以 16 位元保存注意力的鍵和值。這裡只估算一份 KV，權重檔大小也不等於實際用量。系統、引擎暫存、索引與快照都需要額外記憶體。")
            .font(.callout).foregroundStyle(.secondary).lineSpacing(3)
    }

    private func capacity(_ bytes: UInt64) -> String {
        let unit: UInt64 = 1 << 30
        if bytes > 0 && bytes < 1_048_576 { return "小於 1 MiB" }
        if bytes < unit { return String(format: "%.0f MiB", Double(bytes) / 1_048_576) }
        return String(format: bytes % unit == 0 ? "%.0f GiB" : "%.2f GiB", Double(bytes) / Double(unit))
    }
}

private struct Status: View {
    @EnvironmentObject private var run: Runtime
    var body: some View {
        let value: (String, Color) = switch run.phase {
        case .idle: ("未啟動", .secondary)
        case .loading: ("載入中", .orange)
        case .online: ("運作中", .mica)
        case .reloadRequired: ("需重載", .orange)
        case .stopping: (run.retryStop ? "尚未停止" : "停止中", .secondary)
        }
        HStack(spacing: 5) {
            Circle().fill(value.1).frame(width: 6, height: 6)
            Text(value.0).font(.caption.weight(.medium))
        }
        .padding(.horizontal, 9).padding(.vertical, 5)
        .background(value.1.opacity(0.12), in: Capsule())
    }
}

private struct Conversation: View {
    @EnvironmentObject private var run: Runtime
    @FocusState private var composing: Bool
    @State private var copied = false
    @State private var follow = true
    @State private var showModel = false

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 5) {
                    Text(run.model?.id ?? "本機對話").font(.headline).lineLimit(1).truncationMode(.middle)
                    HStack(spacing: 5) {
                        Text(run.endpoint).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(run.endpoint, forType: .string)
                            copied = true
                        } label: {
                            Image(systemName: copied ? "checkmark" : "doc.on.doc")
                        }
                        .buttonStyle(.plain).help("複製 OpenAI 相容 API 位址").accessibilityLabel("複製 API 位址")
                        .disabled(run.phase != .online)
                        .task(id: copied) {
                            if copied {
                                try? await Task.sleep(for: .seconds(2))
                                copied = false
                            }
                        }
                    }.foregroundStyle(.secondary)
                }
                Spacer()
                if let window = run.model?.context_length {
                    Text("\(window / 1024)K").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                }
                if run.phase == .idle && !run.chat.isEmpty {
                    Button(showModel ? "回到對話" : "模型資訊", systemImage: showModel ? "bubble.left" : "info.circle") {
                        showModel.toggle()
                    }
                    .help("保留對話，切換模型檢查結果與記憶體估算")
                }
                Button { run.clear(); composing = true } label: {
                    Label(run.readingTable ? "清空查表" : "新對話", systemImage: "square.and.pencil")
                }
                .help("清除目前內容（⌘N）")
            }
            .padding(.horizontal, 22).frame(height: 70)
            Divider()
            if run.phase == .online && run.allowsLookup {
                HStack(spacing: 14) {
                    Toggle("單次查表", isOn: Binding(get: { run.readingTable }, set: { run.setLookup($0) }))
                        .toggleStyle(.switch).controlSize(.small).disabled(run.replying)
                    Text(run.readingTable
                         ? "只送出文件和這一題，回答上限 24 tokens。輸入至少 8,320 tokens 才可能重用快照。"
                         : "開啟後可用同一份長文件反覆查詢，原對話會保留。")
                        .font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 20).padding(.vertical, 11)
                .background(Color.mica.opacity(0.055))
            }
            if run.readingTable { table }
            else if run.phase == .idle && !run.options.model.isEmpty && (run.chat.isEmpty || showModel) { ModelCheck() }
            else if run.chat.isEmpty { welcome }
            else { thread }
            // Keep an interrupted lookup accessible even after switching to the GPU baseline.
            if !run.readingTable && run.lookup.interrupted && !run.lookup.answer.isEmpty {
                DisclosureGroup("查表已中斷 · 查看未完成的片段") {
                    Text(verbatim: run.lookup.answer).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.horizontal, 20).padding(.bottom, 10)
            }
            if !run.notice.isEmpty {
                HStack(alignment: .top) {
                    Image(systemName: "exclamationmark.circle").foregroundStyle(.orange)
                    Text(run.notice).textSelection(.enabled).lineLimit(4).help(run.notice)
                    Spacer()
                    Button { run.notice = "" } label: { Image(systemName: "xmark") }
                        .buttonStyle(.plain).accessibilityLabel("關閉提示")
                }
                .font(.callout).padding(12)
                .background(.orange.opacity(0.09), in: RoundedRectangle(cornerRadius: 9))
                .padding(.horizontal, 20).padding(.bottom, 8)
            }
            composer
        }
        .background(Color(nsColor: .textBackgroundColor))
        .onChange(of: run.phase) { _, phase in
            showModel = false
            if phase == .online { composing = true }
        }
    }

    private var table: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("長文件").font(.headline)
            Text("把文件貼在這裡。下一次只要更換下方的問題。")
                .font(.callout).foregroundStyle(.secondary)
            TextEditor(text: $run.lookup.document)
                .accessibilityLabel("查表文件")
                .font(.body).autocorrectionDisabled().privacySensitive()
                .scrollContentBackground(.hidden)
                .padding(7).frame(minHeight: 74)
                .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.secondary.opacity(0.28)))
                .disabled(run.replying)
            HStack {
                Text("查表結果").font(.headline)
                if run.lookup.interrupted {
                    Label("已中斷 · 回覆未完成", systemImage: "pause.circle")
                        .font(.callout).foregroundStyle(.secondary)
                }
            }
            .padding(.top, 4)
            if run.lookup.answer.isEmpty {
                HStack {
                    if run.replying {
                        ProgressView().controlSize(.small)
                        Text(run.since, style: .timer).monospacedDigit()
                    } else {
                        Text(run.lookup.interrupted ? "尚未收到答案，請重試。" : "送出問題後，答案會顯示在這裡。")
                    }
                }.foregroundStyle(.secondary)
            } else {
                Text(verbatim: run.lookup.answer).textSelection(.enabled).font(.system(size: 15))
            }
        }
        .padding(20)
    }

    private var welcome: some View {
        VStack(spacing: 14) {
            if run.phase == .loading || run.phase == .stopping {
                ProgressView().controlSize(.large)
                Text(run.phase == .loading ? "正在載入模型" : "正在釋放模型").font(.title2.weight(.medium))
                Text(run.options.displayModel).lineLimit(1).truncationMode(.middle)
                    .foregroundStyle(.secondary)
                if run.phase == .loading {
                    Text(run.since, style: .timer).monospacedDigit().foregroundStyle(.secondary)
                }
            } else {
                Moon()
                Text(run.phase == .online ? "想先聊什麼？" : "在這台 Mac 上開始對話")
                    .font(.system(size: 23, weight: .semibold))
                if run.phase == .online {
                    Text("回覆由本機模型產生。試試下方的範例，或直接輸入問題。")
                        .foregroundStyle(.secondary)
                    HStack {
                        sample("試試繁中", "請用台灣繁體中文，寫一則提醒同事明天提早半小時開會的短訊。")
                        sample("測試推理", "一個班有 28 人，每組 4 人。每組各借 3 本書，一共需要幾本書？")
                        sample("寫段程式", "寫一個 Python 函式，保留順序並移除清單中的重複值。")
                    }
                } else {
                    Text("請選擇本機 Qwen4 MoE 的 MLX 模型資料夾。\n支援 4-bit 或混合 6/8-bit，第一次建議用 GPU、32K。\nLunamica 不會自動下載模型。")
                        .lineSpacing(4).foregroundStyle(.secondary)
                }
            }
        }
        .multilineTextAlignment(.center).padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func sample(_ label: String, _ text: String) -> some View {
        Button(label) { run.draft = text; composing = true }
            .buttonStyle(.bordered).buttonBorderShape(.capsule).controlSize(.large)
    }

    private var thread: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 22) {
                    ForEach(run.chat) { line in
                        HStack(alignment: .top, spacing: 10) {
                            if line.isUser { Spacer(minLength: 40) }
                            else {
                                Image(systemName: "moon.fill").foregroundStyle(Color.mica).padding(7)
                                    .background(Color.mica.opacity(0.1), in: Circle())
                            }
                            if line.interrupted && !line.isUser {
                                VStack(alignment: .leading, spacing: 6) {
                                    if !line.text.isEmpty {
                                        Text(verbatim: line.text).font(.system(size: 15)).lineSpacing(4).textSelection(.enabled)
                                    }
                                    Label("回覆中斷，這一輪不會加入後續對話。", systemImage: "pause.circle")
                                        .font(.callout).foregroundStyle(.secondary)
                                }
                            } else if line.text.isEmpty {
                                ProgressView().controlSize(.small).padding(.top, 5)
                                if run.solve { Text("解題中").foregroundStyle(.secondary).padding(.top, 4) }
                                Text(run.since, style: .timer).monospacedDigit().foregroundStyle(.secondary).padding(.top, 4)
                            } else {
                                Text(verbatim: line.text).font(.system(size: 15)).lineSpacing(4)
                                    .textSelection(.enabled)
                                    .padding(.horizontal, line.isUser ? 14 : 0)
                                    .padding(.vertical, line.isUser ? 11 : 4)
                                    .background(Color.mica.opacity(line.isUser ? 0.11 : 0),
                                                in: RoundedRectangle(cornerRadius: 15))
                            }
                        }
                    }
                    Color.clear.frame(height: 1).id("bottom")
                }.padding(22)
            }
            .onScrollGeometryChange(for: Bool.self) { geometry in
                geometry.contentSize.height - geometry.visibleRect.maxY < 120
            } action: { _, close in follow = close }
            .onChange(of: run.chat.count) { _, _ in
                follow = true
                proxy.scrollTo("bottom", anchor: .bottom)
            }
            .onChange(of: run.chat.last?.text.utf8.count) { _, _ in
                if follow { proxy.scrollTo("bottom", anchor: .bottom) }
            }
        }
    }

    private var composer: some View {
        let input = run.readingTable ? $run.lookup.question : $run.draft
        let hint = run.readingTable ? "請輸入這次的查表問題" : (run.phase == .online ? "傳訊息給 Lunamica" : "啟動後即可輸入訊息")
        return VStack(spacing: 10) {
            HStack(alignment: .bottom, spacing: 10) {
                TextField(hint, text: input, axis: .vertical)
                    .id(run.readingTable)
                    .autocorrectionDisabled().privacySensitive()
                    .focused($composing).textFieldStyle(.plain).font(.system(size: 15)).lineLimit(1...6)
                    .padding(.vertical, 7).disabled(run.phase != .online || (run.readingTable && run.replying))
                    .onSubmit { run.send() }
                if !run.readingTable {
                    Toggle("解題", isOn: $run.solve)
                        .toggleStyle(.switch).controlSize(.small).fixedSize()
                        .padding(.bottom, 7).disabled(run.phase != .online || run.replying)
                        .help("適合程式和邏輯題。可能需要多等一下，只顯示答案。")
                }
                if run.replying {
                    Button { run.cancelReply() } label: {
                        Image(systemName: "stop.fill").frame(width: 27, height: 27)
                    }
                    .buttonStyle(.bordered).buttonBorderShape(.circle).help("停止回覆").accessibilityLabel("停止回覆")
                } else {
                    Button { run.send() } label: {
                        Image(systemName: "arrow.up").fontWeight(.semibold).frame(width: 27, height: 27)
                    }
                    .buttonStyle(.borderedProminent).buttonBorderShape(.circle)
                    .help("送出（⌘↩）").accessibilityLabel("送出")
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(run.phase != .online || input.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                              || (run.readingTable && run.lookup.document.isEmpty))
                }
            }
            .padding(.leading, 16).padding(.trailing, 9).padding(.vertical, 9)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 18))
            .overlay(RoundedRectangle(cornerRadius: 18).strokeBorder(
                composing ? Color.mica.opacity(0.8) : Color.secondary.opacity(0.3), lineWidth: 1))
            HStack {
                Label("只在本機運算，App 不儲存對話", systemImage: "lock")
                Spacer()
                Text("⌘ ↩ 送出")
            }.font(.caption).foregroundStyle(.secondary)
        }
        .padding(.horizontal, 20).padding(.bottom, 15)
    }
}

private struct Moon: View {
    var body: some View {
        ZStack {
            Circle().fill(LinearGradient(colors: [Color.mica.opacity(0.05), Color.mica.opacity(0.22)],
                                         startPoint: .top, endPoint: .bottom))
            ForEach(0..<3) { i in
                Ellipse().stroke(Color.mica.opacity(0.2 + Double(i) * 0.16), lineWidth: 1.2)
                    .frame(width: 104 - CGFloat(i * 7), height: 33)
                    .rotationEffect(.degrees(-22)).offset(y: 6 + CGFloat(i * 7))
            }
            Image(systemName: "moon.fill").font(.system(size: 34)).foregroundStyle(Color.mica)
                .rotationEffect(.degrees(-18)).offset(x: -6, y: -8)
            Image(systemName: "sparkle").font(.body).foregroundStyle(Color.mica).offset(x: 20, y: -21)
        }.frame(width: 86, height: 86).padding(.bottom, 8).accessibilityHidden(true)
    }
}
