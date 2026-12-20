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
                Button("Lunamica使用說明") {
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

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 9) {
                Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 44, height: 44)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Lunamica").font(.title2.weight(.semibold))
                    Text(Bundle.main.object(forInfoDictionaryKey: "LunamicaVersion") as? String ?? "Preview").font(.subheadline).foregroundStyle(.secondary)
                        .help(Bundle.main.object(forInfoDictionaryKey: "LunamicaVersion") as? String ?? "Lunamica")
                }
                Spacer()
                Status()
            }
            .padding(18)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 15) {
                    folderRow("MLX 模型", adapter: false)
                    folderRow("v3.2 錯字補丁", adapter: true)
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
                        }
                    }
                    if run.options.mode == .ane {
                        Toggle("HT35 Metal 分塊加速（實驗）", isOn: $run.options.metalTiles)
                            .help("調整 GPU 處理專家的分塊大小。只適用混合 6/8-bit 與 v3.2 補丁。")
                        Text("限混合 6/8-bit 搭配 v3.2 補丁。首次啟動會在本機建立約 2.64 GiB 投影檔，可能需要幾分鐘。")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    VStack(alignment: .leading, spacing: 7) {
                        Text("上下文長度")
                        Picker("上下文長度", selection: $run.options.contextK) {
                            ForEach(LaunchOptions.windows, id: \.self) { Text("\($0)K").tag($0) }
                        }
                        .labelsHidden().pickerStyle(.segmented)
                    }
                    Toggle("最多保留四份文件快照（實驗）", isOn: $run.options.documents)
                        .disabled(run.options.mode == .baseline)
                        .help("適用於反覆查詢相同長文件。只在記憶體內保留符合條件的快照。")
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
                Button {
                    if run.phase == .idle { run.start() } else { run.stop() }
                } label: {
                    Label(startTitle, systemImage: run.phase == .idle ? "play.fill" : "stop.fill")
                        .fontWeight(.medium).frame(maxWidth: .infinity)
                }
                .controlSize(.large).buttonStyle(.borderedProminent)
                .disabled((run.phase == .stopping && !run.retryStop) || (run.phase == .idle && run.options.port == nil))
                Button { run.baseline() } label: {
                    Label(run.phase == .idle ? "回到純 GPU 基準" : "用純 GPU 基準重啟", systemImage: "arrow.uturn.backward")
                }
                .buttonStyle(.link).font(.callout)
                .disabled(run.phase == .stopping || run.options.mode == .baseline)
                .help("保留模型、補丁、上下文與連接埠，關閉實驗加速。")
            }
            .padding(17)
        }
        .background(.regularMaterial)
    }

    private var startTitle: String {
        switch run.phase {
        case .idle: run.options.model.isEmpty ? "選擇模型並啟動" : "啟動引擎"
        case .loading: "取消啟動"
        case .online: "停止引擎"
        case .stopping: run.retryStop ? "再次停止引擎" : "正在停止…"
        }
    }

    private func folderRow(_ title: String, adapter: Bool) -> some View {
        let path = adapter ? run.options.adapter : run.options.model
        let required = adapter && run.options.mode == .ane
        return VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 6) {
                Text(title).fontWeight(.medium)
                Text(adapter ? (required ? "必選" : "選填") : "Qwen4-35B-A3B")
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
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
        }
    }
}

private struct Status: View {
    @EnvironmentObject private var run: Runtime
    var body: some View {
        let value: (String, Color) = switch run.phase {
        case .idle: ("未啟動", .secondary)
        case .loading: ("載入中", .orange)
        case .online: ("運作中", .mica)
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
            else if run.chat.isEmpty { welcome }
            else { thread }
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
        .onChange(of: run.phase) { _, phase in if phase == .online { composing = true } }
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
            Text("查表結果").font(.headline).padding(.top, 4)
            if run.lookup.answer.isEmpty {
                HStack {
                    if run.replying {
                        ProgressView().controlSize(.small)
                        Text(run.since, style: .timer).monospacedDigit()
                    } else {
                        Text("送出問題後，答案會顯示在這裡。")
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
                    Text(run.options.model.isEmpty
                         ? "在左邊選擇本機 Qwen4 模型資料夾，再啟動引擎。\n需要自己準備 MLX 權重，Lunamica不會下載模型。"
                         : "模型已選好。按左下角的「啟動引擎」就能開始。\n如果不確定怎麼設定，建議先使用 GPU。")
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
                            if line.text.isEmpty {
                                ProgressView().controlSize(.small).padding(.top, 5)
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
        let hint = run.readingTable ? "請輸入這次的查表問題" : (run.phase == .online ? "傳訊息給Lunamica" : "啟動後即可輸入訊息")
        return VStack(spacing: 10) {
            HStack(alignment: .bottom, spacing: 10) {
                TextField(hint, text: input, axis: .vertical)
                    .id(run.readingTable)
                    .autocorrectionDisabled().privacySensitive()
                    .focused($composing).textFieldStyle(.plain).font(.system(size: 15)).lineLimit(1...6)
                    .padding(.vertical, 7).disabled(run.phase != .online || (run.readingTable && run.replying))
                    .onSubmit { run.send() }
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
