import AppKit
import SkyfallCore
import SkyfallSession
import SwiftUI

// ---------------------------------------------------------------------------
// Coding agents: the server that listens for them while they are allowed, and
// Settings › Agents.
// ---------------------------------------------------------------------------

/// Something an agent asked for lately.
struct AgentActivity: Identifiable, Equatable {
    enum State { case running, done, failed }

    let id = UUID()
    var client: String
    var what: String
    var at = Date()
    var state = State.running
}

/// An agent that has Skyfall among its tools and runs now.
struct ConnectedAgent: Identifiable, Equatable {
    let id = UUID()
    var client: String
    var folder: String?
    /// What its calls carry; nil when it sent none.
    var session: String?
    var since = Date()
    var requests = 0
    var lastRequest: Date?

    var use: String {
        guard let lastRequest else { return "Not used yet" }
        return "\(requests) request\(requests == 1 ? "" : "s"), last at \(lastRequest.formatted(date: .omitted, time: .shortened))"
    }
}

@MainActor
final class AgentsModel: ObservableObject {
    static let kept = 8

    @Published var connected: [ConnectedAgent] = []

    @Published var activity: [AgentActivity] = []
    /// The socket could not be made: agents are on and cannot connect.
    @Published var failed = false
    private var server: AgentServer?

    var working: AgentActivity? { activity.first { $0.state == .running } }

    /// Who is there, in a few words; nil when nobody is.
    var presence: String? {
        switch connected.count {
        case 0: nil
        case 1: "\(connected[0].client) is connected"
        default: "\(connected.count) agents are connected"
        }
    }

    /// Listen, or stop listening and end what runs for an agent.
    func apply(_ settings: AgentSettings, answer: @escaping @MainActor (AgentCall) async -> AgentReply) {
        guard settings.isOn else {
            server?.stop()
            server = nil
            failed = false
            return
        }
        guard server == nil else { return }
        let new = AgentServer { [weak self] call in
            await self?.handle(call, answer: answer) ?? AgentReply("Skyfall is closing.", isError: true)
        }
        failed = !new.start()
        server = failed ? nil : new
    }

    /// Lists the agent until it hangs up, which ends `answer`.
    private func stay(_ call: AgentCall, answer: @MainActor (AgentCall) async -> AgentReply) async -> AgentReply {
        let agent = ConnectedAgent(
            client: AgentCall.shownName(call.client), folder: call.folder.flatMap(AgentCall.shown), session: call.session
        )
        connected.append(agent)
        let reply = await answer(call)
        connected.removeAll { $0.id == agent.id }
        return reply
    }

    func handle(
        _ call: AgentCall, answer: @MainActor (AgentCall) async -> AgentReply
    ) async -> AgentReply {
        if call.tool == .connect { return await stay(call, answer: answer) }
        if let session = call.session, let index = connected.firstIndex(where: { $0.session == session }) {
            connected[index].requests += 1
            connected[index].lastRequest = Date()
        }
        guard call.tool != .stop else { return await answer(call) }
        let entry = AgentActivity(client: call.client, what: Self.words(for: call))
        activity = [entry] + activity.prefix(Self.kept - 1)
        let reply = await answer(call)
        if let index = activity.firstIndex(where: { $0.id == entry.id }) {
            activity[index].state = reply.isError ? .failed : .done
            if let what = reply.what { activity[index].what = what }
        }
        return reply
    }

    /// Until it is known what the control is called.
    private static func words(for call: AgentCall) -> String {
        switch call.tool {
        case .look: "Read \(call.app.map { String($0.prefix(40)) } ?? "the screen")"
        case .click: "Click"
        case .clickPoint: "Click \(call.label.flatMap(AgentCall.shown) ?? "a point")"
        case .type: "Type"
        case .press: "Press a key"
        case .scroll: "Scroll"
        case .drag: "Draw"
        case .screenshot: "Take a picture of \(call.app.map { String($0.prefix(40)) } ?? "the app in front")"
        case .open: "Open \((call.app ?? call.url ?? "").prefix(60))"
        case .batch: "Run \(call.steps?.count ?? 0) steps"
        case .stop, .connect: ""
        }
    }
}

/// How an agent is told about Skyfall.
enum AgentSetup: String, CaseIterable {
    case claudeCode, other

    var title: String { self == .claudeCode ? "Claude Code" : "Other agents" }

    var hint: String {
        self == .claudeCode
            ? "Run this once in Terminal, then start a new session."
            : "Add this to the agent\u{2019}s MCP settings."
    }

    func text(executable: String) -> String {
        switch self {
        case .claudeCode:
            let quoted = "'" + executable.replacingOccurrences(of: "'", with: "'\\''") + "'"
            return "claude mcp add --scope user skyfall -- \(quoted) --mcp"
        case .other:
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.withoutEscapingSlashes]
            let path = (try? encoder.encode(executable)).map { String(decoding: $0, as: UTF8.self) } ?? "\"\""
            return """
                {
                  "mcpServers": {
                    "skyfall": { "command": \(path), "args": ["--mcp"] }
                  }
                }
                """
        }
    }
}

struct AgentsSections: View {
    @Binding var agents: AgentSettings
    @ObservedObject var model: AgentsModel
    var executable = Bundle.main.executablePath ?? "Skyfall"

    @State private var setup = AgentSetup.claudeCode
    @State private var copied = false

    var body: some View {
        Section {
            Toggle(isOn: $agents.isOn) {
                SettingsRowLabel(
                    symbol: "terminal.fill", tint: .indigo, title: "Let coding agents use Skyfall",
                    detail: "Claude Code and other tools on this Mac can read the screen and work in apps through Skyfall."
                )
            }
            if agents.isOn { status }
        }
        if agents.isOn, !model.connected.isEmpty {
            Section("Connected now") {
                ForEach(model.connected) { ConnectedAgentRow(agent: $0) }
            }
        }
        Section {
            HStack(spacing: 10) {
                ForEach(AgentSettings.Access.allCases, id: \.self, content: card)
            }
            // Both cards as tall as the taller one.
            .fixedSize(horizontal: false, vertical: true)
            if agents.access == .act {
                Toggle(isOn: $agents.asksForEachApp) {
                    Text("Ask each agent for each app")
                    Text(agents.asksForEachApp
                        ? "Once, until the agent disconnects. Also for apps you always allow for yourself."
                        : "Apps you always allow for yourself are open to agents too.")
                }
            }
            if agents.access == .act {
                Toggle(isOn: $agents.asksSecondOpinion) {
                    Text("Second opinion on each step")
                    Text("The model on this Mac looks at clicks, typing and web addresses the rules let through, and has you asked when it is not sure. It can miss things and never approves anything.")
                }
            }
            Toggle(isOn: $agents.takesPictures) {
                Text("Let agents see pictures of windows")
                Text("Without it they get only text. A picture goes wherever the agent runs, often to a hosted model.")
            }
        } header: {
            Text("What agents may do")
        } footer: {
            SettingsFootnote(
                "An agent can\u{2019}t approve anything. Sending, deleting, buying and giving permissions wait for your click, even if Skyfall never asks you for your own requests. Terminals, System Settings and password apps are off limits.",
                symbol: "lock.shield"
            )
        }
        .disabled(!agents.isOn)
        if agents.isOn { AgentLimitsSection(agents: $agents, connected: model.connected.map(\.client)) }
        Section("Connect an agent") {
            Picker("Agent", selection: $setup) {
                ForEach(AgentSetup.allCases, id: \.self) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            VStack(alignment: .leading, spacing: 8) {
                Text(setup.text(executable: executable))
                    .font(.system(size: 11, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                    .background(RoundedRectangle(cornerRadius: 7).fill(.quaternary.opacity(0.6)))
                HStack {
                    Text(setup.hint).font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc", action: copy)
                        .controlSize(.small)
                }
            }
        }
        .disabled(!agents.isOn)
        if !model.activity.isEmpty {
            Section("Recent") {
                ForEach(model.activity) { AgentActivityRow(activity: $0) }
            }
        }
    }

    private func copy() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(setup.text(executable: executable), forType: .string)
        copied = true
        Task {
            try? await Task.sleep(for: .seconds(2))
            copied = false
        }
    }

    private var status: some View {
        let (color, text): (Color, String) = if model.failed {
            (.red, "Agents can\u{2019}t connect. Turn this off and on again.")
        } else if let working = model.working {
            (.blue, "Working for \(working.client)")
        } else if let presence = model.presence {
            (.green, presence)
        } else {
            (.secondary, "Ready. No agent is connected.")
        }
        return HStack(spacing: 8) {
            Circle().fill(color).frame(width: 8, height: 8).padding(.horizontal, 9)
            Text(text).font(.callout).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }

    private func card(_ access: AgentSettings.Access) -> some View {
        let selected = agents.access == access
        let look = access == .look
        return Button {
            agents.access = access
        } label: {
            VStack(alignment: .leading, spacing: 8) {
                AgentScene(acts: !look)
                    .frame(height: 58)
                VStack(alignment: .leading, spacing: 2) {
                    Text(look ? "Read the screen" : "Read and act").fontWeight(.semibold)
                    Text(look ? "Sees window text and buttons. Clicks nothing."
                        : "Can also click and type, when you allow it.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(RoundedRectangle(cornerRadius: 9).fill(selected ? Color.accentColor.opacity(0.12) : .clear))
            .overlay(
                RoundedRectangle(cornerRadius: 9)
                    .strokeBorder(selected ? Color.accentColor : .secondary.opacity(0.25), lineWidth: selected ? 1.5 : 1)
            )
            .contentShape(RoundedRectangle(cornerRadius: 9))
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }
}

/// A small window an agent reads, or works in.
private struct AgentScene: View {
    let acts: Bool

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "terminal.fill")
                .font(.system(size: 19))
                .foregroundStyle(.indigo)
            Image(systemName: acts ? "arrow.left.arrow.right" : "arrow.left")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 5) {
                Capsule().fill(.quaternary).frame(width: 62, height: 4)
                Capsule().fill(.quaternary).frame(width: 46, height: 4)
                RoundedRectangle(cornerRadius: 4)
                    .fill(acts ? Color.accentColor : Color.secondary.opacity(0.25))
                    .frame(width: 34, height: 12)
                    .overlay(alignment: .bottomTrailing) {
                        if acts {
                            Image(systemName: "cursorarrow").font(.system(size: 12, weight: .semibold))
                                .offset(x: 6, y: 7)
                        }
                    }
            }
            .padding(8)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 6).fill(.background))
            .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(.separator))
        }
        .accessibilityHidden(true)
    }
}

private struct ConnectedAgentRow: View {
    let agent: ConnectedAgent

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "terminal.fill").foregroundStyle(.indigo).frame(width: 16)
            VStack(alignment: .leading, spacing: 1) {
                Text(agent.client).lineLimit(1)
                // Named as a folder: "Claude Code in skyfall" reads like a
                // misspelled Skyfall.
                Text((agent.folder.map { "Folder \u{201C}\($0)\u{201D} \u{00B7} " } ?? "") + agent.use)
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer()
            Text("since \(agent.since.formatted(date: .omitted, time: .shortened))")
                .font(.caption).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }
}

private struct AgentActivityRow: View {
    let activity: AgentActivity

    var body: some View {
        HStack(spacing: 10) {
            switch activity.state {
            case .running: ProgressView().controlSize(.small).frame(width: 16)
            case .done: Image(systemName: "checkmark.circle.fill").foregroundStyle(.green).frame(width: 16)
            case .failed: Image(systemName: "minus.circle.fill").foregroundStyle(.orange).frame(width: 16)
            }
            VStack(alignment: .leading, spacing: 1) {
                Text(activity.what).lineLimit(1)
                Text(activity.client).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(activity.at, style: .time).font(.caption).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(
            activity.state == .running ? "Running" : activity.state == .done ? "Done" : "Not finished"
        )
    }
}
