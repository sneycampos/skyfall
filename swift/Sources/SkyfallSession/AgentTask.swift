import AppKit
import Foundation
import SkyfallCore

// ---------------------------------------------------------------------------
// AgentTask — one step made by a coding agent
//
// The agent says exactly what to do, so nothing is planned here. The step runs
// like one of a person's request, with stricter rules: every app needs a
// click on Allow, risky steps are confirmed even when the person turned
// confirmations off for themselves, a spoken yes does not count (the agent
// could make the Mac say it), and some apps are off limits.
// ---------------------------------------------------------------------------

public struct AgentSettings: Equatable, Sendable {
    public enum Access: String, CaseIterable, Sendable {
        case look, act
    }

    public var isOn = false
    public var access: Access = .act
    /// Ask each connected agent for each app, whatever the person allowed for
    /// their own requests.
    public var asksForEachApp = true

    /// Agents may get pictures of windows, not only their text.
    public var takesPictures = false

    /// The local model looks at steps the rules let through, and can have the
    /// person asked.
    public var asksSecondOpinion = true

    /// By the name an agent is shown with. Narrower than the rest, never wider.
    public private(set) var limits: [String: AgentLimits] = [:]

    public func limits(for client: String) -> AgentLimits {
        limits[AgentCall.shownName(client)] ?? AgentLimits()
    }

    public mutating func setLimits(_ new: AgentLimits, for client: String) {
        limits[AgentCall.shownName(client)] = new.isEmpty ? nil : new
    }

    private static let limitsKey = "skyfall.agentLimits"
    private static let opinionKey = "skyfall.agentSecondOpinion"
    private static let picturesKey = "skyfall.agentPictures"
    private static let onKey = "skyfall.agents"
    private static let accessKey = "skyfall.agentAccess"
    private static let asksKey = "skyfall.agentsAskForEachApp"

    public init(
        isOn: Bool = false, access: Access = .act, asksForEachApp: Bool = true, takesPictures: Bool = false,
        asksSecondOpinion: Bool = true
    ) {
        self.asksSecondOpinion = asksSecondOpinion
        self.takesPictures = takesPictures
        self.isOn = isOn
        self.access = access
        self.asksForEachApp = asksForEachApp
    }

    public static func load(from defaults: UserDefaults = .standard) -> AgentSettings {
        var settings = AgentSettings(
            isOn: defaults.bool(forKey: onKey),
            // Something unknown must not come out as the wider one.
            access: defaults.string(forKey: accessKey).map { Access(rawValue: $0) ?? .look } ?? .act,
            asksForEachApp: defaults.object(forKey: asksKey) as? Bool ?? true,
            takesPictures: defaults.bool(forKey: picturesKey),
            asksSecondOpinion: defaults.object(forKey: opinionKey) as? Bool ?? true
        )
        if let stored = defaults.object(forKey: limitsKey) {
            if let data = stored as? Data, let limits = try? JSONDecoder().decode([String: AgentLimits].self, from: data) {
                settings.limits = limits
            } else {
                // Limits that cannot be read must not be gone without a word.
                settings.isOn = false
            }
        }
        return settings
    }

    public func save(to defaults: UserDefaults = .standard) {
        defaults.set(isOn, forKey: Self.onKey)
        defaults.set(access.rawValue, forKey: Self.accessKey)
        defaults.set(takesPictures, forKey: Self.picturesKey)
        defaults.set(asksSecondOpinion, forKey: Self.opinionKey)
        defaults.set(asksForEachApp, forKey: Self.asksKey)
        if limits.isEmpty {
            defaults.removeObject(forKey: Self.limitsKey)
        } else if let data = try? JSONEncoder().encode(limits) {
            defaults.set(data, forKey: Self.limitsKey)
        }
    }
}

/// A step for an agent, and what it leads to, for the agent that waits.
final class AgentTask: @unchecked Sendable {
    let client: String
    let asksForEachApp: Bool
    let limits: AgentLimits
    let asksSecondOpinion: Bool
    /// The step in words, for the person.
    let title: String
    let plan: [PlannedAction]
    /// The app and window it is for.
    let target: TargetInfo
    let memory: AgentMemory
    private let lock = NSLock()
    private var said: String?
    private var refused = false
    private var status: String?
    private var shownOnly = false
    private var isStopped = false
    private var waiting: CheckedContinuation<AgentReply, Never>?
    private var early: AgentReply?

    init(
        client: String, asksForEachApp: Bool, limits: AgentLimits, asksSecondOpinion: Bool, title: String, plan: [PlannedAction], target: TargetInfo,
        memory: AgentMemory
    ) {
        self.title = title
        self.plan = plan
        self.target = target
        self.memory = memory
        self.client = client
        self.limits = limits
        self.asksSecondOpinion = asksSecondOpinion
        self.asksForEachApp = asksForEachApp
    }

    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }

    /// The agent no longer waits.
    var stopped: Bool {
        get { withLock { isStopped } }
        set { withLock { isStopped = newValue } }
    }

    func note(_ event: SessionEvent) {
        withLock {
            switch event {
            case .proposedAction(let action):
                refused = action.kind == .decline
                switch action.kind {
                case .answer: said = action.text
                case .decline: said = "Not done: \(action.text ?? "")"
                case .ask: said = "Not done: \(action.question ?? "")"
                default: said = nil
                }
            case .error(let message): status = message
            case .statusText(let text): status = text
            case .shownOnly: shownOnly = true
            default: break
            }
        }
    }

    func reply() async -> AgentReply {
        await withCheckedContinuation { continuation in
            let ready = withLock { () -> AgentReply? in
                if early == nil { waiting = continuation }
                return early
            }
            if let ready { continuation.resume(returning: ready) }
        }
    }

    /// `changed` is false when the last step had no visible effect.
    func end(_ response: ResponseStatus, performed: [String], changed: Bool?) {
        let result = withLock { () -> AgentReply in
            var parts = performed.isEmpty ? [] : ["Done: " + performed.joined(separator: "; ") + "."]
            if !performed.isEmpty, changed == false { parts.append("Nothing on the screen changed.") }
            if !performed.isEmpty, case .drag? = plan.last {
                parts.append(
                    "The mouse moved along the lines. Skyfall cannot tell whether the app drew them: that needs a pen "
                        + "chosen in an open drawing toolbar. A `screenshot` shows it, if pictures are allowed."
                )
            }
            if let said, !said.isEmpty { parts.append(said) }
            if shownOnly { parts.append("Skyfall showed the step to the person and did not do it.") }
            if response == .failed || (response == .cancelled && said == nil) {
                parts.append("Not finished: \(status ?? "stopped").")
            }
            return AgentReply(
                parts.isEmpty ? "Nothing was done." : parts.joined(separator: "\n"), isError: response != .completed || refused
            )
        }
        end(with: result)
    }

    func end(with reply: AgentReply) {
        let continuation = withLock { () -> CheckedContinuation<AgentReply, Never>? in
            guard early == nil else { return nil }
            early = reply
            defer { waiting = nil }
            return waiting
        }
        continuation?.resume(returning: reply)
    }
}

/// What an agent hears when its call cannot be done.
private struct Refusal: Error {
    var text: String
    init(_ text: String) { self.text = text }
}

private let promptNotice = """
    macOS is asking the person for a password or a permission. Only they can answer it: wait until they have, then \
    try again.
    """

extension RealSession {
    /// Answer one call of a coding agent.
    public func answer(_ call: AgentCall, settings: AgentSettings) async -> AgentReply {
        guard settings.isOn else { return AgentReply("Coding agents are turned off in Skyfall.", isError: true) }
        let memory = agentMemories.memory(of: call.session)
        let limits = settings.limits(for: call.client)
        if limits.hasEnded(), call.tool != .connect, call.tool != .stop {
            return AgentReply(AgentLimits.endedMessage, isError: true)
        }
        switch call.tool {
        case .connect:
            // Open as long as the agent is there; hanging up cancels this.
            memory.connected = true
            while !Task.isCancelled { try? await Task.sleep(for: .seconds(3600)) }
            agentMemories.forget(call.session, memory)
            return AgentReply("")
        case .stop:
            return AgentReply(stopAgentTask() ? "Stopped." : "Nothing was running for a coding agent.")
        case .look:
            return await look(at: call.app, find: call.find, memory: memory, limits: limits)
        case .screenshot:
            guard settings.takesPictures else {
                return AgentReply(
                    "Pictures are turned off. The person can turn them on in Skyfall, Settings \u{203A} Agents.", isError: true
                )
            }
            return await picture(of: call.app, annotated: call.annotated ?? false, memory: memory, limits: limits)
        case .batch:
            return await runBatch(call, settings: settings, memory: memory, limits: limits)
        case .click, .clickPoint, .type, .press, .scroll, .drag, .open:
            guard settings.access == .act, !limits.readsOnly else {
                return AgentReply(
                    "The person lets \(limits.readsOnly ? "this agent" : "coding agents") read the screen only (Skyfall, Settings \u{203A} Agents).", isError: true
                )
            }
            guard !isSystemPromptShowing() else { return AgentReply(promptNotice, isError: true) }
            let agent: AgentTask
            do {
                agent = try await step(for: call, settings: settings, memory: memory)
            } catch {
                return AgentReply((error as? Refusal)?.text ?? "\(error)", isError: true)
            }
            var reply = await run(agent)
            reply.what = agent.title
            if !reply.isError { memory.note(agent.title) }
            return reply
        }
    }

    private func run(_ agent: AgentTask) async -> AgentReply {
        await withTaskCancellationHandler {
            if !submit(agent) {
                agent.end(with: AgentReply(
                    "Skyfall is busy with another request. Try again when it has finished.", isError: true
                ))
            }
            if agent.stopped { stopAgentTask(agent) }
            var reply = await agent.reply()
            // Saves the agent a look only to learn where it is.
            let target = await agentTarget()
            if let place = placeInFront(target, limits: agent.limits) {
                reply.text += "\n" + place
                agent.memory.place = .init(pid: target.pid, app: target.appName)
            }
            if !reply.isError, let browser = browserBehind(target, after: agent.plan.first) {
                reply.text += "\nThe page is in \(browser.name), which is not in front: `open` \(browser.name) before you go on."
                // A key meant for the page must not go to the other app.
                agent.memory.place = .init(pid: browser.pid, app: browser.name)
            }
            return reply
        } onCancel: {
            agent.stopped = true
            stopAgentTask(agent)
        }
    }

    private static let allowedBatchActions: Set<String> = ["open", "click", "click_point", "type", "press", "scroll", "look"]

    private func runBatch(
        _ call: AgentCall, settings: AgentSettings, memory: AgentMemory, limits: AgentLimits
    ) async -> AgentReply {
        guard let steps = call.steps, !steps.isEmpty, steps.count <= 20 else {
            return AgentReply("Give between 1 and 20 steps in `steps`.", isError: true)
        }
        for (idx, item) in steps.enumerated() {
            guard Self.allowedBatchActions.contains(item.action) else {
                return AgentReply(
                    "Step \(idx + 1) has unsupported action \u{201C}\(item.action)\u{201D}. Allowed: open, click, click_point, type, press, scroll, look.",
                    isError: true
                )
            }
        }
        let hasActionStep = steps.contains { $0.action != "look" }
        if hasActionStep {
            guard settings.access == .act, !limits.readsOnly else {
                return AgentReply(
                    "The person lets \(limits.readsOnly ? "this agent" : "coding agents") read the screen only (Skyfall, Settings \u{203A} Agents).",
                    isError: true
                )
            }
        }

        var completed: [String] = []
        var lastLookText: String?
        for (idx, item) in steps.enumerated() {
            if Task.isCancelled {
                let prefix = completed.isEmpty ? "" : "Completed \(completed.count)/\(steps.count) steps:\n" + completed.joined(separator: "\n") + "\n"
                return AgentReply(prefix + "Stopped at step \(idx + 1)/\(steps.count).", isError: true)
            }
            if item.action == "look" {
                let lookReply = await look(at: item.app, find: item.find, memory: memory, limits: limits)
                if lookReply.isError {
                    let prefix = completed.isEmpty ? "" : "Completed \(completed.count)/\(steps.count) steps:\n" + completed.joined(separator: "\n") + "\n"
                    return AgentReply(prefix + "Step \(idx + 1)/\(steps.count) (look) failed: \(lookReply.text)", isError: true)
                }
                completed.append("\(idx + 1). Look" + (item.app.map { " at \($0)" } ?? ""))
                lastLookText = lookReply.text
                continue
            }
            guard !isSystemPromptShowing() else {
                let prefix = completed.isEmpty ? "" : "Completed \(completed.count)/\(steps.count) steps:\n" + completed.joined(separator: "\n") + "\n"
                return AgentReply(prefix + "Step \(idx + 1)/\(steps.count) (\(item.action)) paused: \(promptNotice)", isError: true)
            }
            guard let tool = AgentCall.Tool(rawValue: item.action) else {
                return AgentReply("Step \(idx + 1) has invalid action \u{201C}\(item.action)\u{201D}.", isError: true)
            }
            var subcall = AgentCall(
                tool: tool, client: call.client, app: item.app, find: item.find,
                session: call.session, folder: call.folder
            )
            subcall.url = item.url
            subcall.id = item.id
            subcall.x = item.x
            subcall.y = item.y
            subcall.label = item.label
            subcall.text = item.text
            subcall.submit = item.submit
            subcall.replace = item.replace
            subcall.keys = item.keys
            subcall.direction = item.direction
            subcall.amount = item.amount

            let agent: AgentTask
            do {
                agent = try await step(for: subcall, settings: settings, memory: memory)
            } catch {
                let reason = (error as? Refusal)?.text ?? "\(error)"
                let prefix = completed.isEmpty ? "" : "Completed \(completed.count)/\(steps.count) steps:\n" + completed.joined(separator: "\n") + "\n"
                return AgentReply(prefix + "Step \(idx + 1)/\(steps.count) (\(item.action)) failed: \(reason)", isError: true)
            }
            let reply = await run(agent)
            if reply.isError {
                let prefix = completed.isEmpty ? "" : "Completed \(completed.count)/\(steps.count) steps:\n" + completed.joined(separator: "\n") + "\n"
                return AgentReply(prefix + "Step \(idx + 1)/\(steps.count) (\(agent.title)) failed: \(reply.text)", isError: true)
            }
            memory.note(agent.title)
            completed.append("\(idx + 1). \(agent.title)")
            lastLookText = nil
        }

        var parts = ["Completed \(steps.count)/\(steps.count) steps:\n" + completed.joined(separator: "\n")]
        if call.lookAfter == true {
            let lookReply = await look(at: nil, find: call.findAfter, memory: memory, limits: limits)
            parts.append(lookReply.text)
        } else if let lastLookText {
            parts.append(lastLookText)
        } else if let place = placeInFront(await agentTarget(), limits: limits) {
            parts.append(place)
        }
        var finalReply = AgentReply(parts.joined(separator: "\n\n"), isError: false)
        finalReply.what = "Ran \(steps.count) steps"
        return finalReply
    }

    /// What a call asks for, as steps on controls the agent was shown.
    private func step(for call: AgentCall, settings: AgentSettings, memory: AgentMemory) async throws -> AgentTask {
        let front = await agentTarget()
        let limits = settings.limits(for: call.client)
        func inFront(_ place: AgentMemory.Place) throws {
            guard place.pid == front.pid else {
                throw Refusal("\(place.app) is not in front, \(limits.permits(bundleId: bundleIdentifier(pid: front.pid)) ? front.appName : "another app") is. Use `open` to go to \(place.app).")
            }
        }
        func control() throws -> Element? {
            guard let id = call.id?.trimmingCharacters(in: CharacterSet(charactersIn: "[] ")), !id.isEmpty
            else { return nil }
            guard let control = memory.control(id) else {
                throw Refusal("There is no control \(id.prefix(20)). Call `look` for the ids.")
            }
            try inFront(control.place)
            return control.element
        }
        /// A key or a scroll goes to the app in front, whichever that is.
        func inKnownApp() throws {
            guard let place = memory.place else {
                throw Refusal("Call `look` or `open` first, so that it is clear which app this is for.")
            }
            try inFront(place)
        }

        let title: String
        let plan: [PlannedAction]
        switch call.tool {
        case .click:
            guard let element = try control() else { throw Refusal("Give the `id` of a control.") }
            guard element.enabled else {
                throw Refusal("\u{201C}\(element.label)\u{201D} is unavailable. Look again if that may have changed.")
            }
            title = (element.menu == nil ? "Click" : "Choose") + " \u{201C}\(element.shownName)\u{201D}"
            plan = [.click(element: element, x: element.center.x, y: element.center.y)]
        case .clickPoint:
            guard let x = call.x, let y = call.y,
                x.isFinite, y.isFinite, (0.0...1.0).contains(x), (0.0...1.0).contains(y)
            else {
                throw Refusal("Give normalized `x` and `y` coordinates between 0 and 1.")
            }
            try inKnownApp()
            guard let frame = (targetOverride == nil ? workingWindowFrame(pid: front.pid) : nil),
                frame.width > 0, frame.height > 0
            else {
                throw Refusal("Could not determine the front window frame for `click_point`.")
            }
            let globalX = frame.minX + x * frame.width
            let globalY = frame.minY + y * frame.height
            let cleanLabel = call.label.flatMap(AgentCall.shown) ?? "point"
            title = "Click \(cleanLabel)"
            plan = [.clickPoint(x: globalX, y: globalY, target: cleanLabel)]
        case .type:
            guard let element = try control() else { throw Refusal("Give the `id` of a field.") }
            guard let text = call.text, !text.isEmpty, text.count <= 5000 else {
                throw Refusal("Give a `text` of up to 5000 characters.")
            }
            guard let text = agentText(text) else {
                throw Refusal("The text has control characters in it. Use `press` for keys.")
            }
            let submits = call.submit == true
            let replaces = call.replace == true && element.role != "AXPopUpButton"
            let isSecret = element.role == SECURE_TEXT_ROLE
            let shown = isSecret ? "a password" : "\u{201C}\(text.prefix(60))\(text.count > 60 ? "\u{2026}" : "")\u{201D}"
            title = "Type \(shown) in \u{201C}\(element.label)\u{201D}" + (submits ? " and press Return" : "")
            let prefix: [PlannedAction] = replaces
                ? [.click(element: element, x: element.center.x, y: element.center.y), .press(KeyCombo(modifiers: ["cmd"], key: "a"))]
                : []
            plan = prefix + [.type(text: text, into: element)]
                + (submits ? [.press(KeyCombo(modifiers: [], key: "return"))] : [])
        case .press:
            guard let combo = call.keys.flatMap(agentKeys) else {
                throw Refusal("Give `keys` such as \"return\", \"escape\", \"down\" or \"cmd+shift+t\".")
            }
            if let refusal = agentKeyRefusal(combo) { throw Refusal(refusal) }
            try inKnownApp()
            title = "Press \(combo.display)"
            plan = [.press(combo)]
        case .scroll:
            guard let direction = call.direction.flatMap({ Direction(rawValue: $0.lowercased()) }) else {
                throw Refusal("Give a `direction`: \"up\" or \"down\".")
            }
            let element = try control()
            if element == nil { try inKnownApp() }
            title = "Scroll \(direction.rawValue)"
            plan = [.scroll(direction: direction, amount: min(max(call.amount ?? 1, 1), 20), at: element)]
        case .drag:
            guard let element = try control() else { throw Refusal("Give the `id` of a control.") }
            guard let lines = call.lines.flatMap(agentLines) else {
                throw Refusal("Give `lines`: up to 200 lists of points, each [x, y] with numbers from 0 to 1, 4000 points in all.")
            }
            title = "Draw \(lines.count) line\(lines.count == 1 ? "" : "s")"
            plan = [.drag(lines: lines, on: element)]
        case .open:
            (title, plan) = try opening(call)
        case .look, .batch, .screenshot, .stop, .connect:
            throw Refusal("Nothing to do.")
        }
        return AgentTask(
            client: AgentCall.shownName(call.client), asksForEachApp: settings.asksForEachApp, limits: limits,
            asksSecondOpinion: settings.asksSecondOpinion, title: title, plan: plan, target: front, memory: memory
        )
    }

    private func opening(_ call: AgentCall) throws -> (String, [PlannedAction]) {
        func given(_ text: String?) -> String? {
            text.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.flatMap { $0.isEmpty ? nil : $0 }
        }
        switch (given(call.app), given(call.url)) {
        case (let name?, nil):
            let app: AppRef
            switch AppIndex.shared.resolve(name) {
            case .found(let found):
                app = found
            case .ambiguous(let several):
                throw Refusal("Several apps are called that: \(several.map(\.name).joined(separator: ", ")). Give the full name.")
            case .none:
                guard let running = Self.runningApp(named: name), let bundleId = running.bundleIdentifier else {
                    throw Refusal("There is no app called \u{201C}\(name.prefix(60))\u{201D} on this Mac.")
                }
                app = AppRef(bundleId: bundleId, name: running.localizedName ?? name, url: running.bundleURL?.absoluteString)
            }
            return ("Open \(app.name)", [.open(app: app)])
        case (nil, let address?):
            guard let url = validateHTTPURL(address) else {
                throw Refusal("Only web addresses (http and https) can be opened.")
            }
            return ("Open \(url)", [.openURL(url: url, browser: nil)])
        default:
            throw Refusal("Give either `app` or `url`.")
        }
    }

    /// The app and window in front, as far as an agent may know them.
    private func placeInFront(_ target: TargetInfo, limits: AgentLimits) -> String? {
        let bundleId = NSRunningApplication(processIdentifier: target.pid)?.bundleIdentifier
        guard target.pid > 0, !keepsSecrets(name: target.appName, bundleId: bundleId) else { return nil }
        guard limits.permits(bundleId: bundleIdentifier(pid: target.pid)) else {
            return "In front now: an app this agent may not use."
        }
        return "In front now: \(target.appName)" + (target.location.map { ", window \u{201C}\($0)\u{201D}" } ?? "") + "."
    }

    /// The app to read: the one called `name`, or the one in front.
    private func readable(_ name: String?, front: TargetInfo, limits: AgentLimits) throws -> TargetInfo {
        var target = front
        if let name, !name.trimmingCharacters(in: .whitespaces).isEmpty {
            guard let app = Self.runningApp(named: name) else {
                throw Refusal("No app called \u{201C}\(name.prefix(60))\u{201D} is running.")
            }
            target = TargetInfo(
                appName: app.localizedName ?? name, pid: app.processIdentifier,
                location: TargetReader.windowTitle(pid: app.processIdentifier)
            )
        }
        let bundleId = NSRunningApplication(processIdentifier: target.pid)?.bundleIdentifier
        guard !SystemPrompts.owns(bundleId: bundleId, name: target.appName) else { throw Refusal(promptNotice) }
        guard !keepsSecrets(name: target.appName, bundleId: bundleId) else {
            throw Refusal("\(target.appName) holds passwords. Skyfall does not read it for agents.")
        }
        guard limits.permits(bundleId: bundleIdentifier(pid: target.pid)) else { throw Refusal(limits.appRefusal) }
        return target
    }

    private func picture(
        of name: String?, annotated: Bool, memory: AgentMemory, limits: AgentLimits
    ) async -> AgentReply {
        let target: TargetInfo
        do {
            target = try readable(name, front: await agentTarget(), limits: limits)
        } catch {
            return AgentReply((error as? Refusal)?.text ?? "\(error)", isError: true)
        }
        guard CGPreflightScreenCaptureAccess() else {
            return AgentReply("Skyfall has no Screen Recording permission. The person can give it in System Settings.", isError: true)
        }
        guard let picture = await windowPicture(pid: target.pid) else {
            return AgentReply("\(target.appName) shows no window.", isError: true)
        }
        guard annotated else {
            var reply = AgentReply("The front window of \(target.appName).")
            reply.picture = picture
            return reply
        }
        guard let screen = await readWindow(target),
            let frame = (targetOverride == nil ? workingWindowFrame(pid: target.pid) : nil),
            frame.width > 0, frame.height > 0
        else {
            var reply = AgentReply("The front window of \(target.appName) (control annotation unavailable for this window).")
            reply.picture = picture
            return reply
        }
        let place = AgentMemory.Place(pid: target.pid, app: target.appName)
        memory.place = place
        memory.beginLook()
        let markedElements = markableElements(from: screen.reading).map { element -> Element in
            var copy = element
            copy.id = memory.id(of: element, in: place)
            return copy
        }
        guard let result = annotateWindowJPEG(picture, elements: markedElements, windowFrame: frame) else {
            var reply = AgentReply("The front window of \(target.appName) (could not annotate controls).")
            reply.picture = picture
            return reply
        }
        var reply = AgentReply(
            "The front window of \(target.appName) (annotated with \(result.markedCount) control id"
                + "\(result.markedCount == 1 ? "" : "s")). Use `click`, `type`, or `batch` with those ids, "
                + "or `click_point` for unmarked visuals."
        )
        reply.picture = result.data
        return reply
    }

    private func look(at name: String?, find: String?, memory: AgentMemory, limits: AgentLimits) async -> AgentReply {
        let front = await agentTarget()
        let target: TargetInfo
        do {
            target = try readable(name, front: front, limits: limits)
        } catch {
            return AgentReply((error as? Refusal)?.text ?? "\(error)", isError: true)
        }
        guard let screen = await readWindow(target) else {
            return AgentReply("Skyfall could not read \(target.appName).", isError: true)
        }
        // The title of a page that arrived in the meantime.
        let window = targetOverride == nil ? TargetReader.windowTitle(pid: target.pid) : target.location
        let place = AgentMemory.Place(pid: target.pid, app: target.appName)
        memory.place = place
        memory.beginLook()
        memory.note("Read \(target.appName)")
        var notes = isSystemPromptShowing() ? [promptNotice] : []
        if target.pid != front.pid { notes.append("Not in front: `open` \(target.appName) before you work in it.") }
        let searches = find?.contains { !$0.isWhitespace } == true
        return AgentReply(agentListing(
            app: target.appName, window: window, reading: screen.reading, find: find, isLoading: screen.isLoading,
            notes: notes, menuCommands: searches ? agentMenuCommands(pid: target.pid) : [],
            frame: targetOverride == nil ? workingWindowFrame(pid: target.pid) : nil,
            id: { memory.id(of: $0, in: place) }
        ))
    }

    private static func runningApp(named name: String) -> NSRunningApplication? {
        let wanted = name.trimmingCharacters(in: .whitespaces).lowercased()
        let apps = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
        return apps.first { $0.localizedName?.lowercased() == wanted }
            ?? apps.first { $0.localizedName?.lowercased().hasPrefix(wanted) == true }
    }
}
