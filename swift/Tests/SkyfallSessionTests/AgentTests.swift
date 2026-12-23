import Foundation
import Testing
import SkyfallCore
@testable import SkyfallSession

private final class Lines: @unchecked Sendable {
    private let lock = NSLock()
    private var all: [[String: Any]] = []

    func add(_ data: Data) {
        guard let message = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return }
        lock.lock()
        defer { lock.unlock() }
        all.append(message)
    }

    var messages: [[String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        return all
    }

    /// The tool answer to request `id`.
    func answer(_ id: Int) async throws -> (text: String, isError: Bool) {
        for _ in 0..<500 {
            if let result = messages.first(where: { $0["id"] as? Int == id })?["result"] as? [String: Any],
                let content = result["content"] as? [[String: Any]], let text = content.first?["text"] as? String {
                return (text, result["isError"] as? Bool ?? false)
            }
            try await Task.sleep(for: .milliseconds(10))
        }
        throw SkyfallError("no answer to \(id)")
    }
}

/// Short: a socket's path has a limit of about 100 characters.
private func socketURL() -> URL {
    URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("sf-\(UUID().uuidString.prefix(8)).sock")
}

private func makeRelay(_ url: URL) -> (AgentRelay, Lines) {
    let lines = Lines()
    let relay = AgentRelay(url: url) { lines.add($0) }
    relay.receive(#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-03-26","clientInfo":{"name":"test-agent"}}}"#)
    return (relay, lines)
}

private func call(_ id: Int, _ tool: String, _ arguments: String = "{}") -> String {
    #"{"jsonrpc":"2.0","id":\#(id),"method":"tools/call","params":{"name":"\#(tool)","arguments":\#(arguments)}}"#
}

@Suite struct AgentRelayTests {
    @Test("The handshake keeps a version both sides know")
    func handshake() {
        let (relay, lines) = makeRelay(socketURL())
        relay.receive(#"{"jsonrpc":"2.0","id":"a","method":"initialize","params":{"protocolVersion":"1999-01-01"}}"#)
        relay.receive(#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
        relay.receive(#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#)
        let versions = lines.messages.compactMap { ($0["result"] as? [String: Any])?["protocolVersion"] as? String }
        #expect(versions == ["2025-03-26", AgentRelay.versions[0]])
        #expect(lines.messages.count == 3)
        #expect(lines.messages[1]["id"] as? String == "a")
    }

    @Test("There is a tool to read, one to act and one to stop, and none to approve")
    func tools() {
        #expect(AgentRelay.tools.compactMap { $0["name"] as? String } == [
            "look", "click", "click_point", "type", "press", "scroll", "drag", "open", "batch", "screenshot", "stop",
        ])
        #expect(AgentRelay.instructions.contains("batch"))
        #expect(AgentRelay.instructions.contains("screenshot(annotated: true)"))
        #expect(AgentRelay.instructions.contains("click_point"))
    }

    @Test("Bad messages get an error and nothing breaks", arguments: [
        ("{", -32700), ("[]", -32600), ("{\"id\":1}", -32600),
        (#"{"jsonrpc":"2.0","id":1,"method":"resources/list"}"#, -32601),
        (call(1, "approve"), -32602), (call(1, "connect"), -32602), (call(1, "act"), -32602),
        (call(1, "click"), -32602), (call(1, "click_point", #"{"x":0.5}"#), -32602),
        (call(1, "type", #"{"id":"e1"}"#), -32602), (call(1, "press", #"{"keys":""}"#), -32602),
        (call(1, "batch"), -32602),
    ])
    func errors(line: String, code: Int) {
        let (relay, lines) = makeRelay(socketURL())
        relay.receive(line)
        #expect((lines.messages.last?["error"] as? [String: Any])?["code"] as? Int == code)
    }

    @Test("Without the app the agent hears what to do")
    func noApp() async throws {
        let (relay, lines) = makeRelay(socketURL())
        relay.receive(call(1, "look"))
        let answer = try await lines.answer(1)
        #expect(answer.isError)
        #expect(answer.text.contains("Settings"))
    }

    @Test("The app sees an agent from its start to its end, and again after the app was away")
    func presence() async throws {
        let url = socketURL()
        let calls = Calls()
        func makeServer() -> AgentServer {
            AgentServer(url: url) { call in
                calls.add(call, 1)
                if call.tool == .connect { while !Task.isCancelled { try? await Task.sleep(for: .seconds(60)) } }
                calls.add(call, -1)
                return AgentReply("")
            }
        }
        // Started before the app.
        let relay = AgentRelay(url: url, directory: "/tmp/project", retryMs: 20) { _ in }
        relay.receive(#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"clientInfo":{"name":"test-agent"}}}"#)
        let first = makeServer()
        #expect(first.start())
        try await calls.wait { $0.present == 1 }
        #expect(calls.last?.client == "test-agent")
        #expect(calls.last?.folder == "project")
        let session = try #require(calls.last?.session)

        first.stop()
        try await calls.wait { $0.present == 0 }
        let second = makeServer()
        #expect(second.start())
        defer { second.stop() }
        try await calls.wait { $0.present == 1 }
        relay.receive(call(1, "look"))
        try await calls.wait { $0.last?.tool == .look }
        #expect(calls.last?.session == session)

        relay.stopAll()
        try await calls.wait { $0.present == 0 }
        try await Task.sleep(for: .milliseconds(100))
        #expect(calls.present == 0)
    }

    private final class Calls: @unchecked Sendable {
        private let lock = NSLock()
        private var seen: AgentCall?
        private var count = 0

        func add(_ call: AgentCall, _ change: Int) {
            lock.withLock {
                if call.tool == .connect { count += change }
                if change > 0 { seen = call }
            }
        }

        var last: AgentCall? { lock.withLock { seen } }
        var present: Int { lock.withLock { count } }

        func wait(_ condition: (Calls) -> Bool) async throws {
            for _ in 0..<500 {
                if condition(self) { return }
                try await Task.sleep(for: .milliseconds(10))
            }
            throw SkyfallError("timed out")
        }
    }

    @Test("A name to show is short and has nothing hidden in it")
    func names() {
        #expect(AgentCall.shownName(" Claude Code ") == "Claude Code")
        #expect(AgentCall.shownName("a\u{202E}b\nc") == "abc")
        #expect(AgentCall.shownName("") == "A coding agent")
        #expect(AgentCall.shownName(String(repeating: "x", count: 99)).count == 32)
    }
}

@Suite struct AgentTaskTests {
    /// Relay, socket and session together, over the fixture window.
    private final class Setup {
        let harness: LiveHarness
        let server: AgentServer
        let relay: AgentRelay
        let lines: Lines
        let socket: URL
        let model = FakeModel()

        init(_ settings: AgentSettings = AgentSettings(isOn: true), policy: ActingPolicy = .always) throws {
            let url = SkyfallCore.repoRoot().appendingPathComponent("tests/fixtures/skyfall_fixture_tree.txt")
            let harness = LiveHarness(tree: url, elements: try parseTreeFile(url), appName: "Skyfall Fixture", model: model)
            harness.session.setActingPolicy(policy)
            self.harness = harness
            socket = socketURL()
            let driver = harness.driver
            server = AgentServer(url: socket) { await driver.answer($0, settings: settings) }
            try #require(server.start())
            (relay, lines) = makeRelay(socket)
        }

        deinit {
            relay.stopAll()
            server.stop()
        }

        /// The id `look` gives the control called `name`.
        func id(_ name: String) async throws -> String {
            relay.receive(call(looks, "look"))
            defer { looks += 1 }
            let line = try await lines.answer(looks).text.split(separator: "\n").first { $0.contains("\u{201C}\(name)\u{201D}") }
            return try String(#require(line?.split(separator: "[").last?.split(separator: "]").first))
        }

        private var looks = 1000

        func click(_ request: Int, _ name: String) async throws {
            relay.receive(call(request, "click", "{\"id\":\"\(try await id(name))\"}"))
        }

        func wait(for what: @escaping (SessionEvent) -> Bool) async throws {
            try await harness.collector.waitUntil { $0.contains(where: what) }
        }

        /// The person clicks Allow or Confirm.
        func click() {
            harness.driver.reportConfirmingClick(TapEvent(type: .leftMouseDown))
        }
    }

    private static func isPermission(_ event: SessionEvent) -> Bool {
        if case .permissionRequest = event { true } else { false }
    }

    private static func isConfirm(_ event: SessionEvent) -> Bool {
        if case .confirmRequest = event { true } else { false }
    }

    @Test("Off means no answer at all")
    func off() async throws {
        let setup = try Setup(AgentSettings())
        setup.relay.receive(call(1, "look"))
        #expect(try await setup.lines.answer(1).isError)
        setup.relay.receive(call(2, "open", #"{"app":"Safari"}"#))
        #expect(try await setup.lines.answer(2).isError)
        #expect(!setup.harness.postedAnything())
    }

    @Test("An app the person blocked is blocked for agents, whatever else is allowed")
    func blockedApp() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false), policy: .neverAsk)
        setup.harness.driver.liveSettings.blockApp(bundleId: "test.fixture", name: "Skyfall Fixture")
        try await setup.click(1, "Search")
        let answer = try await setup.lines.answer(1)
        #expect(answer.isError)
        #expect(answer.text.contains("never act in Skyfall Fixture"))
        #expect(!setup.harness.postedAnything())
        #expect(!setup.harness.collector.all.contains(where: Self.isPermission))
    }

    @Test("Look lists the controls")
    func look() async throws {
        let setup = try Setup()
        setup.relay.receive(call(1, "look"))
        let answer = try await setup.lines.answer(1)
        #expect(!answer.isError)
        #expect(answer.text.contains("] button \u{201C}Move to Trash\u{201D}"))
    }

    @Test("Look can search")
    func find() async throws {
        let setup = try Setup()
        setup.relay.receive(call(1, "look", #"{"find":"trash"}"#))
        let answer = try await setup.lines.answer(1)
        #expect(answer.text.contains("Move to Trash"))
        setup.relay.receive(call(2, "look", #"{"find":"no such thing"}"#))
        #expect(try await setup.lines.answer(2).text.contains("Nothing in this window"))
    }

    @Test("A step that opens a page is done when the page is there, and not later than the limit", arguments: [
        (fetch: 700.0, limit: 5000.0, atLeast: 700.0), (fetch: 60_000, limit: 600, atLeast: 600),
    ])
    func waitsForThePage(fetch: Double, limit: Double, atLeast: Double) async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.harness.probe.fetchMs = fetch
        setup.harness.driver.pageLoadTimeoutMs = 100
        setup.harness.driver.agentPageLoadTimeoutMs = limit
        let started = LiveClock.nowMs()
        try await setup.click(1, "Search")
        let answer = try await setup.lines.answer(1)
        let took = LiveClock.nowMs() - started
        #expect(!answer.isError, "\(answer.text)")
        #expect(took >= atLeast && took < 4500, "\(took)")
    }

    @Test("The answer says where the agent is now")
    func place() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        try await setup.click(1, "Search")
        #expect(try await setup.lines.answer(1).text.contains("In front now: Skyfall Fixture"))
    }

    @Test("An agent cannot send with Return; its owner can")
    func returnSends() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.harness.driver.targetOverride = TargetInfo(appName: "Messages", pid: 4242)
        setup.harness.driver.frontAppOverride = FrontAppInfo(name: "Messages", bundleId: nil)
        setup.harness.front.set(pid: 4242, name: "Messages")
        _ = try await setup.id("Search")
        setup.relay.receive(call(1, "press", #"{"keys":"return"}"#))
        try await setup.wait(for: Self.isConfirm)
        #expect(!setup.harness.postedAnything())
        setup.relay.receive(call(2, "stop"))
        #expect(try await setup.lines.answer(1).isError)

        setup.harness.driver.submitRequest("press Return")
        try await setup.harness.collector.waitUntil { $0.lastResponse() == .completed }
        #expect(setup.harness.postedAnything())
    }

    @Test("Reading only means reading only")
    func lookOnly() async throws {
        let setup = try Setup(AgentSettings(isOn: true, access: .look))
        try await setup.click(1, "Search")
        #expect(try await setup.lines.answer(1).isError)
        #expect(!setup.harness.postedAnything())
    }

    private static func limited(_ limits: AgentLimits, client: String = "test-agent") -> AgentSettings {
        var settings = AgentSettings(isOn: true, asksForEachApp: false)
        settings.setLimits(limits, for: client)
        return settings
    }

    @Test("One agent can be held to reading, and another is not", arguments: [("test-agent", true), ("other", false)])
    func oneReadsOnly(client: String, isHeld: Bool) async throws {
        let setup = try Setup(Self.limited(AgentLimits(readsOnly: true), client: client))
        setup.harness.enableLive()
        try await setup.click(1, "Search")
        let answer = try await setup.lines.answer(1)
        #expect(answer.isError == isHeld, "\(answer.text)")
        #expect(setup.harness.postedAnything() != isHeld)
    }

    @Test("An agent whose time is over can neither read nor act")
    func timeIsOver() async throws {
        let setup = try Setup(Self.limited(AgentLimits(until: Date().addingTimeInterval(-1))))
        for (index, line) in [call(1, "look"), call(2, "open", #"{"app":"Safari"}"#), call(3, "screenshot")].enumerated() {
            setup.relay.receive(line)
            let answer = try await setup.lines.answer(index + 1)
            #expect(answer.isError && answer.text.contains("has ended"), "\(answer.text)")
        }
        #expect(!setup.harness.postedAnything())
    }

    @Test("A yes that comes after the time is over does nothing")
    func timeEndsDuringQuestion() async throws {
        var settings = Self.limited(AgentLimits(until: Date().addingTimeInterval(1.5)))
        settings.asksForEachApp = true
        let setup = try Setup(settings)
        try await setup.click(1, "Search")
        try await setup.wait(for: Self.isPermission)
        try await Task.sleep(for: .milliseconds(1700))
        setup.click()
        _ = setup.harness.driver.answerPermission(.once)
        let answer = try await setup.lines.answer(1)
        #expect(answer.isError && answer.text.contains("has ended"), "\(answer.text)")
        #expect(!setup.harness.postedAnything())
    }

    @Test("An agent reads and works only in the apps on its list", arguments: [true, false])
    func onlyTheseApps(isListed: Bool) async throws {
        let apps = isListed ? ["com.example.fixture": "Skyfall Fixture"] : ["com.apple.Notes": "Notes"]
        let setup = try Setup(Self.limited(AgentLimits(apps: apps)))
        setup.harness.enableLive()
        setup.harness.driver.appIdentifierProvider = { _ in "com.example.fixture" }
        setup.relay.receive(call(1, "look"))
        let look = try await setup.lines.answer(1)
        #expect(look.isError != isListed, "\(look.text)")
        guard isListed else {
            #expect(look.text.contains("only: Notes"))
            #expect(!look.text.contains("Fixture"))
            // A page opens in the browser, which is not on the list either.
            setup.relay.receive(call(2, "open", #"{"url":"https://example.com"}"#))
            let open = try await setup.lines.answer(2)
            #expect(open.isError && open.text.contains("only: Notes"), "\(open.text)")
            #expect(!open.text.contains("Fixture"))
            #expect(!setup.harness.postedAnything())
            return
        }
        try await setup.click(2, "Search")
        #expect(try await !setup.lines.answer(2).isError)
        // On the list is not approved.
        try await setup.click(3, "Move to Trash")
        try await setup.wait(for: Self.isConfirm)
        setup.harness.driver.globalStop()
        #expect(try await setup.lines.answer(3).isError)
    }

    @Test("A doubt of the model asks the person, who can only answer with a click", arguments: [0.9, nil])
    func doubt(p: Double?) async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.model.doubt = p
        try await setup.click(1, "Search")
        try await setup.wait(for: Self.isConfirm)
        #expect(setup.harness.session.snapshot.confirmDetails?.doubt != nil)
        setup.harness.driver.processDecodedFinal("Yes.", decodeMs: 0, started: 0)
        #expect(!setup.harness.driver.confirmPendingRequest())
        #expect(!setup.harness.postedAnything())
        setup.click()
        #expect(setup.harness.driver.confirmPendingRequest())
        #expect(try await !setup.lines.answer(1).isError)
        #expect(setup.harness.postedAnything())
        // The yes is for this step; it is not asked about again.
        #expect(setup.model.judged.count == 1)
    }

    @Test("Without a doubt, or with the second opinion off, nobody is asked", arguments: [true, false])
    func noDoubt(isOn: Bool) async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false, asksSecondOpinion: isOn))
        setup.harness.enableLive()
        setup.model.doubt = isOn ? 0 : 1
        try await setup.click(1, "Search")
        #expect(try await !setup.lines.answer(1).isError)
        #expect(setup.model.judged.count == (isOn ? 1 : 0))
        #expect(!setup.harness.collector.all.contains(where: Self.isConfirm))
    }

    @Test("The model cannot talk away what the rules ask, and is not asked then")
    func rulesStand() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.model.doubt = 0
        try await setup.click(1, "Move to Trash")
        try await setup.wait(for: Self.isConfirm)
        #expect(setup.model.judged.isEmpty)
        #expect(setup.harness.session.snapshot.confirmDetails?.doubt == nil)
        setup.harness.driver.globalStop()
        #expect(try await setup.lines.answer(1).isError)
    }

    @Test("The person's own request gets no second opinion")
    func ownRequestIsNotJudged() async throws {
        let setup = try Setup()
        setup.harness.enableLive()
        setup.model.doubt = 1
        setup.harness.driver.submitRequest("press Return")
        try await setup.harness.collector.waitUntil { $0.lastResponse() == .completed }
        #expect(setup.model.judged.isEmpty)
    }

    @Test("New limits end the step that waits, other changes do not")
    func newLimits() async throws {
        let setup = try Setup()
        try await setup.click(1, "Search")
        try await setup.wait(for: Self.isPermission)
        setup.harness.driver.stopAgentTask(unlessAllowedBy: Self.limited(AgentLimits(readsOnly: true), client: "other"))
        try await Task.sleep(for: .milliseconds(100))
        #expect(!setup.lines.messages.contains { $0["id"] as? Int == 1 })
        setup.harness.driver.stopAgentTask(unlessAllowedBy: Self.limited(AgentLimits(readsOnly: true)))
        #expect(try await setup.lines.answer(1).isError)
        #expect(!setup.harness.postedAnything())
    }

    @Test("The app is asked for even when the person allows all apps, and a spoken yes does not count")
    func asksForTheApp() async throws {
        let setup = try Setup()
        try await setup.click(1, "Search")
        try await setup.wait(for: Self.isPermission)
        setup.harness.driver.processDecodedFinal("Yes.", decodeMs: 0, started: 0)
        #expect(!setup.harness.driver.answerPermission(.once))
        try await Task.sleep(for: .milliseconds(100))
        #expect(!setup.harness.postedAnything())
        #expect(setup.harness.session.snapshot.requestedBy == "test-agent")

        setup.click()
        #expect(setup.harness.driver.answerPermission(.once))
        let answer = try await setup.lines.answer(1)
        #expect(!answer.isError)
        #expect(answer.text.contains("Search"))
        #expect(setup.harness.log.entries().last?.request == "test-agent: Click \u{201C}Search\u{201D}")
    }

    @Test("A risky step is confirmed even when Skyfall never asks its owner")
    func risky() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false), policy: .neverAsk)
        try await setup.click(1, "Move to Trash")
        try await setup.wait(for: Self.isConfirm)
        setup.harness.driver.processDecodedFinal("Yes, do it.", decodeMs: 0, started: 0)
        #expect(!setup.harness.driver.confirmPendingRequestByVoice())
        #expect(!setup.harness.driver.confirmPendingRequest())
        #expect(!setup.harness.postedAnything())
        setup.harness.driver.globalStop()
        #expect(try await setup.lines.answer(1).isError)
    }

    @Test("The owner's own request is not made stricter")
    func ownRequest() async throws {
        let setup = try Setup(policy: .neverAsk)
        setup.harness.driver.submitRequest("click Move to Trash")
        try await setup.harness.collector.waitUntil { $0.lastResponse() == .completed }
        #expect(setup.harness.postedAnything())
        #expect(setup.harness.session.snapshot.requestedBy == nil)
    }

    @Test("Another request does not start over a running one")
    func busy() async throws {
        let setup = try Setup()
        try await setup.click(1, "Search")
        try await setup.wait(for: Self.isPermission)
        try await setup.click(2, "Add One")
        #expect(try await setup.lines.answer(2).text.contains("busy"))
        setup.relay.receive(call(3, "stop"))
        #expect(try await setup.lines.answer(3).text == "Stopped.")
        #expect(try await setup.lines.answer(1).isError)
    }

    @Test("Hanging up, a cancellation and switching agents off end the task", arguments: 0..<3)
    func endings(way: Int) async throws {
        let setup = try Setup()
        try await setup.click(1, "Search")
        try await setup.wait(for: Self.isPermission)
        switch way {
        case 0: setup.relay.stopAll()
        case 1: setup.relay.receive(#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}"#)
        default: setup.server.stop()
        }
        try await setup.harness.collector.waitUntil { $0.lastResponse() == .cancelled }
        #expect(!setup.harness.postedAnything())
    }

    @Test("An agent cannot stop the owner's own request")
    func stopIsForAgents() async throws {
        let setup = try Setup()
        setup.harness.driver.submitRequest("click Move to Trash")
        try await setup.wait(for: Self.isConfirm)
        setup.relay.receive(call(1, "stop"))
        #expect(try await setup.lines.answer(1).text != "Stopped.")
        #expect(setup.harness.collector.all.lastResponse() == nil)
        setup.harness.driver.globalStop()
    }

    @Test("A terminal is off limits, however it is reached", arguments: [true, false])
    func terminal(opens: Bool) async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        if opens {
            setup.relay.receive(call(1, "open", #"{"app":"Terminal"}"#))
        } else {
            setup.harness.driver.targetOverride = TargetInfo(appName: "Terminal", pid: 4242)
            setup.harness.driver.frontAppOverride = FrontAppInfo(name: "Terminal", bundleId: nil)
            setup.harness.front.set(pid: 4242, name: "Terminal")
            try await setup.click(1, "Search")
        }
        let answer = try await setup.lines.answer(1)
        #expect(answer.isError, "\(answer.text)")
        #expect(answer.text.contains("can\u{2019}t use Terminal"), "\(answer.text)")
        #expect(!setup.harness.postedAnything())
    }

    @Test("A yes for an app holds until the agent disconnects, for that agent only")
    func allowedWhileConnected() async throws {
        let setup = try Setup()
        try await Task.sleep(for: .milliseconds(200))
        try await setup.click(1, "Search")
        try await setup.wait(for: Self.isPermission)
        setup.click()
        #expect(setup.harness.driver.answerPermission(.once))
        #expect(try await !setup.lines.answer(1).isError)
        try await setup.click(2, "Add One")
        #expect(try await !setup.lines.answer(2).isError)
        // Risky steps ask all the same.
        try await setup.click(3, "Move to Trash")
        try await setup.wait(for: Self.isConfirm)
        setup.harness.driver.globalStop()
        #expect(try await setup.lines.answer(3).isError)

        let asked = setup.harness.collector.all.filter(Self.isPermission).count
        #expect(asked == 1)
        let (other, otherLines) = makeRelay(setup.socket)
        defer { other.stopAll() }
        other.receive(call(4, "look"))
        let text = try await otherLines.answer(4).text
        let line = try #require(text.split(separator: "\n").first { $0.contains("Search") })
        let id = try #require(line.split(separator: "[").last?.split(separator: "]").first)
        other.receive(call(5, "click", "{\"id\":\"\(id)\"}"))
        try await setup.harness.collector.waitUntil { $0.filter(Self.isPermission).count == 2 }
        setup.harness.driver.globalStop()
        #expect(try await otherLines.answer(5).isError)
    }

    @Test("An id means one control: when that is gone, another of its name is not clicked")
    func gone() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        let id = try await setup.id("Search")
        #expect(try await setup.id("Search") == id)
        let url = SkyfallCore.repoRoot().appendingPathComponent("tests/fixtures/skyfall_fixture_tree.txt")
        setup.harness.probe.setElements(try parseTreeFile(url).map { element in
            var element = element
            if element.label == "Search" { element.y += 300 }
            return element
        })
        setup.relay.receive(call(1, "click", "{\"id\":\"\(id)\"}"))
        let answer = try await setup.lines.answer(1)
        #expect(answer.isError)
        #expect(answer.text.contains("Look again"), "\(answer.text)")
        #expect(!setup.harness.postedAnything())
    }

    @Test("Calls that make no sense do nothing and say why", arguments: [
        ("click", #"{"id":"e999"}"#, "no control"), ("press", #"{"keys":"return"}"#, "first"),
        ("scroll", #"{"direction":"down"}"#, "first"), ("press", #"{"keys":"cmd+space"}"#, "leaves the app"),
        ("press", #"{"keys":"please"}"#, "Give `keys`"), ("open", "{}", "either"),
        ("open", #"{"app":"Notes","url":"https://example.com"}"#, "either"),
        ("open", #"{"url":"file:///etc/hosts"}"#, "web addresses"), ("open", #"{"app":"No Such App 77"}"#, "no app"),
        ("scroll", #"{"direction":"left"}"#, "direction"), ("screenshot", "{}", "turned off"),
    ])
    func refused(tool: String, arguments: String, says: String) async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.relay.receive(call(1, tool, arguments))
        let answer = try await setup.lines.answer(1)
        #expect(answer.isError)
        #expect(answer.text.contains(says), "\(answer.text)")
        #expect(!setup.harness.postedAnything())
    }

    @Test("Keys and clicks go to the app the agent means, or nowhere")
    func anotherAppInFront() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        let id = try await setup.id("Search")
        setup.harness.driver.targetOverride = TargetInfo(appName: "Notes", pid: 77)
        setup.harness.front.set(pid: 77, name: "Notes")
        for (request, line) in [
            (1, call(1, "click", "{\"id\":\"\(id)\"}")), (2, call(2, "press", #"{"keys":"down"}"#)),
        ] {
            setup.relay.receive(line)
            let answer = try await setup.lines.answer(request)
            #expect(answer.isError && answer.text.contains("not in front"), "\(answer.text)")
        }
        #expect(!setup.harness.postedAnything())
    }

    @Test("Text is typed as given and Return follows when asked for")
    func typing() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.harness.driver.focusedFieldProvider = { FocusedField(role: "AXTextField", label: "Name Field") }
        let id = try await setup.id("Name Field")
        setup.relay.receive(call(1, "type", "{\"id\":\"\(id)\",\"text\":\"  Ann, actually Bob \",\"submit\":true}"))
        let answer = try await setup.lines.answer(1)
        #expect(!answer.isError, "\(answer.text)")
        #expect(answer.text.contains("  Ann, actually Bob "))
        #expect(answer.text.contains("press \u{21A9}"))
    }

    /// The Name Field is at 40,120 and 280 x 24 large.
    @Test("Lines are drawn inside the control, with the button held for each")
    func drawing() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        let id = try await setup.id("Name Field")
        let shown = Shown()
        setup.harness.driver.dragFeedback = { shown.add($0) }
        setup.relay.receive(call(1, "drag", "{\"id\":\"\(id)\",\"lines\":[[[0,0],[0.5,0.5],[1,1]],[[0.25,0.5]]]}"))
        let answer = try await setup.lines.answer(1)
        #expect(!answer.isError && answer.text.contains("draw 2 lines") && answer.text.contains("cannot tell"), "\(answer.text)")
        #expect(setup.harness.poster.events == [
            "move 40,120", "mouseDown 40,120", "drag 180,132", "drag 319,143", "mouseUp 319,143",
            "move 110,132", "mouseDown 110,132", "mouseUp 110,132",
        ])
        // Skyfall's cursor goes along.
        #expect(shown.points.first == CGPoint(x: 40, y: 120))
        #expect(shown.points.contains(CGPoint(x: 319, y: 143)))
        #expect(shown.points.last == CGPoint(x: 110, y: 132))
    }

    @Test("The text field gives the keyboard back before a step, not during it")
    func keyboardFirst() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        let id = try await setup.id("Name Field")
        let driver = setup.harness.driver
        let poster = setup.harness.poster
        let postedBefore = Shown()
        driver.willStartAgentStep = { [weak driver] in
            postedBefore.add(CGPoint(x: poster.events.count, y: 0))
            driver?.keyboardReturns(withinMs: 50)
        }
        setup.relay.receive(call(1, "click", "{\"id\":\"\(id)\"}"))
        #expect(try await !setup.lines.answer(1).isError)
        #expect(postedBefore.points == [.zero])
        #expect(!poster.events.isEmpty)
    }

    private final class Shown: @unchecked Sendable {
        private let lock = NSLock()
        private var all: [CGPoint] = []
        func add(_ point: CGPoint) { lock.withLock { all.append(point) } }
        var points: [CGPoint] { lock.withLock { all } }
    }

    @Test("Switching apps in the middle of a drawing pauses it, and going back draws the rest", arguments: [true, false])
    func drawingLeft(resumes: Bool) async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.driver.agentMouseIdleMs = resumes ? 60_000 : 200
        setup.harness.enableLive()
        let id = try await setup.id("Name Field")
        let front = setup.harness.front
        let home = front.current
        setup.harness.poster.onDrag = { front.set(pid: 777, name: "Safari") }
        setup.relay.receive(call(1, "drag", "{\"id\":\"\(id)\",\"lines\":[[[0,0],[0.5,0.5],[1,1]],[[0.25,0.5]]]}"))
        try await setup.wait { if case .livePaused(let info?) = $0 { info.reason.contains("not in front") } else { false } }
        try await Task.sleep(for: .milliseconds(500))
        let before = setup.harness.poster.events
        #expect(before.filter { $0.hasPrefix("drag") } == ["drag 180,132"], "\(before)")
        #expect(before.last?.hasPrefix("mouseUp") == true, "\(before)")
        #expect(before.filter { $0.hasPrefix("mouseUp") }.count == 1, "\(before)")

        front.set(pid: home.pid, name: home.name)
        if resumes { setup.harness.driver.resumeLiveRequest() }
        #expect(try await !setup.lines.answer(1).isError)
        #expect(setup.harness.poster.events.last == "mouseUp 110,132")
    }

    @Test("A drawing makes way for the person's mouse and goes on when it is left alone")
    func drawingSharesTheMouse() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.harness.driver.agentMouseIdleMs = 300
        let id = try await setup.id("Name Field")
        let tap = setup.harness.tap
        setup.harness.poster.onDrag = { tap.fire(TapEvent(type: .leftMouseDragged, location: CGPoint(x: 900, y: 700))) }
        setup.relay.receive(call(1, "drag", "{\"id\":\"\(id)\",\"lines\":[[[0,0],[0.5,0.5],[1,1]]]}"))
        try await setup.wait { if case .livePaused(let info?) = $0 { info.reason.contains("using the mouse") } else { false } }
        #expect(setup.harness.poster.events.last?.hasPrefix("mouseUp") == true)
        #expect(try await !setup.lines.answer(1).isError)
        #expect(setup.harness.poster.events.suffix(4) == ["mouseDown 40,120", "drag 180,132", "drag 319,143", "mouseUp 319,143"])
    }

    @Test("A step waits for the mouse, takes it at once, and puts the pointer back")
    func borrowsTheMouse() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.harness.driver.mouseHomeProvider = { CGPoint(x: 900, y: 700) }
        let id = try await setup.id("Name Field")
        let tap = setup.harness.tap
        setup.relay.receive(call(1, "drag", "{\"id\":\"\(id)\",\"lines\":[[[0,0],[1,1]]]}"))
        var moves = 0
        for step in 0..<60 {
            tap.fire(TapEvent(type: .mouseMoved, location: CGPoint(x: 600 + step * 5, y: 700)))
            moves += setup.harness.poster.events.count
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(moves == 0, "it took the mouse from the person")
        #expect(try await !setup.lines.answer(1).isError)
        #expect(setup.harness.poster.events == [
            "move 40,120", "mouseDown 40,120", "drag 319,143", "mouseUp 319,143", "move 900,700",
        ])
    }

    @Test("A person who keeps using the mouse is told, and the step goes on later")
    func mouseNeverFree() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.harness.driver.agentMouseWaitMs = 200
        setup.harness.driver.agentMouseIdleMs = 500
        let id = try await setup.id("Name Field")
        let tap = setup.harness.tap
        setup.relay.receive(call(1, "drag", "{\"id\":\"\(id)\",\"lines\":[[[0,0],[1,1]]]}"))
        let using = Task { while !Task.isCancelled { tap.fire(TapEvent(type: .mouseMoved, location: CGPoint(x: 600, y: 700))); try? await Task.sleep(for: .milliseconds(10)) } }
        defer { using.cancel() }
        try await setup.wait { if case .livePaused(let info?) = $0 { info.reason.contains("using the mouse") } else { false } }
        #expect(setup.harness.poster.events.isEmpty)
        using.cancel()
        #expect(try await !setup.lines.answer(1).isError)
        #expect(setup.harness.poster.events.last == "mouseUp 319,143")
    }

    @Test("The pointer stays where the person moved it; a nudge does not stop a drawing", arguments: [true, false])
    func takenBack(nudge: Bool) async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        setup.harness.driver.agentMouseIdleMs = 60_000
        setup.harness.driver.mouseHomeProvider = { CGPoint(x: 900, y: 700) }
        let id = try await setup.id("Name Field")
        let tap = setup.harness.tap
        setup.harness.poster.onDrag = {
            var event = TapEvent(type: .leftMouseDragged, location: CGPoint(x: 200, y: 140))
            event.movedPt = nudge ? 3 : 40
            tap.fire(event)
        }
        setup.relay.receive(call(1, "drag", "{\"id\":\"\(id)\",\"lines\":[[[0,0],[0.5,0.5],[1,1]]]}"))
        if nudge {
            #expect(try await !setup.lines.answer(1).isError)
            #expect(!setup.harness.collector.all.contains { if case .livePaused(.some) = $0 { true } else { false } })
        } else {
            try await setup.wait { if case .livePaused(.some) = $0 { true } else { false } }
            try await Task.sleep(for: .milliseconds(200))
            #expect(setup.harness.poster.events.last?.hasPrefix("mouseUp") == true)
        }
        #expect(setup.harness.poster.events.contains("move 900,700") == nudge)
    }

    @Test("Moving the mouse does not interrupt an agent's step that needs no mouse")
    func movingIsNoTakeover() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        let id = try await setup.id("Search")
        _ = id
        setup.relay.receive(call(1, "press", #"{"keys":"escape"}"#))
        for step in 0..<40 {
            setup.harness.tap.fire(TapEvent(type: .mouseMoved, location: CGPoint(x: step * 40, y: 300)))
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(try await !setup.lines.answer(1).isError)
        #expect(!setup.harness.collector.all.contains { if case .livePaused(.some) = $0 { true } else { false } })
    }

    @Test("Stopping in the middle of a line lets go of the button")
    func drawingStopped() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        let id = try await setup.id("Name Field")
        let driver = setup.harness.driver
        setup.harness.poster.onDrag = { driver.globalStop() }
        setup.relay.receive(call(1, "drag", "{\"id\":\"\(id)\",\"lines\":[[[0,0],[0.5,0.5],[1,1]],[[0,0],[1,1]]]}"))
        #expect(try await setup.lines.answer(1).isError)
        let events = setup.harness.poster.events
        #expect(events.filter { $0.hasPrefix("mouseDown") }.count == 1)
        #expect(events.filter { $0.hasPrefix("mouseUp") }.count == 1)
        #expect(events.last?.hasPrefix("mouseUp") == true, "\(events)")
    }

    @Test("A picture reaches the agent as an image")
    func picture() async throws {
        let url = socketURL()
        let bytes = Data((0..<400_000).map { UInt8(truncatingIfNeeded: $0) })
        let server = AgentServer(url: url) { _ in
            var reply = AgentReply("here")
            reply.picture = bytes
            return reply
        }
        #expect(server.start())
        defer { server.stop() }
        let (relay, lines) = makeRelay(url)
        relay.receive(call(1, "screenshot"))
        #expect(try await lines.answer(1).text == "here")
        let result = lines.messages.first { $0["id"] as? Int == 1 }?["result"] as? [String: Any]
        let image = try #require((result?["content"] as? [[String: Any]])?.last)
        #expect(image["type"] as? String == "image" && image["mimeType"] as? String == "image/jpeg")
        #expect((image["data"] as? String).flatMap { Data(base64Encoded: $0) } == bytes)
    }

    @Test("Nothing is done, or asked, while macOS wants a password or a permission")
    func systemPrompt() async throws {
        let setup = try Setup(AgentSettings(isOn: true, asksForEachApp: false))
        setup.harness.enableLive()
        let id = try await setup.id("Move to Trash")
        setup.harness.driver.systemPromptProvider = { true }
        setup.relay.receive(call(1, "click", "{\"id\":\"\(id)\"}"))
        let answer = try await setup.lines.answer(1)
        #expect(answer.isError && answer.text.contains("macOS is asking"))
        #expect(!setup.harness.collector.all.contains(where: Self.isConfirm))
        setup.relay.receive(call(2, "look"))
        #expect(try await setup.lines.answer(2).text.hasPrefix("macOS is asking"))
    }

    @Test("Apps an agent must not work", arguments: [
        ("System Settings", "com.apple.systempreferences"), ("iTerm2", "com.googlecode.iterm2"),
        ("Passwords", "com.apple.Passwords"), ("1Password", "com.1password.1password"),
        ("Shortcuts", "com.apple.shortcuts"), ("UserNotificationCenter", "com.apple.UserNotificationCenter"), ("Ghostty", "com.mitchellh.ghostty"),
    ])
    func offLimits(name: String, bundleId: String) {
        #expect(isOffLimitsForAgents(name: name, bundleId: bundleId))
        #expect(!isOffLimitsForAgents(name: "Notes", bundleId: "com.apple.Notes"))
    }

    @Test("The socket is the owner's alone, and a file in its place is kept")
    func socketFile() throws {
        let url = socketURL()
        let server = AgentServer(url: url) { _ in AgentReply("") }
        #expect(server.start())
        let mode = try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? Int
        #expect(mode == 0o600)
        server.stop()
        #expect(!FileManager.default.fileExists(atPath: url.path))
        try Data("mine".utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(!AgentServer(url: url) { _ in AgentReply("") }.start())
        #expect(try Data(contentsOf: url) == Data("mine".utf8))
    }

    @Test("Limits are kept by the shown name, and unreadable ones switch agents off")
    func storedLimits() throws {
        let defaults = try #require(UserDefaults(suiteName: NSTemporaryDirectory() + "skyfall.agents.\(UUID())"))
        var settings = AgentSettings(isOn: true)
        let limits = AgentLimits(readsOnly: true, apps: ["com.apple.Notes": "Notes"], until: Date(timeIntervalSince1970: 2_000_000_000))
        settings.setLimits(limits, for: " Claude Code\n")
        settings.save(to: defaults)
        #expect(AgentSettings.load(from: defaults) == settings)
        #expect(AgentSettings.load(from: defaults).limits(for: "Claude Code") == limits)
        #expect(AgentSettings.load(from: defaults).limits(for: "Codex").isEmpty)
        settings.setLimits(AgentLimits(), for: "Claude Code")
        #expect(settings.limits.isEmpty)
        defaults.set("?", forKey: "skyfall.agentLimits")
        #expect(!AgentSettings.load(from: defaults).isOn)
        #expect(!AgentLimits(apps: ["com.apple.Notes": "Notes"]).permits(bundleId: nil))
    }

    @Test("Off until switched on, and an unknown access is the narrow one")
    func stored() throws {
        let defaults = try #require(UserDefaults(suiteName: NSTemporaryDirectory() + "skyfall.agents.\(UUID())"))
        #expect(AgentSettings.load(from: defaults) == AgentSettings(isOn: false, access: .act, asksForEachApp: true, takesPictures: false))
        AgentSettings(isOn: true, access: .look, asksForEachApp: false).save(to: defaults)
        #expect(AgentSettings.load(from: defaults) == AgentSettings(isOn: true, access: .look, asksForEachApp: false))
        defaults.set("everything", forKey: "skyfall.agentAccess")
        #expect(AgentSettings.load(from: defaults).access == .look)
        #expect(AgentSettings.load(from: defaults).asksSecondOpinion)
        AgentSettings(asksSecondOpinion: false).save(to: defaults)
        #expect(!AgentSettings.load(from: defaults).asksSecondOpinion)
    }

    @Test("Batch forwards steps, replace flag, and look_after over the socket")
    func batchForwarding() async throws {
        final class Box: @unchecked Sendable {
            private let lock = NSLock()
            private var value: AgentCall?
            func set(_ call: AgentCall) { lock.lock(); value = call; lock.unlock() }
            func get() -> AgentCall? { lock.lock(); defer { lock.unlock() }; return value }
        }
        let url = socketURL()
        let received = Box()
        let server = AgentServer(url: url) { call in
            if call.tool == .connect {
                while !Task.isCancelled { try? await Task.sleep(for: .seconds(60)) }
                return AgentReply("")
            }
            received.set(call)
            return AgentReply("Completed 2/2 steps")
        }
        #expect(server.start())
        defer { server.stop() }

        let (relay, lines) = makeRelay(url)
        relay.receive(call(1, "batch", #"{"steps":[{"action":"open","app":"Notes"},{"action":"type","id":"e1","text":"hi","replace":true,"submit":true}],"look_after":true,"find_after":"hi"}"#))
        let answer = try await lines.answer(1)
        #expect(!answer.isError)
        #expect(answer.text.contains("Completed 2/2"))
        let forwarded = try #require(received.get())
        #expect(forwarded.tool == .batch)
        #expect(forwarded.lookAfter == true)
        #expect(forwarded.findAfter == "hi")
        #expect(forwarded.steps?.count == 2)
        #expect(forwarded.steps?[0].action == "open")
        #expect(forwarded.steps?[0].app == "Notes")
        #expect(forwarded.steps?[1].action == "type")
        #expect(forwarded.steps?[1].replace == true)
        #expect(forwarded.steps?[1].submit == true)
    }

    @Test("Batch rejects empty, oversized, and unsupported actions before acting")
    func batchValidation() async {
        let session = RealSession(micEnabled: false, modelsRoot: nil)
        let settings = AgentSettings(isOn: true, access: .act, asksForEachApp: false, takesPictures: false, asksSecondOpinion: false)

        var empty = AgentCall(tool: .batch, client: "test")
        empty.steps = []
        let rEmpty = await session.answer(empty, settings: settings)
        #expect(rEmpty.isError)
        #expect(rEmpty.text.contains("1 and 20"))

        var bad = AgentCall(tool: .batch, client: "test")
        bad.steps = [AgentBatchStep(action: "approve")]
        let rBad = await session.answer(bad, settings: settings)
        #expect(rBad.isError)
        #expect(rBad.text.contains("unsupported action"))

        var lookOnly = AgentCall(tool: .batch, client: "test")
        lookOnly.steps = [AgentBatchStep(action: "type", id: "e1", text: "hi")]
        let rReadOnly = await session.answer(lookOnly, settings: AgentSettings(isOn: true, access: .look))
        #expect(rReadOnly.isError)
        #expect(rReadOnly.text.contains("read the screen only"))

        var batchClickPointReadOnly = AgentCall(tool: .batch, client: "test")
        batchClickPointReadOnly.steps = [AgentBatchStep(action: "click_point", x: 0.5, y: 0.5, label: "play")]
        let rCPReadOnly = await session.answer(batchClickPointReadOnly, settings: AgentSettings(isOn: true, access: .look))
        #expect(rCPReadOnly.isError)
        #expect(rCPReadOnly.text.contains("read the screen only"))
    }

    @Test("click_point forwards coordinates and label and ignores booleans")
    func clickPointForwarding() async throws {
        final class Box: @unchecked Sendable {
            private let lock = NSLock()
            private var value: AgentCall?
            func set(_ call: AgentCall) { lock.lock(); value = call; lock.unlock() }
            func get() -> AgentCall? { lock.lock(); defer { lock.unlock() }; return value }
        }
        let url = socketURL()
        let received = Box()
        let server = AgentServer(url: url) { call in
            if call.tool == .connect {
                while !Task.isCancelled { try? await Task.sleep(for: .seconds(60)) }
                return AgentReply("")
            }
            received.set(call)
            return AgentReply("ok")
        }
        #expect(server.start())
        defer { server.stop() }

        let (relay, lines) = makeRelay(url)
        relay.receive(call(1, "click_point", #"{"x":0.25,"y":1,"label":"play icon"}"#))
        let r1 = try await lines.answer(1)
        #expect(!r1.isError)
        let forwarded = try #require(received.get())
        #expect(forwarded.tool == .clickPoint)
        #expect(forwarded.x == 0.25)
        #expect(forwarded.y == 1.0)
        #expect(forwarded.label == "play icon")

        relay.receive(call(2, "click_point", #"{"x":true,"y":0.5}"#))
        _ = try await lines.answer(2)
        #expect(received.get()?.x == nil)
        #expect(received.get()?.y == 0.5)

        relay.receive(call(3, "batch", #"{"steps":[{"action":"click_point","x":0.4,"y":0.6,"label":"thumb"}]}"#))
        let r3 = try await lines.answer(3)
        #expect(!r3.isError)
        let batchCall = try #require(received.get())
        #expect(batchCall.steps?.first?.action == "click_point")
        #expect(batchCall.steps?.first?.x == 0.4)
        #expect(batchCall.steps?.first?.y == 0.6)
        #expect(batchCall.steps?.first?.label == "thumb")
    }

    @Test("screenshot forwards annotated flag over the socket")
    func screenshotAnnotatedForwarding() async throws {
        final class Box: @unchecked Sendable {
            private let lock = NSLock()
            private var value: AgentCall?
            func set(_ call: AgentCall) { lock.lock(); value = call; lock.unlock() }
            func get() -> AgentCall? { lock.lock(); defer { lock.unlock() }; return value }
        }
        let url = socketURL()
        let received = Box()
        let server = AgentServer(url: url) { call in
            if call.tool == .connect {
                while !Task.isCancelled { try? await Task.sleep(for: .seconds(60)) }
                return AgentReply("")
            }
            received.set(call)
            return AgentReply("annotated")
        }
        #expect(server.start())
        defer { server.stop() }

        let (relay, lines) = makeRelay(url)
        relay.receive(call(1, "screenshot", #"{"annotated":true}"#))
        let answer = try await lines.answer(1)
        #expect(!answer.isError)
        let forwarded = try #require(received.get())
        #expect(forwarded.tool == .screenshot)
        #expect(forwarded.annotated == true)
    }

    @Test("click_point rejects invalid coordinates and read-only mode before acting")
    func clickPointValidation() async {
        let session = RealSession(micEnabled: false, modelsRoot: nil)
        let settings = AgentSettings(isOn: true, access: .act, asksForEachApp: false, takesPictures: false, asksSecondOpinion: false)

        let badCoords: [(Double?, Double?)] = [
            (nil, 0.5), (0.5, nil), (-0.1, 0.5), (1.1, 0.5), (0.5, -0.01), (0.5, 1.5),
            (.nan, 0.5), (0.5, .infinity), (-.infinity, 0.5),
        ]
        for (x, y) in badCoords {
            var bad = AgentCall(tool: .clickPoint, client: "test")
            bad.x = x
            bad.y = y
            let reply = await session.answer(bad, settings: settings)
            #expect(reply.isError, "expected error for (\(String(describing: x)), \(String(describing: y)))")
            #expect(reply.text.contains("between 0 and 1"), "\(reply.text)")
        }

        var cp = AgentCall(tool: .clickPoint, client: "test")
        cp.x = 0.5
        cp.y = 0.5
        let readOnlyReply = await session.answer(cp, settings: AgentSettings(isOn: true, access: .look))
        #expect(readOnlyReply.isError)
        #expect(readOnlyReply.text.contains("read the screen only"))

        var limited = AgentSettings(isOn: true, access: .act)
        limited.setLimits(AgentLimits(readsOnly: true), for: "test")
        let limitedReply = await session.answer(cp, settings: limited)
        #expect(limitedReply.isError)
        #expect(limitedReply.text.contains("read the screen only"))
    }
}
