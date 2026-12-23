import Foundation
import Testing
@testable import SkyfallCore

private func makeElement(
    _ label: String, role: String = "AXButton", x: Double = 10, y: Double = 10, enabled: Bool = true
) -> Element {
    Element(id: "?", role: role, label: label, x: x, y: y, width: 40, height: 20, enabled: enabled)
}

private final class SpyRouterModel: Model, @unchecked Sendable {
    var routeResult: RouteDecision
    var decideResult = ModelDecision(index: nil, p: 0.1)
    var generateReply = "No app matched."
    var groundPoint = GroundPoint(y: 250, x: 500, raw: "500 250")
    private(set) var lastSummary: String?
    private(set) var generateCalls = 0
    private(set) var groundCalls = 0
    private(set) var decideCalls = 0

    init(route: Route?, p: Double) {
        self.routeResult = RouteDecision(route: route, p: p)
    }

    var name: String { "spy-router" }
    var loadMs: Double { 0 }
    func ensureReady() throws -> Double { 0 }
    func prepare(_ elements: [ModelElement]) throws -> Double { 0 }
    func decide(_ elements: [ModelElement], task: String, shortlist: Int?) throws -> ModelDecision {
        decideCalls += 1
        return decideResult
    }
    func decideShuffled(_ elements: [ModelElement], task: String, shortlist: Int?) throws -> ModelDecision {
        decideResult
    }
    func ground(image: URL, target: String) throws -> GroundPoint {
        groundCalls += 1
        return groundPoint
    }
    func prepareRouter(appName: String?, summary: String) throws -> Double {
        lastSummary = summary
        return 0
    }
    func route(_ task: String) throws -> RouteDecision { routeResult }
    func generate(_ prompt: String, maxTokens: Int) throws -> String {
        generateCalls += 1
        return generateReply
    }
    func verify(label: String, role: String, task: String) throws -> VerifyResult {
        VerifyResult(text: "no", pYes: 0.1, firstTokenMs: 0, totalMs: 0)
    }
}

private func denseArgs(task: String, noVision: Bool = true, routeThreshold: Double = 0.8) -> ActArgs {
    ActArgs(
        task: task,
        treeFile: nil,
        image: repoRoot().appendingPathComponent("tests/fixtures/bench-ui.png"),
        threshold: 0.8,
        noVision: noVision,
        shortlist: nil,
        model: URL(fileURLWithPath: "/none"),
        litertLib: nil,
        dispatchDir: nil,
        routeThreshold: routeThreshold
    )
}

@Suite struct DenseWindowAndPortugueseTests {
    @Test("Dense 90-element window ranks Portuguese video target into router summary and top candidates")
    func denseWindowRanksDeepTarget() throws {
        var elements = (0..<90).map { index in
            makeElement("Toolbar item \(index)", y: 10 + Double(index) * 5)
        }
        elements[12] = makeElement("Video Feed", role: "AXStaticText")
        elements[70] = makeElement("Thebausffs - Sion Top", role: "AXLink")

        let task = "clica no video do thebausffs"
        let screen = screenCandidates(elements, task: task)
        #expect(screen.top.prefix(3).contains { $0.label == "Thebausffs - Sion Top" })

        let summary = smartRouterSummary(elements, task: task)
        #expect(summary.contains("AXLink \"Thebausffs - Sion Top\""))

        // English "No" dialog button stays rankable on dense windows.
        elements[75] = makeElement("No", role: "AXButton")
        let noScreen = screenCandidates(elements, task: "click No")
        #expect(noScreen.top.first?.label == "No")

        let model = SpyRouterModel(route: .decline, p: 0.95)
        var any: (any Model)? = model
        var timings = Timings()
        _ = try cascadeDecide(
            denseArgs(task: task, noVision: true),
            elements: elements, frontApp: nil, model: &any,
            timings: &timings, totalStarted: DispatchTime.now()
        )
        #expect(model.lastSummary?.contains("Thebausffs - Sion Top") == true)
    }

    @Test("Small windows keep raw order in smartRouterSummary for KV-cache reuse")
    func smallWindowKeepsRawOrder() {
        var elements = (0..<48).map { makeElement("Item \($0)") }
        elements[47] = makeElement("Thebausffs - Sion Top", role: "AXLink")
        let smart = smartRouterSummary(elements, task: "clica no video do thebausffs")
        let raw = routerSummary(elements)
        #expect(smart == raw)
        #expect(smart.hasPrefix("AXButton \"Item 0\""))
    }

    @Test("isQuestionRequest classifies EN and PT questions without catching open/click commands")
    func questionClassification() {
        for question in [
            "there's any thebausffs video?",
            "there\u{2019}s any thebausffs video",
            "there is a login button",
            "is there a search bar",
            "are there unread emails",
            "what's on screen",
            "what is the title",
            "who sent this",
            "where is the download button",
            "when does this end",
            "how do I save",
            "do i have mail",
            "does it support pdf",
            "can you tell me the total",
            "tem algum video do thebausffs?",
            "tem alguma mensagem nova",
            "existe um botao de sair",
            "qual o nome do arquivo",
            "quais opcoes existem",
            "o que aparece na tela",
            "quantos itens tem",
            "quantas abas estao abertas",
            "onde fica configuracoes",
            "quem mandou isso",
            "open FooApp?",
        ] {
            #expect(isQuestionRequest(question), "expected question: \(question)")
        }

        for command in [
            "",
            "   ",
            "open FooApp",
            "open NonExistentApp",
            "click Save",
            "clica no Contato",
            "however click Save",
            "existential app",
            "qualified search",
        ] {
            #expect(!isQuestionRequest(command), "expected command: \(command)")
        }
    }

    @Test("Unresolved .open route redirects EN and PT questions to .answer")
    func openQuestionRedirectsToAnswer() throws {
        let screenText = (0..<12).map {
            makeElement("Video result number \($0) about Sion Top lane gameplay", role: "AXStaticText")
        }

        for task in [
            "there's any thebausffs video?",
            "tem algum video do thebausffs?",
            "open nonexistent video?",
        ] {
            let model = SpyRouterModel(route: .open, p: 0.95)
            model.generateReply = "Yes, there is a Sion Top video."
            var any: (any Model)? = model
            var timings = Timings()
            let decision = try cascadeDecide(
                denseArgs(task: task, noVision: true),
                elements: screenText, frontApp: nil, model: &any,
                timings: &timings, totalStarted: DispatchTime.now()
            )
            #expect(decision.route == Route.answer.rawValue, "task=\(task)")
            guard case .answer(let text)? = decision.actions.first else {
                Issue.record("expected .answer for \(task), got \(decision.actions)")
                continue
            }
            #expect(text == "Yes, there is a Sion Top video.")
        }

        let model = SpyRouterModel(route: .open, p: 0.95)
        model.generateReply = "StillNoSuchAppXYZ"
        var any: (any Model)? = model
        var timings = Timings()
        let openMiss = try cascadeDecide(
            denseArgs(task: "open StillNoSuchAppXYZ", noVision: true),
            elements: screenText, frontApp: nil, model: &any,
            timings: &timings, totalStarted: DispatchTime.now()
        )
        #expect(openMiss.route == Route.open.rawValue)
        guard case .ask(let question)? = openMiss.actions.first else {
            Issue.record("expected .ask for unresolved non-question open, got \(openMiss.actions)")
            return
        }
        #expect(question == unsureQuestion("open StillNoSuchAppXYZ"))
    }

    @Test("Portuguese click verbs and typo button trigger namesVisibleTarget")
    func portugueseClickVerbs() {
        for task in [
            "clica no Contato",
            "clique em Salvar",
            "clicar no menu",
            "aperta Enter",
            "aperte o botão",
            "click on contato buttom",
            "abre o vídeo",
        ] {
            #expect(namesVisibleTarget(task), "expected visible target: \(task)")
        }
        #expect(!namesVisibleTarget("press 7"))
        #expect(!namesVisibleTarget("toca uma música"))
        #expect(!namesVisibleTarget("book me a flight to Rome"))
    }

    @Test("Low-confidence router fallback routes explicit clicks to .click when vision is allowed")
    func lowConfidenceExplicitClickFallsThroughToVision() throws {
        for task in ["clica no Contato", "click on contato buttom"] {
            let model = SpyRouterModel(route: .ask, p: 0.3)
            var any: (any Model)? = model
            var timings = Timings()
            let decision = try cascadeDecide(
                denseArgs(task: task, noVision: false, routeThreshold: 0.8),
                elements: [makeElement("Home"), makeElement("About")],
                frontApp: nil, model: &any,
                timings: &timings, totalStarted: DispatchTime.now()
            )
            #expect(decision.route == Route.click.rawValue, "task=\(task)")
            #expect(decision.stage == .vision, "task=\(task)")
            #expect(decision.needsConfirmation, "low-confidence vision fallback must confirm: \(task)")
            #expect(model.groundCalls >= 1, "task=\(task)")
            guard case .clickPoint? = decision.actions.first else {
                Issue.record("expected .clickPoint for \(task), got \(decision.actions)")
                continue
            }
        }

        let model = SpyRouterModel(route: .ask, p: 0.3)
        var any: (any Model)? = model
        var timings = Timings()
        let blind = try cascadeDecide(
            denseArgs(task: "clica no Contato", noVision: true, routeThreshold: 0.8),
            elements: [makeElement("Home"), makeElement("About")],
            frontApp: nil, model: &any,
            timings: &timings, totalStarted: DispatchTime.now()
        )
        #expect(model.groundCalls == 0)
        guard case .ask? = blind.actions.first else {
            Issue.record("expected .ask when noVision is true, got \(blind.actions)")
            return
        }
    }
}
