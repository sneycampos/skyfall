import Foundation
import Testing

@testable import SkyfallCore

// ---------------------------------------------------------------------------
// The instant action layer: grammar, key combinations, the keymap, the app
// index, the per-command steps, the safety checks, and the router prompt.
// No model is loaded anywhere in this file.
// ---------------------------------------------------------------------------

private func element(_ id: String, role: String, label: String, x: Double = 10, y: Double = 10) -> Element {
    Element(id: id, role: role, label: label, x: x, y: y, width: 40, height: 20, enabled: true)
}

private func repoKeymap() throws -> Keymap {
    let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent() // SkyfallCoreTests
        .deletingLastPathComponent() // Tests
        .deletingLastPathComponent() // swift
        .deletingLastPathComponent() // repo root
    return try Keymap.load(url: root.appendingPathComponent("keymap.json"))
}

private func actArgs(_ task: String) -> ActArgs {
    ActArgs(
        task: task, treeFile: nil, image: nil, threshold: 0.9, noVision: false,
        shortlist: nil,
        model: URL(fileURLWithPath: "/usr/bin/true"),
        litertLib: nil, dispatchDir: nil
    )
}

struct GrammarTests {
    @Test func scrollDownIsInstant() {
        #expect(parseRequest("scroll down") == .single(.scroll(.down, amount: 1)))
        #expect(parseRequest("scroll up") == .single(.scroll(.up, amount: 1)))
        #expect(parseRequest("Scroll down by 3.") == .single(.scroll(.down, amount: 3)))
    }

    @Test func pressRecognizesCombos() {
        #expect(parseRequest("press 7") == .single(.press(KeyCombo(modifiers: [], key: "7"))))
        #expect(parseRequest("hit cmd+shift+]") == .single(.press(KeyCombo(machine: "cmd+shift+]")!)))
    }

    @Test func typeKeepsOriginalCase() {
        #expect(parseRequest("type Hello World") == .single(.type(text: "Hello World")))
    }

    @Test func findStripsOnThisPage() {
        #expect(parseRequest("find pizza on this page") == .single(.find(text: "pizza")))
        #expect(parseRequest("find") == .single(.find(text: "")))
    }

    @Test func browserPhrasesMapToCommands() {
        #expect(parseRequest("zoom in") == .single(.zoomIn))
        #expect(parseRequest("next tab") == .single(.nextTab))
        #expect(parseRequest("go back") == .single(.back))
        #expect(parseRequest("refresh the page") == .single(.reload))
        #expect(parseRequest("undo that") == .single(.undo))
        #expect(parseRequest("actual size") == .single(.actualSize))
        #expect(parseRequest("stop") == .single(.sessionControl(verb: "stop")))
    }

    @Test func compoundSplitsIntoCompleteCommands() {
        #expect(parseRequest("scroll down and reload") == .compound([.scroll(.down, amount: 1), .reload]))
        #expect(parseRequest("scroll down then press cmd+t") == .compound([.scroll(.down, amount: 1), .press(KeyCombo(machine: "cmd+t")!)]))
    }

    @Test func compoundNeedsEveryPartToParse() {
        #expect(parseRequest("scroll down and do the dishes") == nil)
    }

    @Test func openListKeepsTheRemainder() {
        // Name tokens split on " and " / ",": the remainder keeps its words.
        #expect(parseRequest("open calculator and add 2 and 2") == .openList(names: ["calculator", "add 2", "2"]))
        // A voice transcript's punctuation still gets the calculator plan.
        let calculator = try! parseTreeFile(repoRoot().appendingPathComponent("bench/everyday/calculator_tree.txt"))
        #expect(arithmeticInstantPlan("Add 2 and 2.", elements: calculator) != nil)
        #expect(arithmeticInstantPlan("add 2 and 2", elements: calculator) != nil)
    }

    @Test func unrecognizedRequestsParseToNil() {
        #expect(parseRequest("what is on this page?") == nil)
        #expect(parseRequest("") == nil)
    }

    @Test func showMeTheIsNotAnAppOpen() {
        // "show me the X" / "show the X" ask to display something on
        // screen, not to open an app — they must not parse as an open list.
        #expect(parseRequest("show me the apple menu") == nil)
        #expect(parseRequest("show the apple menu") == nil)
        // The indefinite form still opens the implied app ("a map" -> Maps).
        #expect(parseRequest("show me a map") == .openList(names: ["me a map"]))
        #expect(parseRequest("show safari") == .openList(names: ["safari"]))
    }

    @Test func clipboardAndRepeatPhrases() {
        #expect(parseRequest("copy") == .single(.copy))
        #expect(parseRequest("paste that") == .single(.paste))
        #expect(parseRequest("select all") == .single(.selectAll))
        #expect(parseRequest("more") == .single(.repeatLast))
        #expect(parseRequest("scroll down a lot") == .single(.scroll(.down, amount: 5)))
    }

    @Test func pointAndHighlightDoNotClick() {
        #expect(parseRequest("point at Save") == .single(.point(target: "save")))
        #expect(parseRequest("highlight the invoice total") == .single(.highlight(text: "the invoice total")))
    }

    @Test func spokenSitesBecomeURLs() {
        #expect(parseRequest("open github.com") == .single(.openURL(url: "https://github.com", browser: nil)))
        #expect(parseRequest("search for cats on youtube")?.singleURL?.contains("youtube.com") == true)
    }
}

private extension InstantParse {
    var singleURL: String? {
        if case .single(.openURL(let url, _)) = self { return url }
        return nil
    }
}

struct KeyComboTests {
    @Test func machineNotationRoundTrips() {
        let combo = KeyCombo(machine: "cmd+=")!
        #expect(combo.keys == "cmd+=")
        #expect(combo.display == "⌘=")
    }

    @Test func displayGlyphs() {
        #expect(KeyCombo(machine: "cmd+shift+]")!.display == "⌘⇧]")
        #expect(KeyCombo(machine: "enter")!.display == "↩")
        #expect(KeyCombo(machine: "delete")!.display == "⌫")
    }

    @Test func modifiersNormalizeToCanonicalOrder() {
        let combo = KeyCombo(modifiers: ["shift", "command"], key: "t")
        #expect(combo.modifiers == ["command", "shift"])
        #expect(combo.keys == "cmd+shift+t")
    }

    @Test func wordKeysCanonicalize() {
        #expect(KeyCombo(machine: "enter")!.key == "return")
        #expect(KeyCombo(machine: "backspace")!.key == "delete")
        #expect(KeyCombo(machine: "spacebar")!.key == "space")
    }

    @Test func invalidCombos() {
        #expect(KeyCombo(machine: "cmd") == nil)
        #expect(KeyCombo(machine: "foo+t") == nil)
        #expect(KeyCombo(machine: "") == nil)
    }
}

struct KeymapTests {
    @Test func browserBlockMergesOverStar() throws {
        let keymap = try repoKeymap()
        #expect(keymap.combo(bundleId: "com.apple.Safari", command: "find")?.keys == "cmd+f")
        #expect(keymap.combo(bundleId: "com.apple.Safari", command: "reload")?.keys == "cmd+r")
        #expect(keymap.combo(bundleId: "com.apple.TextEdit", command: "reload") == nil)
        #expect(keymap.combo(bundleId: nil, command: "undo")?.keys == "cmd+z")
    }
}

struct AppIndexTests {
    @Test func resolvesFakeBundlesFromScanDirs() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skyfall-appindex-\(UUID().uuidString)")
        let bundle = dir.appendingPathComponent("Fake Calc.app/Contents")
        try FileManager.default.createDirectory(at: bundle, withIntermediateDirectories: true)
        let plist: [String: Any] = [
            "CFBundleIdentifier": "com.fake.calc",
            "CFBundleName": "Fake Calc",
        ]
        try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0)
            .write(to: bundle.appendingPathComponent("Info.plist"))
        defer { try? FileManager.default.removeItem(at: dir) }

        let index = AppIndex(scanDirs: [dir], running: [])
        #expect(index.resolve("fake calc").singleApp?.name == "Fake Calc")
        #expect(index.resolve("fake calc").singleApp?.bundleId == "com.fake.calc")
        #expect(index.resolve("no such app") == .none)
    }

    @Test("An article is no app name, whatever is installed")
    func articlesNameNoApp() {
        let index = AppIndex(scanDirs: [], running: [
            AppRef(bundleId: "com.fake.unarchiver", name: "The Unarchiver", url: nil),
            AppRef(bundleId: "com.fake.anki", name: "Anki", url: nil),
        ])
        for word in ["the", "The", "a", "an", "my"] { #expect(index.resolve(word) == .none) }
        #expect(index.resolve("the unarchiver").singleApp?.name == "The Unarchiver")
        #expect(index.resolve("unarchiver").singleApp?.name == "The Unarchiver")
    }

    @Test("Helpers that run inside other apps are not apps to open")
    func helpersAreNotApps() {
        #expect(AppIndex.isHelper(URL(fileURLWithPath: "/System/Library/Frameworks/AppKit.framework/Versions/C/XPCServices/ThemeWidgetControlViewService.xpc")))
        #expect(AppIndex.isHelper(URL(fileURLWithPath: "/System/Library/ExtensionKit/Extensions/Trackpad.appex")))
        #expect(!AppIndex.isHelper(URL(fileURLWithPath: "/Applications/Safari.app")))
        #expect(!AppIndex.isHelper(nil))
    }
}

struct InstantStepTests {
    @Test func scrollAndPressAreGrammarNative() {
        if case .scroll(let direction, let amount, nil)? = (instantStep(.scroll(.up, amount: 2), elements: [], keymap: nil, frontApp: nil)?.first) {
            #expect(direction == .up && amount == 2)
        } else {
            Issue.record("scroll did not produce a scroll step")
        }
        if case .press(let combo)? = (instantStep(.press(KeyCombo(machine: "7")!), elements: [], keymap: nil, frontApp: nil)?.first) {
            #expect(combo.keys == "7")
        } else {
            Issue.record("press did not produce a press step")
        }
    }

    @Test func keymapCommandsUseTheFrontApp() throws {
        let keymap = try repoKeymap()
        let safari = FrontAppInfo(name: "Safari", bundleId: "com.apple.Safari")
        if case .press(let combo)? = (instantStep(.find(text: "pizza"), elements: [], keymap: keymap, frontApp: safari)?.first) {
            #expect(combo.keys == "cmd+f")
        } else {
            Issue.record("Safari find did not produce a press step")
        }
    }

    @Test func keymapCommandsDeclineWithoutAnEntry() throws {
        let keymap = try repoKeymap()
        let textEdit = FrontAppInfo(name: "TextEdit", bundleId: "com.apple.TextEdit")
        // "find" lives in the "*" block, so every app answers it; "reload" is
        // browser-only and TextEdit has no entry.
        if case .decline(let reason)? = (instantStep(.reload, elements: [], keymap: keymap, frontApp: textEdit)?.first) {
            #expect(reason.contains("TextEdit has nothing to reload."))
        } else {
            Issue.record("TextEdit reload did not decline")
        }
    }

    @Test func typeTargetsTheFirstTextField() {
        let field = element("3", role: "AXTextField", label: "Address")
        if case .type(let text, let into)? = (instantStep(.type(text: "pizza"), elements: [field], keymap: nil, frontApp: nil)?.first) {
            #expect(text == "pizza")
            #expect(into?.id == "3")
        } else {
            Issue.record("type did not produce a type step")
        }
    }

    @Test func sessionControlProducesNoStep() {
        #expect(instantStep(.sessionControl(verb: "stop"), elements: [], keymap: nil, frontApp: nil)?.isEmpty == true)
    }

    @Test func compoundPlanChainsSteps() throws {
        let keymap = try repoKeymap()
        let safari = FrontAppInfo(name: "Safari", bundleId: "com.apple.Safari")
        let plan = instantPlan(actArgs("scroll down and reload"), elements: [], keymap: keymap, frontApp: safari)
        #expect(plan?.continues == false)
        #expect(plan?.steps.count == 2)
        if case .scroll? = plan?.steps.first { } else { Issue.record("first step is not a scroll") }
        if case .press(let combo)? = plan?.steps.last {
            #expect(combo.keys == "cmd+r")
        } else {
            Issue.record("second step is not a press")
        }
    }

    @Test func openListPlanKeepsTheUnresolvedRemainder() {
        let plan = instantPlan(actArgs("open safari and add 2 and 2"), elements: [], keymap: nil, frontApp: nil)
        #expect(plan?.continues == true)
        #expect(plan?.steps.count == 1)
        if case .open(let app)? = plan?.steps.first {
            #expect(app.name == "Safari")
        } else {
            Issue.record("open-list did not produce an open step")
        }
        #expect(plan?.note?.contains("add 2 and 2") == true)
    }

    @Test func quitPlanOpensThenQuits() {
        // A quit naming a background app opens it, then quits.
        let plan = instantPlan(actArgs("quit calculator"), elements: [], keymap: nil, frontApp: nil)
        #expect(plan?.steps.count == 2)
        if case .open? = plan?.steps.first { } else { Issue.record("first step is not an open") }
        if case .press(let combo)? = plan?.steps.last {
            #expect(combo.keys == "cmd+q")
        } else {
            Issue.record("last step is not a press")
        }
        #expect(plan?.confirmation == false)

        // Frontmost: the shortcut alone.
        let safari = FrontAppInfo(name: "Safari", bundleId: "com.apple.Safari")
        let frontmost = instantPlan(actArgs("quit safari"), elements: [], keymap: nil, frontApp: safari)
        #expect(frontmost?.steps.count == 1)
        #expect(frontmost?.confirmation == false)

        // Close window: the shortcut alone, no confirmation.
        let closeWindow = instantPlan(actArgs("close window"), elements: [], keymap: nil, frontApp: safari)
        #expect(closeWindow?.steps.count == 1)
        #expect(closeWindow?.confirmation == false)
    }

    @Test func bundleIdFrontResolvesToTheAppName() throws {
        // `--front com.apple.Safari` must resolve to the app, so a quit
        // naming the frontmost app sees it as frontmost and skips the open.
        var args = actArgs("quit safari")
        args.front = "com.apple.Safari"
        let info = frontAppInfo(args: args, live: nil)
        #expect(info?.name == "Safari")
        let plan = instantPlan(args, elements: [], keymap: nil, frontApp: info)
        #expect(plan?.steps.count == 1)
        #expect(plan?.confirmation == false)
    }

    @Test func deletePageKeepsTheConfirmationCheck() throws {
        // "delete this page" lands on the same ⌘W shortcut as "close window",
        // but the destructive phrasing keeps the first-action check instead of
        // overriding it to false.
        let safari = FrontAppInfo(name: "Safari", bundleId: "com.apple.Safari")
        // "close tab" resolves through the keymap, so the real table is needed.
        let keymap = try repoKeymap()
        let delete = instantPlan(actArgs("delete this page"), elements: [], keymap: keymap, frontApp: safari)
        #expect(delete?.steps.count == 1)
        #expect(delete?.confirmation == nil)
        let closeTab = instantPlan(actArgs("close tab"), elements: [], keymap: keymap, frontApp: safari)
        #expect(closeTab?.confirmation == false)
    }
}

struct SafetyTests {
    @Test func destructiveShortcutsNeedConfirmation() {
        #expect(needsConfirmationPress(combo: KeyCombo(machine: "cmd+q")!, frontAppName: "Safari"))
        #expect(needsConfirmationPress(combo: KeyCombo(machine: "cmd+w")!, frontAppName: "Safari"))
        #expect(needsConfirmationPress(combo: KeyCombo(machine: "cmd+delete")!, frontAppName: "Safari"))
        #expect(needsConfirmationPress(combo: KeyCombo(machine: "cmd+shift+delete")!, frontAppName: "Safari"))
        #expect(!needsConfirmationPress(combo: KeyCombo(machine: "cmd+t")!, frontAppName: "Safari"))
        #expect(needsConfirmationPress(combo: KeyCombo(machine: "cmd+return")!, frontAppName: "Mail"))
        #expect(needsConfirmationPress(combo: KeyCombo(machine: "cmd+return")!, frontAppName: "Microsoft Outlook"))
        #expect(needsConfirmationPress(combo: KeyCombo(machine: "return")!, frontAppName: "Microsoft Teams"))
        #expect(!needsConfirmationPress(combo: KeyCombo(machine: "cmd+return")!, frontAppName: "Safari"))
    }

    @Test func highRiskElements() {
        #expect(isHighRisk(element("1", role: "AXButton", label: "Trash", y: 100)))
        #expect(isHighRisk(element("2", role: "AXMenuBarItem", label: "Status", x: 1200)))
        #expect(isHighRisk(element("3", role: "AXDockItem", label: "Finder", y: 850)))
        #expect(!isHighRisk(element("4", role: "AXButton", label: "Search", y: 100)))
    }

    @Test func visibleTargetsNeedOnlyVision() {
        #expect(namesVisibleTarget("click the photo of the dog"))
        #expect(!namesVisibleTarget("press 7"))
    }

    @Test func shuffleIsDeterministicAndKeepsEveryElement() {
        let elements = (0..<12).map { ModelElement(role: "AXButton", label: "item \($0)") }
        let first = shufflePermutation(elements, seed: 7)
        #expect(first == shufflePermutation(elements, seed: 7))
        #expect(first.sorted() == Array(0..<12))
        #expect(shuffledModelElements(elements, seed: 7).map(\.label) == first.map { elements[$0].label })
    }
}

struct RouterPromptTests {
    @Test func targetValidation() {
        #expect(routeTargetsValid(ROUTE_ORDER.map(\.rawValue)))
        #expect(routeTargetsValid(routerTargets(useLetters: true)))
        #expect(!routeTargetsValid(["Click"]))
        #expect(!routeTargetsValid([]))
    }

    @Test func targetsMapBackToRoutes() {
        #expect(routeFromTarget("c", useLetters: true) == .click)
        #expect(routeFromTarget("open", useLetters: false) == .open)
        #expect(routeFromTarget("zz", useLetters: false) == nil)
    }

    @Test func routePromptsAskForOneLine() {
        #expect(routePrompt(.press, task: "press t", summary: "").contains("press <keys>"))
        #expect(routePrompt(.open, task: "open mail", summary: "").contains("Reply with one name"))
        #expect(routerSummary([element("1", role: "AXButton", label: "Search")]).contains("AXButton \"Search\""))
    }

    @Test func answerSummaryPrioritizesContentAndKeepsRepeatedLabels() {
        let elements = [
            element("0", role: "AXMenuBarItem", label: "File"),
            element("1", role: "AXCell", label: "Alice"),
            element("2", role: "AXStaticText", label: "Paid"),
            element("3", role: "AXCell", label: "Dana"),
            element("4", role: "AXStaticText", label: "Unpaid"),
            element("5", role: "AXCell", label: "Finn"),
            element("6", role: "AXStaticText", label: "Paid"),
        ]
        let summary = answerSummary(elements)
        let paidCount = summary.components(separatedBy: "AXStaticText \"Paid\"").count - 1
        #expect(paidCount == 2)
        let alicePos = summary.range(of: "Alice")!.lowerBound
        let menuPos = summary.range(of: "AXMenuBarItem \"File\"")!.lowerBound
        #expect(alicePos < menuPos)
    }
}