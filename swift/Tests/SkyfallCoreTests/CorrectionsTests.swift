import Foundation
import Testing
@testable import SkyfallCore

@Suite struct CorrectionsTests {
    @Test("Only what the speaker settled on is left", arguments: [
        ("Open Safari, actually open Notes.", "open Notes."),
        ("open safari no open calculator", "open calculator"),
        ("click save no wait click share", "click share"),
        ("Click Share, actually click New Note", "click New Note"),
        ("Click Share, no wait, New Note", "Click New Note"),
        ("Click New Note, sorry, Share", "Click Share"),
        ("Switch to Mail, no, Notes", "Switch to Notes"),
        ("Scroll down, actually scroll up", "scroll up"),
        ("Turn Wi-Fi on, no, off", "Turn Wi-Fi off"),
        ("Open Mail, no, make that Notes", "Open Notes"),
        ("Open Mail, no, Notes, actually Calendar", "Open Calendar"),
        ("Open Mail and click Reply, no, Forward", "Open Mail and click Forward"),
        ("Open Mail, I meant Notes instead", "Open Notes"),
        ("Actually, open Notes", "open Notes"),
        ("Open Safari, actually never mind", "never mind"),
    ])
    func corrected(spoken: String, wanted: String) {
        #expect(withoutCorrectedPart(spoken) == wanted)
    }

    @Test("Ordinary words that look like a correction stay", arguments: [
        "Click No",
        "Click No, thanks",
        "Type hello, actually type goodbye",
        "Reply saying sorry, I can't make it",
        "Tell Sam no, wait for me",
        "Write I mean it",
        "Show windows with no tabs",
        "What does it actually cost?",
        "Search for no country for old men",
        "Create a note called wait, no",
        "Open the page that says no results",
        "Open Safari",
        "no",
        "No.",
        "Wait",
        "",
    ])
    func untouched(spoken: String) {
        #expect(withoutCorrectedPart(spoken) == spoken)
    }

    @Test("What follows an opening no", arguments: [
        ("No, click Print instead", "click Print"),
        ("no click print", "click print"),
        ("No wait, open Notes", "open Notes"),
        ("Actually open Notes", "open Notes"),
        ("No", nil),
        ("No thanks", nil),
        ("Open Notes", nil),
    ] as [(String, String?)])
    func leading(spoken: String, rest: String?) {
        #expect(leadingCorrection(spoken) == rest)
    }

    @Test("A sentence that breaks off at the correction is not finished")
    func unfinished() {
        #expect(endsInCorrection("Open Safari, actually"))
        #expect(endsInCorrection("Open Safari no wait"))
        #expect(!endsInCorrection("Click No"))
        #expect(!endsInCorrection("What does it cost, actually"))
        #expect(!endsInCorrection("Type I'm sorry"))
        #expect(!endsInCorrection("no"))
    }
}

@Suite struct ScreenTextTests {
    private func line(_ text: String, x: Double = 0.1, y: Double = 0.1) -> ScreenLine {
        ScreenLine(text: text, frame: CGRect(x: x, y: y, width: 0.1, height: 0.02))
    }

    @Test("Only a single line that says exactly the target counts")
    func exactAndUnique() {
        let lines = [line("Export"), line("Export as PDF", y: 0.3), line("Cancel", y: 0.5), line("Cancel", y: 0.7)]
        #expect(lineSaying("export", in: lines)?.text == "Export")
        #expect(lineSaying("PDF", in: lines) == nil)
        #expect(lineSaying("cancel", in: lines) == nil)
        #expect(lineSaying("", in: lines) == nil)
    }

    @Test("Slow work is given up on, and nothing new starts until it ends")
    func impatient() {
        let runner = ImpatientRunner()
        #expect(runner.run(limitMs: 1000) { 1 } == 1)
        let gate = DispatchSemaphore(value: 0)
        let ended = DispatchSemaphore(value: 0)
        #expect(runner.run(limitMs: 20) { () -> Int in gate.wait(); ended.signal(); return 2 } == nil)
        #expect(runner.run(limitMs: 1000) { 3 } == nil)
        gate.signal()
        ended.wait()
        Thread.sleep(forTimeInterval: 0.05)
        #expect(runner.run(limitMs: 1000) { 4 } == 4)
    }

    @Test("A line outside the front window does not count")
    func onlyInTheArea() {
        let lines = [line("Export", x: 0.8)]
        #expect(lineSaying("export", in: lines, area: CGRect(x: 0, y: 0, width: 0.5, height: 1)) == nil)
        #expect(lineSaying("export", in: lines, area: CGRect(x: 0.5, y: 0, width: 0.5, height: 1)) != nil)
    }

    @Test("Only leading colour words are dropped, and only when no colour word is on screen")
    func safeLeadingColorFallback() {
        // Safe: leading colour word and no colour word anywhere on screen.
        let searchScreen = [line("Search"), line("Cancel", y: 0.3)]
        #expect(lineSaying("blue Search", in: searchScreen)?.text == "Search")

        // Exact match always wins over stripped fallback.
        let exactScreen = [line("Blue Search"), line("Search", y: 0.3)]
        #expect(lineSaying("blue Search", in: exactScreen)?.text == "Blue Search")

        // Generic UI nouns and size/non-colour descriptors are never dropped.
        #expect(lineSaying("Search icon", in: searchScreen) == nil)
        #expect(lineSaying("copy link", in: [line("Copy")]) == nil)
        #expect(lineSaying("settings icon", in: [line("Settings")]) == nil)
        #expect(lineSaying("apple menu", in: [line("Apple")]) == nil)
        let pizzaScreen = [line("Pizza"), line("Small", y: 0.3), line("Medium", y: 0.5), line("Large", y: 0.7)]
        #expect(lineSaying("large pizza", in: pizzaScreen) == nil)

        // Any colour word on screen disables colour stripping (even for another colour/swatch).
        let shirtScreen = [line("Shirt"), line("Blue", y: 0.3), line("Green", y: 0.5)]
        #expect(lineSaying("red shirt", in: shirtScreen) == nil)
        let themeScreen = [line("Theme"), line("Light", y: 0.3), line("Dark", y: 0.5)]
        #expect(lineSaying("dark theme", in: themeScreen) == nil)
        let iconThemeScreen = [line("Theme"), line("Light", y: 0.3)]
        #expect(lineSaying("dark theme", in: iconThemeScreen) == nil)

        // Non-leading colour words, ambiguous targets, and single-char remainders return nil.
        #expect(lineSaying("Search blue", in: searchScreen) == nil)
        let duplicateSearch = [line("Search"), line("Search", y: 0.4)]
        #expect(lineSaying("blue Search", in: duplicateSearch) == nil)
        #expect(lineSaying("red X", in: [line("X")]) == nil)
    }
}
