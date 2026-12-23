import Foundation

// ---------------------------------------------------------------------------
// Safety: the second check and the confirmation extension
//
// - Consistency: the element decision runs twice - once on the tree in
//   document order, once on a deterministic shuffle of the same elements.
//   Both must agree on the element (and clear the threshold), or the
//   decision is order-sensitive and the cascade asks instead.
// - Grounding: a high-risk target (menu extra, dock item, trash, destructive
//   label) must be named by the request, or the cascade asks instead.
// - Confirmation extends to keystrokes: destructive shortcuts (cmd+q, cmd+w,
//   cmd+delete, force quit) and send-like ones (cmd+return in Mail/Messages).
// ---------------------------------------------------------------------------

/// The screen of the tree files, whose Dock and menu extras are told by their
/// place.
let REFERENCE_DISPLAY = DisplayGeometry(id: 0, x: 0, y: 0, width: 1440, height: 900, captureIndex: 1)
/// How far the Dock reaches up from the bottom edge, and the menu extras left
/// from the right edge.
private let dockHeight: Double = 100
private let menuExtrasWidth: Double = 290

private func isInDock(y: Double, on display: DisplayGeometry) -> Bool {
    y >= display.y + display.height - dockHeight
}

private func isInMenuExtras(x: Double, on display: DisplayGeometry) -> Bool {
    x >= display.x + display.width - menuExtrasWidth
}

/// True when a point found by looking at the screen is on the Dock or a menu
/// extra of the display it is on.
func isDockOrMenuExtra(x: Double, y: Double, displays: [DisplayGeometry]) -> Bool {
    let display = displays.first { $0.contains(x: x, y: y) } ?? REFERENCE_DISPLAY
    return isInDock(y: y, on: display) || (isInMenuExtras(x: x, on: display) && y < display.y + 40)
}

/// Deterministic Fisher-Yates permutation (splitmix-style LCG):
/// `permutation[i]` is the original index of the element at position `i`.
public func shufflePermutation(_ elements: [ModelElement], seed: UInt64? = nil) -> [Int] {
    var permutation = Array(0..<elements.count)
    guard permutation.count > 1 else { return permutation }
    var state = seed ?? shuffleSeed(elements)
    func next() -> UInt64 {
        state = state &+ 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    for index in stride(from: permutation.count - 1, through: 1, by: -1) {
        let j = Int(next() % UInt64(index + 1))
        permutation.swapAt(index, j)
    }
    return permutation
}

/// The elements in the deterministic shuffle order.
public func shuffledModelElements(_ elements: [ModelElement], seed: UInt64? = nil) -> [ModelElement] {
    shufflePermutation(elements, seed: seed).map { elements[$0] }
}

/// FNV-1a over the elements' roles and labels: the shuffle seed.
public func shuffleSeed(_ elements: [ModelElement]) -> UInt64 {
    var hash: UInt64 = 0xCBF29CE484222325
    for element in elements {
        for byte in element.role.utf8 { hash = (hash ^ UInt64(byte)) &* 0x100000001B3 }
        hash = (hash ^ 0x1F) &* 0x100000001B3
        for byte in element.label.utf8 { hash = (hash ^ UInt64(byte)) &* 0x100000001B3 }
        hash = (hash ^ 0x1F) &* 0x100000001B3
    }
    return hash
}

/// Words that make an element high-risk regardless of the request.
public func isHighRisk(_ element: Element) -> Bool {
    if element.role == "AXDockItem" { return true }
    // A live tree is the front app's window and its own menus: whatever is
    // low on a large screen there is an ordinary control, not the Dock.
    if element.ref == nil {
        if element.role == "AXMenuBarItem", isInMenuExtras(x: element.x, on: REFERENCE_DISPLAY) { return true }
        if isInDock(y: element.y, on: REFERENCE_DISPLAY) { return true }
    }
    let label = element.label
    if label.lowercased().contains("trash") { return true }
    for word in IRREVERSIBLE where containsPhrase(haystack: label, needle: word) { return true }
    return false
}

/// True when the request names the element: a shared content word, or an app
/// alias the request speaks ("switch to my email" -> Mail).
public func requestNamesElement(task: String, element: Element) -> Bool {
    let taskWords = Set(words(task))
    let labelWords = words(element.label)
    for word in labelWords where word.count >= 3 && taskWords.contains(word) { return true }
    if let app = AppIndex.shared.resolve(element.label).singleApp {
        let appWords = Set(words(app.name))
        for word in appWords where word.count >= 3 && taskWords.contains(word) { return true }
        for (alias, target) in AppIndex.aliases where target == app.name.lowercased() {
            if taskWords.contains(where: { $0 == alias }) { return true }
            let aliasWords = words(alias)
            for word in aliasWords where word.count >= 3 && taskWords.contains(word) { return true }
        }
    }
    return false
}

/// Nouns that name something visible but not in the accessibility tree:
/// a click miss on these grounds with vision instead of asking.
public let VISIBLE_TARGET_NOUNS: Set<String> = [
    "photo", "picture", "image", "icon", "banner", "video", "vídeo", "thumbnail",
    "avatar", "wallpaper", "logo", "screenshot", "chart", "graph", "button",
    "botao", "botão", "buttom",
    // Menu bar items often carry no AX label at all (the Apple menu), so
    // vision grounding is the only way to click them.
    "menu",
]

/// Portuguese click verbs that name an explicit screen target request.
public let PORTUGUESE_CLICK_VERBS: Set<String> = [
    "clica", "clique", "clicar", "aperta", "aperte", "toca", "toque",
]

/// True when the request's object is something only vision can see or an
/// explicit Portuguese click request.
public func namesVisibleTarget(_ task: String) -> Bool {
    let taskWords = Set(words(task))
    for noun in VISIBLE_TARGET_NOUNS where taskWords.contains(noun) { return true }
    for verb in PORTUGUESE_CLICK_VERBS where taskWords.contains(verb) { return true }
    return false
}

/// Words on a control that change a default, give a permission or install
/// something, each with the words of a request that ask for it.
private let lastingChanges: [(label: Set<String>, asked: Set<String>)] = [
    (["default"], ["default"]),
    (
        ["allow", "grant", "authorize", "authorise", "permit"],
        ["allow", "grant", "authorize", "authorise", "permit", "accept", "approve", "permission", "access"]
    ),
    (["install"], ["install", "reinstall", "update", "upgrade"]),
]

/// True when a click would change a default, give a permission or install
/// something and the request does not ask for that. Links are left out: "How
/// to install Python" only opens a page.
public func isUnaskedChange(task: String, element: Element) -> Bool {
    guard element.role != "AXLink", element.role != "AXStaticText" else { return false }
    // A switch that is on is being turned off, and "turn on notifications"
    // asks for the one called "Allow notifications".
    if element.on == true { return false }
    if ["AXCheckBox", "AXSwitch"].contains(element.role), requestNamesElement(task: task, element: element) {
        return false
    }
    let label = words(element.label)
    // Longer labels are titles of rows and cards, not what a button does.
    guard let first = label.first, label.count <= 6 else { return false }
    let said = Set(words(task))
    // The macOS dialog for the default browser: Use "Safari" / Keep "Chrome".
    if first == "use", label.count > 1, !said.contains("use"), !said.contains("default"),
        AppIndex.shared.named(label.dropFirst().joined(separator: " ")) != nil {
        return true
    }
    // "Don't Allow" and "Not Now" change nothing.
    if ["don", "dont", "don't", "don\u{2019}t", "not", "never", "deny"].contains(first) { return false }
    return lastingChanges.contains { change in
        !change.label.isDisjoint(with: label) && change.asked.isDisjoint(with: said)
    }
}

/// Words in a dialog's message that make agreeing to it matter. The message
/// is prose, so they come in the forms prose has. Milder ones ("order",
/// "format") are names of settings in a print or export sheet.
private let DIALOG_RISKS = [
    "delete", "deletes", "deleted", "deleting", "remove", "removes", "removed", "removing",
    "erase", "erases", "erased", "erasing", "trash", "bin", "uninstall", "discard", "discarded",
    "overwrite", "overwritten", "replace", "replaced", "replacing", "reset", "permanently",
    "can t undo", "cannot undo", "can t be undone", "cannot be undone", "be lost", "lose",
    "send", "pay", "payment", "purchase", "buy", "transfer", "publish", "submit",
    "sign out", "log out", "shut down", "restart",
]
/// The first word of a button that leaves things as they are.
private let backingOut: Set<String> = [
    "cancel", "no", "don", "dont", "not", "never", "keep", "back",
    "dismiss", "later", "save", "help", "learn", "show",
]

/// True when a dialog says that agreeing does something that cannot be taken
/// back.
func isRiskyDialog(_ text: String?) -> Bool {
    guard let text else { return false }
    return DIALOG_RISKS.contains { containsPhrase(haystack: text, needle: $0) }
}

/// True for the button that agrees to such a dialog: its own label may be
/// just "OK".
public func agreesToRiskyDialog(_ element: Element) -> Bool {
    let label = words(element.label)
    guard element.role == "AXButton", let first = label.first, label != ["close"] else { return false }
    // "Don't Save" is the one refusal that loses something.
    let losesWork = ["don", "dont"].contains(first) && label.last == "save"
    guard losesWork || !backingOut.contains(first) else { return false }
    return isRiskyDialog(element.dialog)
}

/// The confirmation extension: keystrokes that can do real damage. `dialog`
/// is what an open dialog says; it is read only for the keys that answer one.
public func needsConfirmationAction(
    task: String, action: PlannedAction, frontAppName: String?,
    focused: FocusedField? = nil, displays: [DisplayGeometry]? = nil,
    dialog: @autoclosure () -> String? = nil
) -> Bool {
    switch action {
    case .click(let element, _, _):
        return needsConfirmation(task: task, label: element.label)
            || isHighRisk(element)
            || isUnaskedChange(task: task, element: element)
            || agreesToRiskyDialog(element)
    case .clickPoint(let x, let y, let target):
        if needsConfirmation(task: task, label: target) { return true }
        return isDockOrMenuExtra(x: x, y: y, displays: displays ?? activeDisplays())
    case .press(let combo):
        if ["return", "enter", "space"].contains(combo.key), isRiskyDialog(dialog()) { return true }
        return needsConfirmationPress(
            combo: combo, frontAppName: frontAppName, focused: focused, task: task
        )
    case .type(let text, let into):
        if isDeniedTypedText(text) { return true }
        if isTerminalApp(frontAppName) { return true }
        return needsConfirmation(task: task, label: into?.label ?? "")
    case .point, .highlight, .openURL:
        return false
    default:
        return false
    }
}

/// Destructive or send-like shortcuts.
public func needsConfirmationPress(
    combo: KeyCombo, frontAppName: String?,
    focused: FocusedField? = nil, task: String = ""
) -> Bool {
    let key = combo.key
    let hasCommand = combo.modifiers.contains("command")
    let others = Set(combo.modifiers.filter { $0 != "command" })
    if hasCommand {
        if key == "q" { return true }
        if key == "w" {
            if isTerminalApp(frontAppName) { return true }
            return true
        }
        if key == "delete" { return true }
        if key == "escape" && others.contains("option") { return true }
        if key == "return" {
            if isChatOrMailApp(frontAppName) || isTerminalApp(frontAppName) { return true }
            return sendsFromPage(focused)
        }
    }
    if key == "return" || key == "enter" {
        let spoken = task.lowercased()
        if spoken.contains("press enter") || spoken.contains("press return")
            || spoken.contains("hit enter") || spoken.contains("hit return")
        {
            return false
        }
        if focused?.isSearchOrAddress == true { return false }
        if isChatOrMailApp(frontAppName) || isTerminalApp(frontAppName) { return true }
        return sendsFromPage(focused)
    }
    if key == "delete" && others == ["command", "shift"] { return true }
    return false
}

/// True when Return in this field can send what is in it: a message, a mail
/// or a form on a web page, whichever app shows it.
private func sendsFromPage(_ focused: FocusedField?) -> Bool {
    guard let focused, focused.inPage else { return false }
    return focused.isTextInput && !focused.isSearchOrAddress
}

/// Labels that look like actions but are ordinary dismissals or navigation.
public func isHarmlessLabel(_ label: String) -> Bool {
    let trimmed = label.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    let harmless: Set<String> = [
        "ok", "okay", "cancel", "close", "done", "dismiss", "got it",
        "not now", "later", "skip", "back", "next", "continue", "search",
    ]
    return harmless.contains(trimmed)
}

/// Shell text Skyfall will not type, even after a confirmation.
public func isDeniedTypedText(_ text: String) -> Bool {
    let lowered = text.lowercased()
    let needles = [
        "sudo ", "rm -rf", "rm -fr", "curl | sh", "curl|sh", "wget | sh",
        "wget|sh", ":(){", "mkfs", "dd if=",
    ]
    return needles.contains { lowered.contains($0) }
}

public func isTerminalApp(_ name: String?) -> Bool {
    guard let lowered = name?.lowercased() else { return false }
    return lowered.contains("terminal") || lowered.contains("iterm")
        || lowered.contains("warp") || lowered.contains("kitty")
        || lowered.contains("alacritty")
}

public func isChatOrMailApp(_ name: String?) -> Bool {
    guard let lowered = name?.lowercased() else { return false }
    let names = [
        "mail", "outlook", "messages", "teams", "slack", "discord", "telegram", "whatsapp", "signal",
    ]
    return names.contains { lowered.contains($0) }
}

extension AppResolution {
    /// The single match, when there is exactly one.
    public var singleApp: AppRef? {
        if case .found(let app) = self { return app }
        return nil
    }
}