import AppKit
import ApplicationServices
import Foundation
import SkyfallCore

// ---------------------------------------------------------------------------
// AX actions: press and insert through Accessibility before posting CGEvents
//
// A button or link that exposes AXPress can be activated without moving the
// pointer. Text fields can take AXSelectedText. CGEvents remain the fallback.
// ---------------------------------------------------------------------------

public enum AXActions {
    public static let messagingTimeout: Float = axMessagingTimeout

    /// Press a walked element. The element itself is addressed, so the cost
    /// does not depend on the size of the app.
    public static func press(_ element: Element, pid: pid_t) -> Bool {
        guard AXIsProcessTrusted() else { return false }
        guard let ref = element.ref else {
            return press(
                at: CGPoint(x: element.center.x, y: element.center.y), pid: pid, label: element.label
            )
        }
        return press(ref.element)
    }

    /// Choose a command of a closed menu. There is no click to fall back on.
    public static func choose(_ command: Element) -> Bool {
        guard AXIsProcessTrusted(), let ref = command.ref else { return false }
        return press(ref.element)
    }

    /// Press the element under `point` whose label matches, when it supports
    /// AXPress (a vision target has no walked element).
    public static func press(at point: CGPoint, pid: pid_t, label: String?) -> Bool {
        guard AXIsProcessTrusted() else { return false }
        guard let hit = element(at: point, pid: pid, label: label) else { return false }
        return press(hit)
    }

    private static func press(_ element: AXUIElement) -> Bool {
        AXUIElementSetMessagingTimeout(element, messagingTimeout)
        var actions: CFArray?
        guard AXUIElementCopyActionNames(element, &actions) == .success,
            let names = actions as? [String], names.contains(kAXPressAction as String)
        else { return false }
        switch AXUIElementPerformAction(element, kAXPressAction as CFString) {
        case .success:
            return true
        case .cannotComplete:
            // The press was delivered but the app did not answer in time -
            // typically a button that opens a modal dialog. Clicking as well
            // would press it twice.
            return true
        default:
            return false
        }
    }

    /// Focus `field` and insert `text` through AXSelectedText. Password fields
    /// accept the insert and never read the value back.
    public static func insert(_ text: String, into field: Element, pid: pid_t) -> Bool {
        guard AXIsProcessTrusted() else { return false }
        let found = field.ref?.element ?? element(
            at: CGPoint(x: field.center.x, y: field.center.y), pid: pid, label: field.label
        )
        guard let hit = found else { return false }
        AXUIElementSetMessagingTimeout(hit, messagingTimeout)
        let role = string(hit, kAXRoleAttribute as String) ?? ""
        let subrole = string(hit, kAXSubroleAttribute as String)
        _ = AXUIElementSetAttributeValue(hit, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        let secure = isSecureField(role: role, subrole: subrole)
        if role != "AXPopUpButton" {
            let inserted = AXUIElementSetAttributeValue(
                hit, kAXSelectedTextAttribute as CFString, text as CFTypeRef
            ) == .success
            // A web page's field (Safari) reports success for both setters and
            // keeps its old value. Trust a setter only when the field reads back
            // with the text (or cannot be read back at all, e.g. a password);
            // otherwise the caller clicks the field and types keystrokes.
            if inserted, secure || landed(text, in: hit) { return true }
            if secure { return false }
        }
        let set = AXUIElementSetAttributeValue(hit, kAXValueAttribute as CFString, text as CFTypeRef) == .success
        return set && landed(text, in: hit)
    }

    /// Move keyboard focus to `element` via Accessibility without clicking it
    /// (useful for `AXPopUpButton` / `<select>` type-ahead without opening a modal menu).
    static func focus(_ element: Element, pid: pid_t) -> Bool {
        guard AXIsProcessTrusted() else { return false }
        let found = element.ref?.element ?? Self.element(
            at: CGPoint(x: element.center.x, y: element.center.y), pid: pid, label: element.label
        )
        guard let hit = found else { return false }
        AXUIElementSetMessagingTimeout(hit, messagingTimeout)
        return AXUIElementSetAttributeValue(hit, kAXFocusedAttribute as CFString, kCFBooleanTrue) == .success
    }

    /// True when typing goes to `field`.
    static func isFocused(_ field: Element, pid: pid_t) -> Bool {
        guard let ref = field.ref else { return false }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, messagingTimeout)
        var focused: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute as CFString, &focused) == .success,
            let focused
        else { return false }
        return CFEqual(focused, ref.element)
    }

    /// False when `element` is scrolled out of view, so that a click at its
    /// place would land on something else.
    static func isInView(_ element: Element, pid: pid_t) -> Bool {
        let center = CGPoint(x: element.center.x, y: element.center.y)
        if let area = element.area,
            !CGRect(x: area.x, y: area.y, width: area.width, height: area.height).contains(center) { return false }
        return SkyfallCore.workingWindowFrame(pid: pid)?.contains(center) ?? true
    }

    /// True when the field's value contains `text`, or the value is not
    /// readable as a string (nothing to check against). Polls briefly: some
    /// apps apply the change on their next run-loop turn.
    private static func landed(_ text: String, in field: AXUIElement) -> Bool {
        for attempt in 0..<4 {
            if attempt > 0 { usleep(40_000) }
            var value: CFTypeRef?
            guard AXUIElementCopyAttributeValue(field, kAXValueAttribute as CFString, &value) == .success,
                let current = value as? String
            else { return true }
            if current.contains(text) { return true }
        }
        return false
    }

    /// Wait until `pid` has an on-screen window, or `limit` seconds pass.
    public static func waitForWindow(pid: pid_t, limit: Double = 1.0, cancelled: () -> Bool = { false }) -> Bool {
        let deadline = Date().addingTimeInterval(limit)
        while Date() < deadline {
            if cancelled() { return false }
            if SkyfallCore.frontWindowFrame(pid: pid) != nil { return true }
            unminimize(pid: pid)
            Thread.sleep(forTimeInterval: 0.05)
        }
        return SkyfallCore.frontWindowFrame(pid: pid) != nil
    }

    private static func unminimize(pid: pid_t) {
        guard AXIsProcessTrusted() else { return }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, messagingTimeout)
        var windows: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app, kAXWindowsAttribute as CFString, &windows) == .success,
            let array = windows as? [AXUIElement]
        else { return }
        for window in array {
            AXUIElementSetMessagingTimeout(window, messagingTimeout)
            var minimized: CFTypeRef?
            if AXUIElementCopyAttributeValue(window, kAXMinimizedAttribute as CFString, &minimized) == .success,
                let flag = minimized as? Bool, flag
            {
                AXUIElementSetAttributeValue(window, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
            }
        }
    }

    /// The app's element under `point`: one hit test, not a search. A named
    /// element with another label is not the target.
    private static func element(at point: CGPoint, pid: pid_t, label: String?) -> AXUIElement? {
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, messagingTimeout)
        var hit: AXUIElement?
        guard AXUIElementCopyElementAtPosition(app, Float(point.x), Float(point.y), &hit) == .success,
            let hit
        else { return nil }
        if let label, !label.isEmpty {
            let hitLabel = string(hit, kAXTitleAttribute as String)
                ?? string(hit, kAXDescriptionAttribute as String) ?? ""
            if !hitLabel.isEmpty, hitLabel.caseInsensitiveCompare(label) != .orderedSame { return nil }
        }
        return hit
    }

    /// Read the live AX element under `point` in `pid` for safety inspection.
    static func hitElement(at point: CGPoint, pid: pid_t) -> Element? {
        guard AXIsProcessTrusted(), let hit = element(at: point, pid: pid, label: nil) else { return nil }
        let role = string(hit, kAXRoleAttribute as String) ?? ""
        let label = string(hit, kAXTitleAttribute as String)
            ?? string(hit, kAXDescriptionAttribute as String)
            ?? string(hit, kAXValueAttribute as String) ?? ""
        guard !role.isEmpty || !label.isEmpty else { return nil }
        return Element(
            id: "", role: role, label: label,
            x: Double(point.x), y: Double(point.y), width: 1, height: 1, enabled: true,
            ref: AXRef(hit)
        )
    }

    /// The app whose window lies over `point` when the click is meant for
    /// `pid` (or for `element`, which can belong to a helper of that app); nil
    /// when nothing is in the way. The window list alone would report overlays
    /// that let clicks through, so both it and Accessibility must agree.
    static func appCovering(_ point: CGPoint, pid: pid_t, element: Element? = nil, ownPid: pid_t) -> String? {
        var allowed: Set<pid_t> = [pid, ownPid]
        var elementPid: pid_t = 0
        if let ref = element?.ref, AXUIElementGetPid(ref.element, &elementPid) == .success { allowed.insert(elementPid) }
        let windows = CGWindowListCopyWindowInfo(
            [.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID
        ) as? [[String: Any]] ?? []
        let top = windows.first { window in
            // Above these are the Dock, the menu bar and menus.
            guard let layer = window[kCGWindowLayer as String] as? Int, (0..<20).contains(layer),
                window[kCGWindowOwnerPID as String] as? pid_t != ownPid,
                window[kCGWindowAlpha as String] as? Double ?? 1 > 0,
                let bounds = window[kCGWindowBounds as String] as? NSDictionary,
                let frame = CGRect(dictionaryRepresentation: bounds as CFDictionary)
            else { return false }
            return frame.contains(point)
        }
        guard let top, let owner = top[kCGWindowOwnerPID as String] as? pid_t, !allowed.contains(owner),
            let hit = elementOnScreen(at: point)
        else { return nil }
        var hitPid: pid_t = 0
        guard AXUIElementGetPid(hit, &hitPid) == .success, !allowed.contains(hitPid) else { return nil }
        return top[kCGWindowOwnerName as String] as? String ?? "Another app"
    }

    /// The name of the control the user clicked at `point`; nil for text
    /// fields, plain areas and Skyfall's own windows.
    static func clickedControl(at point: CGPoint, ownPid: pid_t) -> String? {
        guard AXIsProcessTrusted(), var element = elementOnScreen(at: point) else { return nil }
        var pid: pid_t = 0
        guard AXUIElementGetPid(element, &pid) == .success, pid != ownPid else { return nil }
        for _ in 0..<3 {
            AXUIElementSetMessagingTimeout(element, messagingTimeout)
            if let role = string(element, kAXRoleAttribute as String), clickableRoles.contains(role),
                let label = [kAXTitleAttribute, kAXDescriptionAttribute]
                    .compactMap({ string(element, $0 as String) }).first(where: { !$0.isEmpty }) {
                return String(label.prefix(labelMaxChars))
            }
            var parent: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, kAXParentAttribute as CFString, &parent) == .success,
                let parent, CFGetTypeID(parent) == AXUIElementGetTypeID()
            else { return nil }
            element = parent as! AXUIElement
        }
        return nil
    }

    /// The name of a button or another control on top of `field` at `point`:
    /// pressing the mouse there would not reach the field.
    static func controlOver(_ field: Element, at point: CGPoint) -> String? {
        guard let hit = elementOnScreen(at: point), let role = string(hit, kAXRoleAttribute as String),
            clickableRoles.contains(role), field.ref.map({ CFEqual($0.element, hit) }) != true
        else { return nil }
        return [kAXTitleAttribute, kAXDescriptionAttribute]
            .compactMap { string(hit, $0 as String) }.first { !$0.isEmpty } ?? "another control"
    }

    private static let clickableRoles: Set<String> = [
        "AXButton", "AXLink", "AXMenuItem", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton",
        "AXDisclosureTriangle", "AXCell", "AXRow", "AXTab",
    ]

    private static func elementOnScreen(at point: CGPoint) -> AXUIElement? {
        let everything = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(everything, messagingTimeout)
        var hit: AXUIElement?
        guard AXUIElementCopyElementAtPosition(everything, Float(point.x), Float(point.y), &hit) == .success
        else { return nil }
        return hit
    }

    private static func string(_ element: AXUIElement, _ attribute: String) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success,
            let value, CFGetTypeID(value) == CFStringGetTypeID()
        else { return nil }
        return (value as! CFString) as String
    }
}
