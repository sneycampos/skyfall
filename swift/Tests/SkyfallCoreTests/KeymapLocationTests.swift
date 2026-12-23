import Foundation
import Testing
@testable import SkyfallCore

@Suite struct KeymapLocationTests {
    @Test("The app's own keymap wins over the source checkout")
    func bundledKeymapWins() throws {
        let resources = FileManager.default.temporaryDirectory
            .appendingPathComponent("keymap-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: resources, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: resources) }
        let bundled = resources.appendingPathComponent("keymap.json")

        #expect(Keymap.defaultURL(resources: resources) != bundled)
        try Data(#"{"browsers":[],"commands":{}}"#.utf8).write(to: bundled)
        #expect(Keymap.defaultURL(resources: resources) == bundled)
    }

    @Test("Keymap.load caches unchanged files and reloads after edit, replacement, or deletion")
    func keymapCacheInvalidates() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("keymap-cache-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("keymap.json")

        let firstJSON = #"{"browsers":[],"commands":{"*":{"reload":"cmd+r"}}}"#
        try Data(firstJSON.utf8).write(to: file)
        let first = try Keymap.load(url: file)
        let cached = try Keymap.load(url: file)
        #expect(first.combo(bundleId: nil, command: "reload")?.keys == "cmd+r")
        #expect(cached.combo(bundleId: nil, command: "reload")?.keys == "cmd+r")

        // Atomic replacement (different inode, same length) must invalidate the cache.
        let secondJSON = #"{"browsers":[],"commands":{"*":{"reload":"cmd+k"}}}"#
        try Data(secondJSON.utf8).write(to: file, options: .atomic)
        let reloaded = try Keymap.load(url: file)
        #expect(reloaded.combo(bundleId: nil, command: "reload")?.keys == "cmd+k")

        // In-place edit (same inode, different size) must also invalidate the cache.
        let thirdJSON = #"{"browsers":[],"commands":{"*":{"reload":"cmd+shift+r"}}}"#
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: 0)
        try handle.write(contentsOf: Data(thirdJSON.utf8))
        try handle.close()
        let edited = try Keymap.load(url: file)
        #expect(edited.combo(bundleId: nil, command: "reload")?.keys == "cmd+shift+r")

        // Deleting a cached file must throw rather than returning stale data.
        try FileManager.default.removeItem(at: file)
        #expect(throws: Error.self) {
            _ = try Keymap.load(url: file)
        }
    }
}
