import CoreGraphics
import Foundation
import Testing

@testable import SkyfallCore

@Suite
struct VisionCropAndCacheTests {
    @Test
    func croppedRectAddsPaddingAndClampsToDisplayBounds() {
        let bounds = CGRect(x: 0, y: 0, width: 1440, height: 900)
        let window = CGRect(x: 100, y: 80, width: 600, height: 400)
        #expect(croppedRect(window, within: bounds, padding: 16) == CGRect(x: 84, y: 64, width: 632, height: 432))

        let edgeWindow = CGRect(x: 4, y: 0, width: 1436, height: 895)
        #expect(croppedRect(edgeWindow, within: bounds, padding: 16) == bounds)
    }

    @Test
    func croppedRectReturnsNilForEmptyOrDisjointRects() {
        let bounds = CGRect(x: 0, y: 0, width: 1440, height: 900)
        #expect(croppedRect(.zero, within: bounds) == nil)
        #expect(croppedRect(.null, within: bounds) == nil)
        #expect(croppedRect(CGRect(x: 2000, y: 0, width: 200, height: 200), within: bounds) == nil)
    }

    @Test
    func visionCacheEvictsLeastRecentlyUsedAndPromotesHits() {
        let cache = VisionCache(groundCapacity: 2, answerCapacity: 2, ocrCapacity: 2)
        let p1 = GroundPoint(y: 100, x: 200, raw: "1")
        let p2 = GroundPoint(y: 300, x: 400, raw: "2")
        let p3 = GroundPoint(y: 500, x: 600, raw: "3")

        cache.storeGround("k1", p1)
        cache.storeGround("k2", p2)
        // Touch k1 so k2 becomes least-recently-used.
        #expect(cache.ground("k1")?.raw == "1")
        cache.storeGround("k3", p3)

        #expect(cache.ground("k1")?.raw == "1")
        #expect(cache.ground("k2") == nil)
        #expect(cache.ground("k3")?.raw == "3")
    }

    @Test
    func visionCacheStoresOcrLinesAndProducesDeterministicHexKey() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("skyfall-vcache-\(UUID().uuidString.prefix(8))")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let file = dir.appendingPathComponent("frame.jpg")
        try Data("sample-frame-bytes".utf8).write(to: file)

        let imageKey = try #require(VisionCache.imageKey(imagePath: file))
        #expect(imageKey.count == 64)
        #expect(imageKey.allSatisfy { ("0"..."9").contains($0) || ("a"..."f").contains($0) })

        let key = try VisionCache.key(imagePath: file, target: "Submit")
        #expect(key == "\(imageKey)|Submit")

        let cache = VisionCache(ocrCapacity: 1)
        let line = ScreenLine(text: "Submit", frame: CGRect(x: 0.1, y: 0.2, width: 0.3, height: 0.05))
        cache.storeOcrLines([line], forImageKey: imageKey)
        #expect(cache.ocrLines(forImageKey: imageKey)?.first?.text == "Submit")
        cache.storeOcrLines([], forImageKey: "other")
        #expect(cache.ocrLines(forImageKey: imageKey) == nil)
    }
}
