import CryptoKit
import Foundation

// ---------------------------------------------------------------------------
// Round 10 phase 3: the vision cache. A screenshot whose hash matches the
// cached one needs no new grounding work while the screen region is
// unchanged: ground points, vision answers, and OCR lines are reused in
// thread-safe bounded LRU caches instead of paying capture + OCR + VLM again.
// ---------------------------------------------------------------------------
private struct BoundedLRU<Value> {
    let capacity: Int
    private var values: [String: Value] = [:]
    private var order: [String] = [] // oldest first, newest last

    init(capacity: Int) {
        self.capacity = max(1, capacity)
    }

    mutating func get(_ key: String) -> Value? {
        guard let value = values[key] else { return nil }
        touch(key)
        return value
    }

    mutating func set(_ key: String, _ value: Value) {
        if values[key] != nil {
            values[key] = value
            touch(key)
            return
        }
        if order.count >= capacity, let oldest = order.first {
            order.removeFirst()
            values.removeValue(forKey: oldest)
        }
        values[key] = value
        order.append(key)
    }

    private mutating func touch(_ key: String) {
        if order.last == key { return }
        if let index = order.firstIndex(of: key) {
            order.remove(at: index)
            order.append(key)
        }
    }
}

public final class VisionCache: @unchecked Sendable {
    private static let hexDigits: [UInt8] = Array("0123456789abcdef".utf8)

    private let lock = NSLock()
    private var groundCache: BoundedLRU<GroundPoint>
    private var answerCache: BoundedLRU<AnswerResult>
    private var ocrCache: BoundedLRU<[ScreenLine]>

    public init(groundCapacity: Int = 32, answerCapacity: Int = 32, ocrCapacity: Int = 16) {
        self.groundCache = BoundedLRU(capacity: groundCapacity)
        self.answerCache = BoundedLRU(capacity: answerCapacity)
        self.ocrCache = BoundedLRU(capacity: ocrCapacity)
    }

    private static func hexString(_ digest: SHA256.Digest) -> String {
        var bytes = [UInt8]()
        bytes.reserveCapacity(SHA256.byteCount * 2)
        for byte in digest {
            bytes.append(hexDigits[Int(byte >> 4)])
            bytes.append(hexDigits[Int(byte & 0x0F)])
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Lowercase SHA-256 hex digest of an image file's bytes, or nil on read error.
    public static func imageKey(imagePath: URL) -> String? {
        guard let data = try? Data(contentsOf: imagePath, options: .mappedIfSafe) else { return nil }
        return hexString(SHA256.hash(data: data))
    }

    /// The cache key of one screenshot and target: the SHA-256 of the image
    /// bytes (a live frame hashes its downscaled JPEG) plus the target.
    public static func key(imagePath: URL, target: String) throws -> String {
        let data = try Data(contentsOf: imagePath, options: .mappedIfSafe)
        let hash = hexString(SHA256.hash(data: data))
        return "\(hash)|\(target)"
    }

    /// The ground point cached for `key`, nil on a miss.
    public func ground(_ key: String) -> GroundPoint? {
        lock.lock(); defer { lock.unlock() }
        return groundCache.get(key)
    }

    /// Cache the ground point of `key`.
    public func storeGround(_ key: String, _ point: GroundPoint) {
        lock.lock(); defer { lock.unlock() }
        groundCache.set(key, point)
    }

    /// The vision answer cached for `key`, nil on a miss.
    public func answer(_ key: String) -> AnswerResult? {
        lock.lock(); defer { lock.unlock() }
        return answerCache.get(key)
    }

    /// Cache the vision answer of `key`.
    public func storeAnswer(_ key: String, _ value: AnswerResult) {
        lock.lock(); defer { lock.unlock() }
        answerCache.set(key, value)
    }

    /// Cached OCR lines for an image key, nil on a miss.
    public func ocrLines(forImageKey key: String) -> [ScreenLine]? {
        lock.lock(); defer { lock.unlock() }
        return ocrCache.get(key)
    }

    /// Cache OCR lines for an image key.
    public func storeOcrLines(_ lines: [ScreenLine], forImageKey key: String) {
        lock.lock(); defer { lock.unlock() }
        ocrCache.set(key, lines)
    }
}
