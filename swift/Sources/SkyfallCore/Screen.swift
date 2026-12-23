import AppKit
import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

// ---------------------------------------------------------------------------
// Screen capture, display geometry, and 0-1000 grid -> points conversion.
// Captured in this process: starting `screencapture` and `sips` for it took
// about half a second per request.
// ---------------------------------------------------------------------------

let screencapturePath = "/usr/sbin/screencapture"

/// Convert a model grounding point (0-1000 grid, y first) to screen points
/// local to the captured display. Add the display origin for global points.
public func gridToPoints(y: Int64, x: Int64, width: Double, height: Double) -> (x: Double, y: Double) {
    (Double(x) / 1000.0 * width, Double(y) / 1000.0 * height)
}

/// Main display size in points (CoreGraphics `CGDisplayBounds(CGMainDisplayID())`).
public func mainDisplayPoints() throws -> (Double, Double) {
    let bounds = CGDisplayBounds(CGMainDisplayID())
    guard bounds.size.width > 0.0, bounds.size.height > 0.0 else {
        throw SkyfallError("CoreGraphics reported a zero-sized main display")
    }
    return (bounds.size.width, bounds.size.height)
}

/// Size of `display` in points.
public func displayPoints(_ display: DisplayGeometry) throws -> (Double, Double) {
    guard display.width > 0.0, display.height > 0.0 else {
        throw SkyfallError("CoreGraphics reported a zero-sized display")
    }
    return (display.width, display.height)
}

/// Pixel size of an image file.
public func imagePixelSize(_ path: URL) throws -> (Double, Double) {
    guard let source = CGImageSourceCreateWithURL(path as CFURL, nil),
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
        let width = properties[kCGImagePropertyPixelWidth] as? Double,
        let height = properties[kCGImagePropertyPixelHeight] as? Double
    else { throw SkyfallError("no pixel size in \(path.path)") }
    return (width, height)
}

private func temporaryDirectory() throws -> URL {
    let directory = FileManager.default.temporaryDirectory
        .appendingPathComponent("skyfall-screen-\(UUID().uuidString.prefix(8))")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    return directory
}

/// Hands a completion handler's result to the thread waiting for it.
private final class CaptureBox: @unchecked Sendable {
    private let lock = NSLock()
    private let done = DispatchSemaphore(value: 0)
    private var image: CGImage?

    func finish(_ image: CGImage?) {
        lock.withLock { self.image = image }
        done.signal()
    }

    func wait(seconds: Double) -> CGImage? {
        _ = done.wait(timeout: .now() + seconds)
        return lock.withLock { image }
    }
}

/// The display at up to `maxWidth` pixels, without Skyfall's own windows; nil
/// when ScreenCaptureKit refuses or does not answer in time.
private func screenImage(_ display: DisplayGeometry, maxWidth: UInt32) -> CGImage? {
    let box = CaptureBox()
    SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true) { content, _ in
        guard let content, let target = content.displays.first(where: { $0.displayID == display.id }) else {
            return box.finish(nil)
        }
        let own = content.applications.filter { $0.processID == getpid() }
        let filter = SCContentFilter(display: target, excludingApplications: own, exceptingWindows: [])
        let native = display.width * Double(filter.pointPixelScale)
        let width = min(Double(maxWidth), native)
        let configuration = SCStreamConfiguration()
        configuration.width = Int(width)
        configuration.height = Int((width * display.height / display.width).rounded())
        configuration.showsCursor = false
        SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration) { image, _ in
            box.finish(image)
        }
    }
    return box.wait(seconds: 3)
}

/// The display by way of `screencapture`, for when ScreenCaptureKit fails.
private func screenImageFromTool(_ display: DisplayGeometry, maxWidth: UInt32, directory: URL) throws -> CGImage {
    let path = directory.appendingPathComponent("full.jpg")
    defer { try? FileManager.default.removeItem(at: path) }
    let process = Process()
    process.executableURL = URL(fileURLWithPath: screencapturePath)
    process.arguments = ["-x", "-t", "jpg", "-D", String(display.captureIndex), path.path]
    try process.run()
    process.waitUntilExit()
    guard process.terminationStatus == 0, let source = CGImageSourceCreateWithURL(path as CFURL, nil) else {
        throw SkyfallError("macOS screen capture failed; check Screen Recording permission")
    }
    let (width, height) = try imagePixelSize(path)
    let scale = min(1, Double(maxWidth) / width)
    guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceThumbnailMaxPixelSize: max(width, height) * scale,
    ] as CFDictionary) else { throw SkyfallError("could not read the screen capture") }
    return image
}

/// Expand `rect` by `padding` on each side and clamp it to `bounds`.
/// Returns nil when either rect is empty or they do not overlap.
public func croppedRect(_ rect: CGRect, within bounds: CGRect, padding: CGFloat = 16) -> CGRect? {
    guard !rect.isNull, !rect.isInfinite, rect.width > 0, rect.height > 0,
        !bounds.isNull, !bounds.isInfinite, bounds.width > 0, bounds.height > 0
    else { return nil }
    let expanded = rect.insetBy(dx: -padding, dy: -padding)
    let clamped = expanded.intersection(bounds)
    guard !clamped.isNull, !clamped.isEmpty, clamped.width > 0, clamped.height > 0 else {
        return nil
    }
    return clamped
}

private let visionJPEGQuality: Double = 0.80

private func cropImage(
    _ image: CGImage, to rect: CGRect?, display: DisplayGeometry
) -> (image: CGImage, origin: (Double, Double), size: (Double, Double)) {
    let fullBounds = CGRect(x: display.x, y: display.y, width: display.width, height: display.height)
    guard let rect,
        let logicalCrop = croppedRect(rect, within: fullBounds, padding: 16),
        display.width > 0, display.height > 0
    else {
        return (image, (display.x, display.y), (display.width, display.height))
    }
    let scaleX = Double(image.width) / display.width
    let scaleY = Double(image.height) / display.height
    let imageBounds = CGRect(x: 0, y: 0, width: image.width, height: image.height)
    let rawPixelRect = CGRect(
        x: (logicalCrop.minX - display.x) * scaleX,
        y: (logicalCrop.minY - display.y) * scaleY,
        width: logicalCrop.width * scaleX,
        height: logicalCrop.height * scaleY
    ).integral
    let pixelRect = rawPixelRect.intersection(imageBounds)
    guard !pixelRect.isNull, !pixelRect.isEmpty, let cropped = image.cropping(to: pixelRect) else {
        return (image, (display.x, display.y), (display.width, display.height))
    }
    let origin = (display.x + Double(pixelRect.minX) / scaleX, display.y + Double(pixelRect.minY) / scaleY)
    let size = (Double(pixelRect.width) / scaleX, Double(pixelRect.height) / scaleY)
    return (cropped, origin, size)
}

/// Capture the target display as JPEG, at most `maxWidth` pixels wide.
/// Returns the image path and the temporary directory keeping it alive.
/// `display` defaults to the screen that owns the front window.
public func captureJPEG(
    maxWidth: UInt32, tempDir: URL? = nil, display: DisplayGeometry? = nil
) throws -> (path: URL, dir: URL) {
    let result = try captureJPEG(maxWidth: maxWidth, tempDir: tempDir, display: display, cropTo: nil)
    return (result.path, result.dir)
}

/// Capture the target display as JPEG (optionally cropped to `cropTo` in global
/// display points with 16 pt padding, clamped to display bounds) and return the
/// resulting logical `origin` and `size` for accurate `gridToPoints` mapping.
public func captureJPEG(
    maxWidth: UInt32, tempDir: URL? = nil, display: DisplayGeometry? = nil, cropTo: CGRect?
) throws -> (path: URL, dir: URL, origin: (Double, Double), size: (Double, Double)) {
    let directory = try tempDir ?? temporaryDirectory()
    let path = directory.appendingPathComponent("screen.jpg")
    let target = display ?? targetDisplay(
        pid: NSWorkspace.shared.frontmostApplication?.processIdentifier
    )
    let fullImage = try screenImage(target, maxWidth: maxWidth)
        ?? screenImageFromTool(target, maxWidth: maxWidth, directory: directory)
    let (image, origin, size) = cropImage(fullImage, to: cropTo, display: target)
    guard let file = CGImageDestinationCreateWithURL(path as CFURL, UTType.jpeg.identifier as CFString, 1, nil)
    else { throw SkyfallError("could not write the screen capture") }
    CGImageDestinationAddImage(file, image, [kCGImageDestinationLossyCompressionQuality: visionJPEGQuality] as CFDictionary)
    guard CGImageDestinationFinalize(file) else { throw SkyfallError("could not write the screen capture") }
    return (path, directory, origin, size)
}

/// The front window of `pid` as a JPEG up to `maxWidth` pixels wide, whatever
/// lies over it. nil without the Screen Recording permission or a window.
public func windowPicture(pid: pid_t, maxWidth: Double = 1400) async -> Data? {
    await windowPictureWithFrame(pid: pid, maxWidth: maxWidth)?.data
}

/// The front window of `pid` as a JPEG along with the exact `SCWindow.frame`
/// captured, so annotation overlays always match the captured pixels.
public func windowPictureWithFrame(pid: pid_t, maxWidth: Double = 1400) async -> (data: Data, frame: CGRect)? {
    let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
        as? [[String: Any]] ?? []
    // Front to back.
    let front = list.first { window in
        let bounds = window[kCGWindowBounds as String] as? [String: Double] ?? [:]
        return window[kCGWindowOwnerPID as String] as? pid_t == pid && window[kCGWindowLayer as String] as? Int == 0
            && bounds["Width"] ?? 0 >= 100 && bounds["Height"] ?? 0 >= 60
    }
    guard let number = front?[kCGWindowNumber as String] as? CGWindowID,
        let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true),
        let window = content.windows.first(where: { $0.windowID == number })
    else { return nil }
    let filter = SCContentFilter(desktopIndependentWindow: window)
    let configuration = SCStreamConfiguration()
    let width = min(maxWidth, window.frame.width * Double(filter.pointPixelScale))
    configuration.width = Int(width)
    configuration.height = Int((width * window.frame.height / window.frame.width).rounded())
    configuration.showsCursor = false
    guard let image = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration),
        let data = NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.8])
    else { return nil }
    return (data, window.frame)
}
