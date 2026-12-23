import CoreGraphics
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers

// ---------------------------------------------------------------------------
// ScreenAnnotate — Set-of-Marks overlays for agent screenshots
//
// Draws high-contrast bounding boxes and [eXX] pill badges onto a captured
// window JPEG so a vision-capable agent can match visual layout to control ids
// directly (and fall back to `click_point` for unmarked visuals).
// ---------------------------------------------------------------------------

private let maxMarks = 90
private let maxAreaFraction = 0.85
private let outputJPEGQuality = 0.82

private let markPalette: [(r: CGFloat, g: CGFloat, b: CGFloat)] = [
    (0.90, 0.25, 0.18), // red-orange
    (0.08, 0.45, 0.90), // blue
    (0.05, 0.60, 0.36), // emerald
    (0.60, 0.22, 0.82), // purple
    (0.88, 0.48, 0.04), // amber
    (0.04, 0.58, 0.66), // teal
    (0.82, 0.15, 0.50), // magenta
]

private let lowPriorityRoles: Set<String> = ["AXStaticText", "AXImage", "AXGroup"]

private struct MarkCandidate {
    let originalIndex: Int
    let id: String
    let rect: CGRect // image pixel coordinates (CG bottom-left origin)
    let areaFraction: Double
    let priority: Int
}

/// Overlay bounding boxes and `[eXX]` pill badges for `elements` onto `jpegData`.
///
/// `windowFrame` is in macOS Accessibility coordinates (top-left origin, points).
/// Image dimensions may differ from `windowFrame` (e.g. Retina 2x or scaled
/// captures); coordinates are mapped linearly from `windowFrame` into image pixels
/// and flipped vertically into CoreGraphics bottom-left coordinates.
///
/// Returns `nil` if `jpegData` cannot be decoded or `windowFrame` is invalid.
public func annotateWindowJPEG(
    _ jpegData: Data, elements: [Element], windowFrame: CGRect
) -> (data: Data, markedCount: Int)? {
    guard !jpegData.isEmpty,
        windowFrame.origin.x.isFinite, windowFrame.origin.y.isFinite,
        windowFrame.size.width.isFinite, windowFrame.size.height.isFinite,
        windowFrame.size.width > 0, windowFrame.size.height > 0,
        let source = CGImageSourceCreateWithData(jpegData as CFData, nil),
        let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
        image.width > 0, image.height > 0
    else { return nil }

    let imgW = CGFloat(image.width)
    let imgH = CGFloat(image.height)
    let scaleX = imgW / windowFrame.width
    let scaleY = imgH / windowFrame.height
    let windowArea = Double(windowFrame.width * windowFrame.height)

    var candidates: [MarkCandidate] = []
    candidates.reserveCapacity(min(elements.count, maxMarks))

    for (index, element) in elements.enumerated() {
        let id = element.id.trimmingCharacters(in: CharacterSet(charactersIn: "[] "))
        guard !id.isEmpty,
            element.x.isFinite, element.y.isFinite,
            element.width.isFinite, element.height.isFinite,
            element.width >= 1, element.height >= 1,
            let visible = visibleFrame(of: element, window: windowFrame)
        else { continue }

        let areaFraction = Double(visible.width * visible.height) / windowArea
        guard areaFraction <= maxAreaFraction else { continue }

        // Map top-left AX coords relative to windowFrame -> bottom-left CG pixel coords.
        let px = (visible.minX - windowFrame.minX) * scaleX
        let pw = visible.width * scaleX
        let ph = visible.height * scaleY
        let py = imgH - ((visible.maxY - windowFrame.minY) * scaleY)
        let box = CGRect(x: px, y: py, width: pw, height: ph)
        guard box.width >= 1, box.height >= 1 else { continue }

        let priority: Int
        if !element.enabled {
            priority = 3
        } else if lowPriorityRoles.contains(element.role) {
            priority = 2
        } else if areaFraction > 0.25 {
            priority = 1
        } else {
            priority = 0
        }
        candidates.append(MarkCandidate(
            originalIndex: index, id: id, rect: box, areaFraction: areaFraction, priority: priority
        ))
    }

    if candidates.count > maxMarks {
        candidates.sort { a, b in
            if a.priority != b.priority { return a.priority < b.priority }
            if a.areaFraction != b.areaFraction { return a.areaFraction < b.areaFraction }
            return a.originalIndex < b.originalIndex
        }
        candidates = Array(candidates.prefix(maxMarks))
        candidates.sort { $0.originalIndex < $1.originalIndex }
    }

    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let context = CGContext(
        data: nil, width: image.width, height: image.height, bitsPerComponent: 8, bytesPerRow: 0,
        space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { return nil }

    let fullRect = CGRect(x: 0, y: 0, width: imgW, height: imgH)
    context.draw(image, in: fullRect)
    context.textMatrix = .identity

    let avgScale = (scaleX + scaleY) * 0.5
    let strokeWidth = max(1.5, min(3.0, 1.5 * avgScale))
    let cornerRadius = max(2.0, min(6.0, 3.0 * avgScale))
    let fontSize = max(11.0, min(18.0, 11.0 * avgScale))
    let font = CTFontCreateWithName("Helvetica-Bold" as CFString, fontSize, nil)
    let padX = max(3.5, fontSize * 0.35)
    let padY = max(1.5, fontSize * 0.16)
    let margin: CGFloat = 1.0
    let white = CGColor(red: 1, green: 1, blue: 1, alpha: 0.92)
    let whiteSolid = CGColor(red: 1, green: 1, blue: 1, alpha: 1.0)

    // Pass 1: crisp bounding boxes (white outer halo + saturated stroke).
    for (idx, item) in candidates.enumerated() {
        let color = markPalette[idx % markPalette.count]
        let strokeColor = CGColor(red: color.r, green: color.g, blue: color.b, alpha: 0.95)
        let inset = min(strokeWidth * 0.5, item.rect.width * 0.25, item.rect.height * 0.25)
        let drawRect = item.rect.insetBy(dx: inset, dy: inset)
        let radius = min(cornerRadius, drawRect.width * 0.25, drawRect.height * 0.25)
        let path = CGPath(roundedRect: drawRect, cornerWidth: radius, cornerHeight: radius, transform: nil)

        context.saveGState()
        context.addPath(path)
        context.setStrokeColor(white)
        context.setLineWidth(strokeWidth + 1.5)
        context.strokePath()

        context.addPath(path)
        context.setStrokeColor(strokeColor)
        context.setLineWidth(strokeWidth)
        context.strokePath()
        context.restoreGState()
    }

    // Pass 2: readable [eXX] pill badges clamped inside image bounds, avoiding overlap.
    var placedBadges: [CGRect] = []
    placedBadges.reserveCapacity(candidates.count)

    for (idx, item) in candidates.enumerated() {
        let color = markPalette[idx % markPalette.count]
        let fillColor = CGColor(red: color.r, green: color.g, blue: color.b, alpha: 0.96)
        let label = "[\(item.id)]"
        let attributes: [NSAttributedString.Key: Any] = [
            .init(kCTFontAttributeName as String): font,
            .init(kCTForegroundColorAttributeName as String): whiteSolid,
        ]
        let attrString = NSAttributedString(string: label, attributes: attributes)
        let line = CTLineCreateWithAttributedString(attrString)
        var ascent: CGFloat = 0
        var descent: CGFloat = 0
        var leading: CGFloat = 0
        let textWidth = CGFloat(CTLineGetTypographicBounds(line, &ascent, &descent, &leading))
        let badgeW = min(imgW - margin * 2, ceil(textWidth + padX * 2))
        let badgeH = min(imgH - margin * 2, ceil(ascent + descent + padY * 2))

        let badgeRect = chooseBadgeRect(
            for: item.rect, size: CGSize(width: badgeW, height: badgeH),
            bounds: CGRect(x: margin, y: margin, width: max(0, imgW - margin * 2), height: max(0, imgH - margin * 2)),
            placed: placedBadges
        )
        placedBadges.append(badgeRect)

        let pillRadius = min(badgeH * 0.35, 5.0)
        let pillPath = CGPath(roundedRect: badgeRect, cornerWidth: pillRadius, cornerHeight: pillRadius, transform: nil)
        context.saveGState()
        context.addPath(pillPath)
        context.setFillColor(fillColor)
        context.fillPath()
        context.addPath(pillPath)
        context.setStrokeColor(white)
        context.setLineWidth(1.0)
        context.strokePath()

        let textX = badgeRect.minX + (badgeRect.width - textWidth) * 0.5
        let textY = badgeRect.minY + (badgeRect.height - (ascent + descent)) * 0.5 + descent
        context.textPosition = CGPoint(x: textX, y: textY)
        CTLineDraw(line, context)
        context.restoreGState()
    }

    guard let annotatedImage = context.makeImage() else { return nil }
    let outputData = NSMutableData()
    guard let destination = CGImageDestinationCreateWithData(
        outputData, UTType.jpeg.identifier as CFString, 1, nil
    ) else { return nil }
    CGImageDestinationAddImage(
        destination, annotatedImage,
        [kCGImageDestinationLossyCompressionQuality: outputJPEGQuality] as CFDictionary
    )
    guard CGImageDestinationFinalize(destination) else { return nil }
    return (outputData as Data, candidates.count)
}

private func chooseBadgeRect(
    for box: CGRect, size: CGSize, bounds: CGRect, placed: [CGRect]
) -> CGRect {
    let rawCandidates: [CGPoint] = [
        CGPoint(x: box.minX, y: box.maxY + 1),                 // top-left above
        CGPoint(x: box.minX + 2, y: box.maxY - size.height - 2), // top-left inside
        CGPoint(x: box.maxX - size.width, y: box.maxY + 1),    // top-right above
        CGPoint(x: box.maxX - size.width - 2, y: box.maxY - size.height - 2), // top-right inside
        CGPoint(x: box.minX, y: box.minY - size.height - 1),   // bottom-left below
        CGPoint(x: box.minX + 2, y: box.minY + 2),             // bottom-left inside
        CGPoint(x: box.maxX - size.width - 2, y: box.minY + 2), // bottom-right inside
    ]

    var bestRect = clampRect(origin: rawCandidates[0], size: size, inside: bounds)
    var bestOverlap = CGFloat.greatestFiniteMagnitude

    for origin in rawCandidates {
        let rect = clampRect(origin: origin, size: size, inside: bounds)
        var overlap: CGFloat = 0
        for other in placed {
            let intersection = rect.intersection(other)
            if !intersection.isNull {
                overlap += intersection.width * intersection.height
            }
        }
        if overlap == 0 { return rect }
        if overlap < bestOverlap {
            bestOverlap = overlap
            bestRect = rect
        }
    }
    return bestRect
}

private func clampRect(origin: CGPoint, size: CGSize, inside bounds: CGRect) -> CGRect {
    let maxX = max(bounds.minX, bounds.maxX - size.width)
    let maxY = max(bounds.minY, bounds.maxY - size.height)
    let x = min(max(origin.x, bounds.minX), maxX)
    let y = min(max(origin.y, bounds.minY), maxY)
    return CGRect(x: x, y: y, width: size.width, height: size.height)
}
