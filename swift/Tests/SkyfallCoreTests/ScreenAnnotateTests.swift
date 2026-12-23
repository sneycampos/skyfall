import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
@testable import SkyfallCore

@Suite struct ScreenAnnotateTests {
    private func solidWhiteJPEG(width: Int, height: Int) throws -> Data {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let context = try #require(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try #require(context.makeImage())
        let data = NSMutableData()
        let dest = try #require(CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
        #expect(CGImageDestinationFinalize(dest))
        return data as Data
    }

    private func decodeImage(_ data: Data) throws -> CGImage {
        let source = try #require(CGImageSourceCreateWithData(data as CFData, nil))
        return try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
    }

    /// Count non-white pixels inside a top-left-origin pixel rect of `image`.
    private func nonWhitePixels(in image: CGImage, topLeftRect: CGRect) throws -> Int {
        let width = image.width
        let height = image.height
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let context = try #require(CGContext(
            data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let minX = max(0, Int(topLeftRect.minX))
        let maxX = min(width, Int(topLeftRect.maxX))
        let minY = max(0, Int(topLeftRect.minY))
        let maxY = min(height, Int(topLeftRect.maxY))
        var count = 0
        for y in minY..<maxY {
            for x in minX..<maxX {
                let idx = (y * width + x) * 4
                let r = bytes[idx], g = bytes[idx + 1], b = bytes[idx + 2]
                if r < 235 || g < 235 || b < 235 { count += 1 }
            }
        }
        return count
    }

    @Test("Produces valid JPEG and preserves dimensions at Retina 2x mapping top-left AX coords")
    func retinaMapping() throws {
        // Window frame in AX points: origin (100, 200), size 300x200.
        // Retina 2x screenshot: 600x400 pixels.
        let windowFrame = CGRect(x: 100, y: 200, width: 300, height: 200)
        let jpeg = try solidWhiteJPEG(width: 600, height: 400)
        // Control in the TOP-LEFT quadrant in AX coords.
        let button = Element(
            id: "e1", role: "AXButton", label: "Save",
            x: 120, y: 220, width: 80, height: 30, enabled: true
        )
        let result = try #require(annotateWindowJPEG(jpeg, elements: [button], windowFrame: windowFrame))
        #expect(result.markedCount == 1)

        let decoded = try decodeImage(result.data)
        #expect(decoded.width == 600)
        #expect(decoded.height == 400)

        // Expected 2x pixel box (top-left origin): x=[40, 200], y=[40, 100].
        let topLeftInk = try nonWhitePixels(in: decoded, topLeftRect: CGRect(x: 30, y: 10, width: 190, height: 110))
        let bottomRightInk = try nonWhitePixels(in: decoded, topLeftRect: CGRect(x: 350, y: 250, width: 240, height: 140))
        #expect(topLeftInk > 200)
        #expect(bottomRightInk == 0)
    }

    @Test("Filters empty ids, zero-size, offscreen, non-finite, and >85% background containers")
    func filtering() throws {
        let windowFrame = CGRect(x: 0, y: 0, width: 400, height: 300)
        let jpeg = try solidWhiteJPEG(width: 400, height: 300)
        let elements = [
            Element(id: "", role: "AXButton", label: "No ID", x: 10, y: 10, width: 40, height: 20, enabled: true),
            Element(id: "e1", role: "AXButton", label: "Zero", x: 10, y: 10, width: 0, height: 20, enabled: true),
            Element(id: "e2", role: "AXButton", label: "Offscreen", x: 500, y: 10, width: 40, height: 20, enabled: true),
            Element(id: "e3", role: "AXButton", label: "NaN", x: .nan, y: 10, width: 40, height: 20, enabled: true),
            Element(id: "e4", role: "AXGroup", label: "Huge BG", x: 0, y: 0, width: 390, height: 290, enabled: true),
            Element(id: "e5", role: "AXButton", label: "Valid", x: 20, y: 40, width: 80, height: 30, enabled: true),
        ]
        let result = try #require(annotateWindowJPEG(jpeg, elements: elements, windowFrame: windowFrame))
        #expect(result.markedCount == 1)
        let decoded = try decodeImage(result.data)
        let ink = try nonWhitePixels(in: decoded, topLeftRect: CGRect(x: 0, y: 0, width: 400, height: 300))
        #expect(ink > 50)
    }

    @Test("Caps marks on huge windows at 90 controls")
    func capsMarks() throws {
        let windowFrame = CGRect(x: 0, y: 0, width: 1000, height: 800)
        let jpeg = try solidWhiteJPEG(width: 1000, height: 800)
        let elements = (0..<130).map { (i: Int) -> Element in
            let x = Double((i % 10) * 90 + 10)
            let y = Double((i / 10) * 55 + 10)
            return Element(
                id: "e\(i + 1)", role: "AXButton", label: "B\(i)",
                x: x, y: y, width: 70, height: 30, enabled: true
            )
        }
        let result = try #require(annotateWindowJPEG(jpeg, elements: elements, windowFrame: windowFrame))
        #expect(result.markedCount == 90)
    }

    @Test("Malformed JPEG or invalid window frame returns nil")
    func invalidInputs() throws {
        let validJPEG = try solidWhiteJPEG(width: 200, height: 100)
        let validFrame = CGRect(x: 0, y: 0, width: 200, height: 100)
        let button = Element(id: "e1", role: "AXButton", label: "OK", x: 10, y: 10, width: 50, height: 25, enabled: true)

        #expect(annotateWindowJPEG(Data(), elements: [button], windowFrame: validFrame) == nil)
        #expect(annotateWindowJPEG(Data("not a jpeg".utf8), elements: [button], windowFrame: validFrame) == nil)
        #expect(annotateWindowJPEG(validJPEG, elements: [button], windowFrame: .zero) == nil)
        #expect(annotateWindowJPEG(validJPEG, elements: [button], windowFrame: CGRect(x: 0, y: 0, width: -10, height: 100)) == nil)
    }

    @Test("markableElements matches agentListing controls")
    func markableMatchesListing() {
        let reading = WindowReading(items: [
            .control(Element(id: "", role: "AXWebArea", label: "Shop", x: 0, y: 0, width: 400, height: 400, enabled: true)),
            .control(Element(id: "", role: "AXHeading", label: "Results", x: 0, y: 0, width: 100, height: 20, enabled: true)),
            .text("Blue mug"),
            .control(Element(id: "", role: "AXLink", label: "Blue mug", x: 0, y: 30, width: 100, height: 20, enabled: true)),
            .control(Element(id: "", role: "AXRow", label: "Row", x: 0, y: 60, width: 100, height: 20, enabled: true)),
            .control(Element(id: "", role: "AXCell", label: "Row", x: 0, y: 60, width: 100, height: 20, enabled: true)),
            .control(Element(id: "", role: "AXButton", label: "Buy", x: 0, y: 90, width: 80, height: 24, enabled: true)),
        ])
        let markable = markableElements(from: reading)
        #expect(markable.map(\.label) == ["Blue mug", "Row", "Buy"])
    }
}
