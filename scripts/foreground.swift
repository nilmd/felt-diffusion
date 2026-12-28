// Local foreground extraction using Apple Vision. Requires macOS 14+ and Swift.
import Foundation
import CoreImage
import CoreGraphics
import Vision

enum ForegroundError: Error, LocalizedError {
    case usage, unreadableImage, noForeground, invalidSelection, outputExists, unsupportedOS
    var errorDescription: String? {
        switch self {
        case .usage: return "Usage: swift scripts/foreground.swift input.jpg output.png [all|1,2,...]"
        case .unreadableImage: return "Cannot read the input image."
        case .noForeground: return "Vision found no foreground instances."
        case .invalidSelection: return "Invalid foreground instance selection."
        case .outputExists: return "Output already exists; choose a different PNG path."
        case .unsupportedOS: return "Foreground instance masks require macOS 14 or newer."
        }
    }
}

@available(macOS 14.0, *)
func run() throws {
    let args = CommandLine.arguments
    guard args.count == 3 || args.count == 4 else { throw ForegroundError.usage }
    let input = URL(fileURLWithPath: args[1])
    let output = URL(fileURLWithPath: args[2])
    guard output.pathExtension.lowercased() == "png" else { throw ForegroundError.usage }
    guard !FileManager.default.fileExists(atPath: output.path) else { throw ForegroundError.outputExists }
    // Normalize EXIF orientation before requesting a mask.
    guard let source = CIImage(contentsOf: input, options: [.applyOrientationProperty: true])
    else { throw ForegroundError.unreadableImage }
    let handler = VNImageRequestHandler(ciImage: source, options: [:])
    let request = VNGenerateForegroundInstanceMaskRequest()
    let started = Date()
    try handler.perform([request])
    guard let observation = request.results?.first, !observation.allInstances.isEmpty
    else { throw ForegroundError.noForeground }
    let available = observation.allInstances
    print("Foreground instances: \(Array(available))")
    let selection: IndexSet
    if args.count == 3 || args[3] == "all" {
        selection = available
    } else {
        let parts = args[3].split(separator: ",", omittingEmptySubsequences: false)
        let values = parts.compactMap { Int($0) }
        guard !values.isEmpty, values.count == parts.count,
              values.allSatisfy({ $0 > 0 && available.contains($0) })
        else { throw ForegroundError.invalidSelection }
        selection = IndexSet(values)
    }
    let masked = try observation.generateMaskedImage(
        ofInstances: selection, from: handler, croppedToInstancesExtent: false)
    let image = CIImage(cvPixelBuffer: masked)
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
        throw ForegroundError.unreadableImage
    }
    let context = CIContext()
    try context.writePNGRepresentation(of: image, to: output, format: .RGBA8, colorSpace: colorSpace)
    print("Selected: \(Array(selection)); seconds: \(String(format: "%.3f", Date().timeIntervalSince(started)))")
    print("Saved: \(output.path)")
}

do {
    if #available(macOS 14.0, *) {
        try run()
    } else {
        throw ForegroundError.unsupportedOS
    }
} catch {
    FileHandle.standardError.write(Data("Foreground extraction failed: \(error.localizedDescription)\n".utf8))
    exit(1)
}
