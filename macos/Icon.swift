// Draw each icon size from paths so packaging has no asset download.
import AppKit
import Foundation

let space = CGColorSpace(name: CGColorSpace.sRGB)!
func ink(_ rgb: Int, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: space, components: [CGFloat(rgb >> 16) / 255,
        CGFloat((rgb >> 8) & 255) / 255, CGFloat(rgb & 255) / 255, alpha])!
}
func icon(_ pixels: Int) -> Data {
    let c = CGContext(data: nil, width: pixels, height: pixels, bitsPerComponent: 8,
                      bytesPerRow: pixels * 4, space: space,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let scale = CGFloat(pixels) / 1024
    c.scaleBy(x: scale, y: scale)
    func gradient(_ path: CGPath, _ colors: [Int], _ start: CGPoint, _ end: CGPoint) {
        c.saveGState()
        c.addPath(path)
        c.clip()
        let g = CGGradient(colorsSpace: space, colors: colors.map { ink($0) } as CFArray, locations: nil)!
        c.drawLinearGradient(g, start: start, end: end, options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
        c.restoreGState()
    }
    let tile = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824),
                      cornerWidth: 189, cornerHeight: 189, transform: nil)
    c.saveGState()
    c.setShadow(offset: CGSize(width: 0, height: -9 * scale), blur: 18 * scale, color: ink(0x00201f, 0.40))
    c.addPath(tile)
    c.setFillColor(ink(0x103d35))
    c.fillPath()
    c.restoreGState()
    gradient(tile, [0x1e6358, 0x103d3a, 0x071f27], .init(x: 282, y: 910), .init(x: 696, y: 110))
    c.saveGState()
    c.addPath(tile)
    c.clip()
    c.setStrokeColor(ink(0x9fe9ce, 0.22))
    c.setLineWidth(6)
    c.addPath(tile)
    c.strokePath()
    func shard(_ y: CGFloat) -> CGPath {
        let p = CGMutablePath()
        p.move(to: CGPoint(x: 224, y: y - 14))
        p.addQuadCurve(to: CGPoint(x: 224, y: y + 14), control: CGPoint(x: 188, y: y))
        p.addLine(to: CGPoint(x: 485, y: y + 121))
        p.addQuadCurve(to: CGPoint(x: 539, y: y + 121), control: CGPoint(x: 512, y: y + 132))
        p.addLine(to: CGPoint(x: 800, y: y + 14))
        p.addQuadCurve(to: CGPoint(x: 800, y: y - 14), control: CGPoint(x: 836, y: y))
        p.addLine(to: CGPoint(x: 539, y: y - 134))
        p.addQuadCurve(to: CGPoint(x: 485, y: y - 134), control: CGPoint(x: 512, y: y - 146))
        p.closeSubpath()
        return p
    }
    for (i, palette) in [[0x6de5c9, 0x26877d, 0x225862], [0x8af2c8, 0x4bb99d, 0x377d82],
                         [0xb1f3d5, 0x67d5b8, 0x419d94]].enumerated() {
        let y = CGFloat(342 + i * 91)
        let plate = shard(y)
        c.saveGState()
        c.setShadow(offset: CGSize(width: 0, height: -20 * scale), blur: 14 * scale, color: ink(0x022c36, 0.69))
        c.addPath(plate)
        c.setFillColor(ink(palette[1]))
        c.fillPath()
        c.restoreGState()
        gradient(plate, palette, .init(x: 245, y: y + 35), .init(x: 795, y: y - 45))
        c.addPath(plate)
        c.setLineWidth(5)
        c.setStrokeColor(ink(0xd9ffed, 0.6))
        c.strokePath()
    }
    let moon = CGMutablePath()
    moon.move(to: .init(x: 523, y: 826))
    moon.addCurve(to: .init(x: 718, y: 608), control1: .init(x: 307, y: 813), control2: .init(x: 295, y: 403))
    moon.addCurve(to: .init(x: 523, y: 826), control1: .init(x: 558, y: 551), control2: .init(x: 433, y: 700))
    moon.closeSubpath()
    gradient(moon, [0xfff9d8, 0xffdb83], .init(x: 455, y: 782), .init(x: 528, y: 525))
    func star(_ x: CGFloat, _ y: CGFloat, _ r: CGFloat) {
        c.saveGState()
        c.translateBy(x: x, y: y)
        c.beginPath()
        c.move(to: CGPoint(x: 0, y: r))
        for _ in 0..<4 {
            c.addQuadCurve(to: CGPoint(x: -r, y: 0), control: .zero)
            c.rotate(by: .pi / 2)
        }
        c.closePath()
        c.setFillColor(ink(0xfff4c5))
        c.fillPath()
        c.restoreGState()
    }
    star(641, 753, 72)
    if pixels > 32 { star(743, 808, 21) }
    c.restoreGState()
    return NSBitmapImageRep(cgImage: c.makeImage()!).representation(using: .png, properties: [:])!
}
let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
for size in [16, 32, 128, 256, 512] {
    for factor in [1, 2] {
        let suffix = factor == 1 ? "" : "@2x"
        let name = "icon_\(size)x\(size)\(suffix).png"
        try icon(size * factor).write(to: directory.appendingPathComponent(name))
    }
}
