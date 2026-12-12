import AppKit
import CoreGraphics
import Foundation

// Generate a 1024x1024 Apple-style macOS icon:
// Pure Apple white squircle + Clean recognizable Arc'teryx-style skeletal fish
// in a dynamic "Koi Leaping the Dragon Gate" upward-surging posture (鲤鱼跃龙门清晰鱼骨姿态).
let outPath = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "/tmp/lkvf_icon_1024.png"
let size: CGFloat = 1024

let colorSpace = CGColorSpaceCreateDeviceRGB()
guard let ctx = CGContext(
    data: nil,
    width: Int(size),
    height: Int(size),
    bitsPerComponent: 8,
    bytesPerRow: 0,
    space: colorSpace,
    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
) else {
    fatalError("Failed to create CGContext")
}

ctx.clear(CGRect(x: 0, y: 0, width: size, height: size))

// macOS squircle
let inset: CGFloat = 96
let rect = CGRect(x: inset, y: inset, width: size - inset * 2, height: size - inset * 2)
let radius: CGFloat = 188
let squircle = CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil)

ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -18), blur: 36, color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.20))
ctx.addPath(squircle)
ctx.setFillColor(CGColor(red: 0.995, green: 0.995, blue: 1.0, alpha: 1.0))
ctx.fillPath()
ctx.restoreGState()

ctx.saveGState()
ctx.addPath(squircle)
ctx.clip()
let bgColors = [
    CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0),
    CGColor(red: 0.948, green: 0.955, blue: 0.970, alpha: 1.0),
] as CFArray
if let grad = CGGradient(colorsSpace: colorSpace, colors: bgColors, locations: [0.0, 1.0]) {
    ctx.drawLinearGradient(grad, start: CGPoint(x: size / 2, y: size - inset), end: CGPoint(x: size / 2, y: inset), options: [])
}
ctx.restoreGState()

ctx.addPath(squircle)
ctx.setStrokeColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.08))
ctx.setLineWidth(6)
ctx.strokePath()

// Map 0..100 SVG space (y-down) into squircle-centered CoreGraphics space (y-up)
let pad: CGFloat = 152
let span: CGFloat = size - pad * 2
func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
    return CGPoint(x: pad + (x / 100.0) * span, y: size - (pad + (y / 100.0) * span))
}
func sw(_ w: CGFloat) -> CGFloat {
    return (w / 100.0) * span
}

ctx.saveGState()
let ink = CGColor(red: 0.105, green: 0.11, blue: 0.13, alpha: 1.0)
ctx.setStrokeColor(ink)
ctx.setFillColor(ink)
ctx.setLineCap(.round)
ctx.setLineJoin(.round)

func stroke(_ width: CGFloat, _ build: (CGMutablePath) -> Void) {
    let p = CGMutablePath()
    build(p)
    ctx.setLineWidth(sw(width))
    ctx.addPath(p)
    ctx.strokePath()
}

// 1. Graceful Leaping Koi S-Spine (鲤鱼跃龙门姿态：左下起势，中部昂扬向上反弓，直冲右上至鳃弧)
stroke(3.6) { p in
    p.move(to: pt(24, 77))
    p.addCurve(to: pt(61, 30), control1: pt(24, 53), control2: pt(41, 36))
}

// 2. Clean Recognizable Skeletal Fish Head tilted upward-right (昂首跃龙门鱼头，清晰辨识)
stroke(3.4) { p in
    // Upper arched head crest -> snout at (84, 15)
    p.move(to: pt(58, 20))
    p.addQuadCurve(to: pt(84, 15), control: pt(72, 11))
    // Lower jaw curving back to gill base (69, 36)
    p.addQuadCurve(to: pt(69, 36), control: pt(80, 29))
    // Gill arch connecting brow to jaw
    p.move(to: pt(58, 20))
    p.addQuadCurve(to: pt(69, 36), control: pt(60, 30))
}

// Crisp hollow eye ring
stroke(2.4) { p in
    let r = sw(2.4)
    let c = pt(71, 21.5)
    p.addEllipse(in: CGRect(x: c.x - r, y: c.y - r, width: r * 2, height: r * 2))
}

// Subtle koi whisker flowing gracefully off the snout
stroke(1.9) { p in
    p.move(to: pt(82, 19))
    p.addQuadCurve(to: pt(89, 29), control: pt(89, 22))
}

// 3. Connected Swept-Back Ribs Following the Leaping Arc (清晰连贯的鱼骨架，顺腾空弧线自然舒展)
let ribs: [(CGFloat, (CGFloat, CGFloat), (CGFloat, CGFloat), (CGFloat, CGFloat), (CGFloat, CGFloat), (CGFloat, CGFloat))] = [
    // (strokeW, spinePt, upperCtrl, upperTip, lowerCtrl, lowerTip)
    (2.8, (56, 33), (47, 25), (37, 21), (61, 42), (62, 53)),
    (2.6, (48, 39), (38, 32), (28, 29), (53, 49), (53, 60)),
    (2.4, (40, 46), (30, 41), (21, 40), (45, 56), (45, 65)),
    (2.2, (33, 55), (25, 51), (17, 52), (37, 63), (38, 70)),
    (2.0, (28, 65), (21, 63), (15, 64), (32, 71), (34, 75)),
]
for r in ribs {
    stroke(r.0) { p in
        p.move(to: pt(r.1.0, r.1.1))
        p.addQuadCurve(to: pt(r.3.0, r.3.1), control: pt(r.2.0, r.2.1))
        p.move(to: pt(r.1.0, r.1.1))
        p.addQuadCurve(to: pt(r.5.0, r.5.1), control: pt(r.4.0, r.4.1))
    }
}

// 4. Clean Dorsal Crest Arc sweeping above the upper rib tips
stroke(1.9) { p in
    p.move(to: pt(47, 17))
    p.addQuadCurve(to: pt(21, 35), control: pt(30, 19))
}

// 5. Sweeping Forked Koi Tail kicking off from bottom-left (跃水双叉大尾鳍)
stroke(3.2) { p in
    p.move(to: pt(24, 77))
    p.addQuadCurve(to: pt(9, 68), control: pt(15, 76))
    p.move(to: pt(24, 77))
    p.addQuadCurve(to: pt(37, 90), control: pt(24, 88))
}
// Inner tail fin rays
stroke(1.8) { p in
    p.move(to: pt(23, 78))
    p.addLine(to: pt(12, 79))
    p.move(to: pt(24, 78))
    p.addLine(to: pt(17, 87))
    p.move(to: pt(25, 78))
    p.addLine(to: pt(25, 90))
}

ctx.restoreGState()

guard let cgImage = ctx.makeImage() else {
    fatalError("Failed to create CGImage")
}
let rep = NSBitmapImageRep(cgImage: cgImage)
guard let pngData = rep.representation(using: .png, properties: [:]) else {
    fatalError("Failed to encode PNG")
}
try pngData.write(to: URL(fileURLWithPath: outPath))
print("Generated Leaping Koi skeletal icon PNG: \(outPath)")
