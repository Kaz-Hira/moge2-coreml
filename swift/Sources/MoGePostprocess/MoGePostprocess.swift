import Foundation

/// Known-FoV MoGe-2 post-processing without Core ML dependencies.
public enum MoGePostprocess {
    public struct Result {
        public let depth: [Float]
        public let shift: Float
    }
    public enum Failure: Error { case invalidInput, nonFiniteOptimization }
    public static func fovX(fx: Float, width: Int) -> Float {
        2 * atan(Float(width) / (2 * fx)) * 180 / .pi
    }
    public static func process(points: [Float], width: Int, height: Int,
                               metricScale: Float, mask: [Float]?, fovX: Float,
                               applyMask: Bool = true) throws -> Result {
        guard width > 0, height > 0, points.count == width * height * 3,
              mask == nil || mask!.count == width * height,
              fovX.isFinite, fovX > 0, fovX < 180, metricScale.isFinite, metricScale > 0 else {
            throw Failure.invalidInput
        }
        let a = Double(width) / Double(height)
        let sx = a / sqrt(1 + a*a), sy = 1 / sqrt(1 + a*a)
        // NumPy fov array and focal length are float32; LM accumulation is float64.
        let focal = Double(Float(sx) / tan(fovX / 2 * (.pi / 180)))
        var samples: [(Double, Double, Double, Double, Double)] = []
        for j in 0..<64 {
            let y = j * height / 64
            let v = Double(Float(-sy * Double(height-1) / Double(height) + 2 * sy * Double(y) / Double(height)))
            for i in 0..<64 {
                let x = i * width / 64, index = y * width + x
                if let mask, !(mask[index] > 0.5) { continue }
                let u = Double(Float(-sx * Double(width-1) / Double(width) + 2 * sx * Double(x) / Double(width)))
                samples.append((focal * Double(points[index*3]), focal * Double(points[index*3+1]), Double(points[index*3+2]), u, v))
            }
        }
        var shift = 0.0, damping = 0.0
        if samples.count >= 2 {
            for _ in 0..<200 {
                var cost = 0.0, grad = 0.0, curvature = 0.0
                for (x, y, z, u, v) in samples {
                    let den = z + shift
                    let rx = x / den - u, ry = y / den - v
                    guard rx.isFinite, ry.isFinite else { throw Failure.nonFiniteOptimization }
                    let jx = -x / (den*den), jy = -y / (den*den)
                    cost += rx*rx + ry*ry; grad += jx*rx + jy*ry; curvature += jx*jx + jy*jy
                }
                if curvature == 0 { break }
                let step = -grad / (curvature + damping), candidate = shift + step
                var newCost = 0.0
                for (x, y, z, u, v) in samples {
                    let rx = x / (z + candidate) - u, ry = y / (z + candidate) - v
                    newCost += rx*rx + ry*ry
                }
                if newCost.isFinite && newCost < cost {
                    shift = candidate; damping = max(damping / 10, 1e-12)
                    if (cost-newCost <= 1e-3*cost && curvature*step*step <= 1e-3*cost) || abs(step) < 1e-8*(1+abs(shift)) { break }
                } else {
                    damping = max(damping * 10, 1e-3)
                    if damping > 1e20 { break }
                }
            }
        }
        let s = Float(shift)
        let depth = (0..<width*height).map { i -> Float in
            let d = (points[i*3+2] + s) * metricScale
            if applyMask, let mask, !(mask[i] > 0.5 && d > 0) { return .infinity }
            return d
        }
        return Result(depth: depth, shift: s)
    }
}
