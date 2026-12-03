import Foundation
import CoreVideo
import Metal
import ScreenCore

// Student Model: a small network distilled from NR that enhances every captured
// frame at its native resolution in a few milliseconds (HDRNet-style).
//
// A guide network runs on a 480 px copy of the capture and predicts a bilateral
// grid of local affine colour transforms (one 3×4 matrix per grid cell and
// brightness bin, cells of about 32 px at 1080p). A per-pixel guide value picks
// the brightness bin, and the grid is sliced trilinearly and applied to the
// native pixels. The "refiner" variant also sees the Smooth Motion frame and
// adds a per-cell weight on its carried NR residual, so it can keep the
// teacher's detail where the residual is right and drop it where it is stale.
//
// Weights are trained offline (scripts/student) and loaded from
// ~/Library/Application Support/DLSS 5 - Apple Silicon/Student/student.safetensors.
// The layout is documented in scripts/student/README.md and must match
// scripts/student/model.py.

enum StudentFiles {
    static var directory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("DLSS 5 - Apple Silicon/Student", isDirectory: true)
    }
    static var defaultWeights: URL { directory.appendingPathComponent("student.safetensors") }
    /// The Student Model option is only offered when a weights file is installed.
    static var available: Bool { FileManager.default.fileExists(atPath: defaultWeights.path) }
}

/// Minimal reader for the safetensors format: an 8-byte little-endian header
/// length, a JSON header and raw little-endian tensor data.
struct SafeTensorsFile {
    let tensors: [String: (shape: [Int], values: [Float])]
    let metadata: [String: String]

    init(url: URL) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count >= 8 else { throw PortError.message("\(url.lastPathComponent) is not a safetensors file.") }
        let headerLength = data.prefix(8).enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * UInt64($1.offset)) }
        guard headerLength < 16 << 20, 8 + Int(headerLength) <= data.count,
            let header = try JSONSerialization.jsonObject(with: data.subdata(in: 8..<(8 + Int(headerLength)))) as? [String: Any] else {
            throw PortError.message("\(url.lastPathComponent) has an invalid safetensors header.")
        }
        let base = 8 + Int(headerLength)
        var tensors = [String: (shape: [Int], values: [Float])]()
        var metadata = [String: String]()
        for (name, value) in header {
            if name == "__metadata__" { metadata = value as? [String: String] ?? [:]; continue }
            guard let entry = value as? [String: Any], let dtype = entry["dtype"] as? String,
                let shape = entry["shape"] as? [Int], let offsets = entry["data_offsets"] as? [Int], offsets.count == 2,
                offsets[0] >= 0, offsets[0] <= offsets[1], base + offsets[1] <= data.count else {
                throw PortError.message("\(url.lastPathComponent): tensor \(name) has an invalid entry.")
            }
            let count = shape.reduce(1, *)
            let bytes = data.subdata(in: (base + offsets[0])..<(base + offsets[1]))
            let values: [Float]
            switch dtype {
            case "F32" where bytes.count == count * 4:
                values = bytes.withUnsafeBytes { raw in (0..<count).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) } }
            case "F16" where bytes.count == count * 2:
                values = bytes.withUnsafeBytes { raw in (0..<count).map { Float(Float16(bitPattern: UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)))) } }
            default:
                throw PortError.message("\(url.lastPathComponent): tensor \(name) must be F32 or F16 with a matching size.")
            }
            tensors[name] = (shape, values)
        }
        self.tensors = tensors; self.metadata = metadata
    }
}

/// The guide network and the full-resolution slice/apply pass on Metal.
/// Accessed serially; scratch memory is reused between frames.
final class StudentModel {
    static let format = "dlss5-student-bgrid"
    let variant: String
    let refiner: Bool
    let lowLongEdge: Int
    let bins: Int
    let coefficients: Int
    let residualScale: Float
    let description: String

    private struct Layer {
        let weights: MTLBuffer, bias: MTLBuffer
        let input: Int, output: Int, kernel: Int, stride: Int
    }
    private let device: MTLDevice
    private let downsample: MTLComputePipelineState
    private let convolution: MTLComputePipelineState
    private let average: MTLComputePipelineState
    private let dense: MTLComputePipelineState
    private let pack: MTLComputePipelineState
    private let apply: MTLComputePipelineState
    private let c1: Layer, c2: Layer, c3: Layer, l1: Layer, l2: Layer, g1: Layer, g2: Layer, head: Layer
    private let fc1: Layer, fc2: Layer
    private let guide: MTLBuffer

    private struct Scratch {
        let size: FrameSize
        let low: (Int, Int), d1: (Int, Int), d2: (Int, Int), d3: (Int, Int), e1: (Int, Int), e2: (Int, Int)
        let input: MTLBuffer, a1: MTLBuffer, a2: MTLBuffer, a3: MTLBuffer, b1: MTLBuffer, b2: MTLBuffer
        let h1: MTLBuffer, h2: MTLBuffer, mean: MTLBuffer, f1: MTLBuffer, f2: MTLBuffer, grid: MTLBuffer
        let textures: [MTLTexture]
    }
    private var scratch: Scratch?
    /// Diagnostics: 1 = guide network only, 2 = slice/apply only, 3 = both.
    var stages = 3

    init(url: URL, device: MTLDevice) throws {
        self.device = device
        let file = try SafeTensorsFile(url: url)
        let meta = file.metadata
        guard meta["format"] == Self.format, meta["version"] == "1" else {
            throw PortError.message("\(url.lastPathComponent) is not a version 1 \(Self.format) weights file.")
        }
        variant = meta["variant"] ?? "plain"
        refiner = variant == "refiner"
        lowLongEdge = Int(meta["lowres_long_edge"] ?? "") ?? 480
        bins = Int(meta["bins"] ?? "") ?? 8
        coefficients = refiner ? 16 : 12
        residualScale = Float(meta["residual_scale"] ?? "") ?? 4
        guard [3, 6].contains(Int(meta["input_channels"] ?? "") ?? (refiner ? 6 : 3)), (64...1024).contains(lowLongEdge),
            (1...32).contains(bins) else { throw PortError.message("\(url.lastPathComponent) has unsupported metadata.") }
        description = meta["description"] ?? variant

        func buffer(_ values: [Float]) throws -> MTLBuffer {
            guard let made = device.makeBuffer(bytes: values, length: max(4, values.count * 4), options: .storageModeShared) else {
                throw PortError.message("Could not allocate Student Model weights.")
            }
            return made
        }
        func tensor(_ name: String, _ shape: [Int]) throws -> [Float] {
            guard let entry = file.tensors[name] else { throw PortError.message("\(url.lastPathComponent) lacks tensor \(name).") }
            guard entry.shape == shape else {
                throw PortError.message("\(url.lastPathComponent): \(name) has shape \(entry.shape), expected \(shape).")
            }
            return entry.values
        }
        func layer(_ name: String, _ input: Int, _ output: Int, kernel: Int = 3, stride: Int = 1) throws -> Layer {
            Layer(weights: try buffer(tensor("\(name).weight", [output, input, kernel, kernel])),
                  bias: try buffer(tensor("\(name).bias", [output])), input: input, output: output, kernel: kernel, stride: stride)
        }
        func linear(_ name: String, _ input: Int, _ output: Int) throws -> Layer {
            Layer(weights: try buffer(tensor("\(name).weight", [output, input])),
                  bias: try buffer(tensor("\(name).bias", [output])), input: input, output: output, kernel: 1, stride: 1)
        }
        let channels = refiner ? 6 : 3
        c1 = try layer("c1", channels, 16, stride: 2); c2 = try layer("c2", 16, 32, stride: 2)
        c3 = try layer("c3", 32, 64, stride: 2)
        l1 = try layer("l1", 64, 64); l2 = try layer("l2", 64, 64)
        g1 = try layer("g1", 64, 64, stride: 2); g2 = try layer("g2", 64, 64, stride: 2)
        fc1 = try linear("fc1", 64, 64); fc2 = try linear("fc2", 64, 64)
        head = try layer("head", 64, bins * coefficients, kernel: 1)
        // Guide: colour matrix, 16-knot piecewise-linear curve per channel, channel mix.
        var parameters = try tensor("guide.ccm", [3, 3]) + tensor("guide.ccm_bias", [3])
        parameters += try tensor("guide.slopes", [3, 16])
        parameters += try tensor("guide.mix", [3]) + tensor("guide.mix_bias", [1])
        guide = try buffer(parameters)

        let library = try device.makeLibrary(source: Self.shaders, options: nil)
        func state(_ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
        }
        downsample = try state("studentDownsample"); convolution = try state("studentConvolution")
        average = try state("studentMean"); dense = try state("studentDense")
        pack = try state("studentPackGrid"); apply = try state("studentApply")
    }

    /// Spatial size after a 3×3 convolution with padding 1.
    private static func reduce(_ size: (Int, Int), _ stride: Int) -> (Int, Int) {
        ((size.0 - 1) / stride + 1, (size.1 - 1) / stride + 1)
    }

    /// Low-resolution input size; must match `lowres_size` in scripts/student/model.py.
    static func lowSize(_ size: FrameSize, longEdge: Int) -> (Int, Int) {
        let scale = Double(longEdge) / Double(max(size.width, size.height))
        return (max(8, Int((Double(size.width) * scale).rounded())), max(8, Int((Double(size.height) * scale).rounded())))
    }

    private func prepare(_ size: FrameSize) throws -> Scratch {
        if let scratch, scratch.size == size { return scratch }
        let low = Self.lowSize(size, longEdge: lowLongEdge)
        let d1 = Self.reduce(low, 2), d2 = Self.reduce(d1, 2), d3 = Self.reduce(d2, 2)
        let e1 = Self.reduce(d3, 2), e2 = Self.reduce(e1, 2)
        func buffer(_ count: Int) throws -> MTLBuffer {
            guard let made = device.makeBuffer(length: count * 4, options: .storageModePrivate) else {
                throw PortError.message("Could not allocate Student Model buffers.")
            }
            return made
        }
        let textures: [MTLTexture] = try (0..<4).map { _ in
            let descriptor = MTLTextureDescriptor()
            descriptor.textureType = .type3D; descriptor.pixelFormat = .rgba16Float
            descriptor.width = d3.0; descriptor.height = d3.1; descriptor.depth = bins
            descriptor.usage = [.shaderRead, .shaderWrite]; descriptor.storageMode = .private
            guard let texture = device.makeTexture(descriptor: descriptor) else {
                throw PortError.message("Could not allocate the Student Model grid.")
            }
            return texture
        }
        let made = Scratch(size: size, low: low, d1: d1, d2: d2, d3: d3, e1: e1, e2: e2,
            input: try buffer(c1.input * low.0 * low.1), a1: try buffer(16 * d1.0 * d1.1),
            a2: try buffer(32 * d2.0 * d2.1), a3: try buffer(64 * d3.0 * d3.1),
            b1: try buffer(64 * d3.0 * d3.1), b2: try buffer(64 * d3.0 * d3.1),
            h1: try buffer(64 * e1.0 * e1.1), h2: try buffer(64 * e2.0 * e2.1),
            mean: try buffer(64), f1: try buffer(64), f2: try buffer(64),
            grid: try buffer(head.output * d3.0 * d3.1), textures: textures)
        scratch = made
        return made
    }

    private struct ConvolutionParameters {
        var inputWidth: UInt32, inputHeight: UInt32, inputChannels: UInt32
        var outputWidth: UInt32, outputHeight: UInt32, outputChannels: UInt32
        var stride: UInt32, kernel: UInt32, relu: UInt32, add: UInt32
    }

    /// Encode the whole student pass. `smooth` is required by the refiner variant.
    func encode(_ command: MTLCommandBuffer, original: MTLTexture, smooth: MTLTexture?, output: MTLTexture, split: Float) throws {
        let s = try prepare(FrameSize(original.width, original.height))
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw PortError.message("Could not create the Metal compute encoder.")
        }
        let source = smooth ?? original
        if stages & 1 != 0 {
        encoder.setComputePipelineState(downsample)
        encoder.setTexture(original, index: 0); encoder.setTexture(source, index: 1)
        encoder.setBuffer(s.input, offset: 0, index: 0)
        var down: [UInt32] = [UInt32(s.low.0), UInt32(s.low.1), refiner ? 1 : 0, 0]
        encoder.setBytes(&down, length: 16, index: 1)
        var scale = residualScale
        encoder.setBytes(&scale, length: 4, index: 2)
        encoder.dispatchThreads(MTLSize(width: s.low.0, height: s.low.1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        func conv(_ layer: Layer, _ input: MTLBuffer, _ inSize: (Int, Int), _ output: MTLBuffer, _ outSize: (Int, Int),
                  relu: Bool, add: MTLBuffer? = nil) {
            encoder.memoryBarrier(scope: .buffers)
            encoder.setComputePipelineState(convolution)
            encoder.setBuffer(input, offset: 0, index: 0); encoder.setBuffer(output, offset: 0, index: 1)
            encoder.setBuffer(layer.weights, offset: 0, index: 2); encoder.setBuffer(layer.bias, offset: 0, index: 3)
            encoder.setBuffer(add ?? layer.bias, offset: 0, index: 4)
            var p = ConvolutionParameters(inputWidth: UInt32(inSize.0), inputHeight: UInt32(inSize.1),
                inputChannels: UInt32(layer.input), outputWidth: UInt32(outSize.0), outputHeight: UInt32(outSize.1),
                outputChannels: UInt32(layer.output), stride: UInt32(layer.stride), kernel: UInt32(layer.kernel),
                relu: relu ? 1 : 0, add: add == nil ? 0 : 1)
            encoder.setBytes(&p, length: MemoryLayout<ConvolutionParameters>.stride, index: 5)
            // Every layer has a multiple of four output channels; each thread computes four.
            encoder.dispatchThreads(MTLSize(width: outSize.0, height: outSize.1, depth: layer.output / 4),
                                    threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 2))
        }
        func fc(_ layer: Layer, _ input: MTLBuffer, _ output: MTLBuffer, relu: Bool) {
            encoder.memoryBarrier(scope: .buffers)
            encoder.setComputePipelineState(dense)
            encoder.setBuffer(input, offset: 0, index: 0); encoder.setBuffer(output, offset: 0, index: 1)
            encoder.setBuffer(layer.weights, offset: 0, index: 2); encoder.setBuffer(layer.bias, offset: 0, index: 3)
            var p: [UInt32] = [UInt32(layer.input), UInt32(layer.output), relu ? 1 : 0]
            encoder.setBytes(&p, length: 12, index: 4)
            encoder.dispatchThreads(MTLSize(width: layer.output, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
        conv(c1, s.input, s.low, s.a1, s.d1, relu: true)
        conv(c2, s.a1, s.d1, s.a2, s.d2, relu: true)
        conv(c3, s.a2, s.d2, s.a3, s.d3, relu: true)
        // Global path: two more stride-2 layers, a spatial mean and two dense layers.
        conv(g1, s.a3, s.d3, s.h1, s.e1, relu: true)
        conv(g2, s.h1, s.e1, s.h2, s.e2, relu: true)
        encoder.memoryBarrier(scope: .buffers)
        encoder.setComputePipelineState(average)
        encoder.setBuffer(s.h2, offset: 0, index: 0); encoder.setBuffer(s.mean, offset: 0, index: 1)
        var meanParameters: [UInt32] = [UInt32(s.e2.0 * s.e2.1), 64]
        encoder.setBytes(&meanParameters, length: 8, index: 2)
        encoder.dispatchThreads(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        fc(fc1, s.mean, s.f1, relu: true)
        fc(fc2, s.f1, s.f2, relu: false)
        // Local path, fused with the global features: relu(l2(relu(l1(x))) + global).
        conv(l1, s.a3, s.d3, s.b1, s.d3, relu: true)
        conv(l2, s.b1, s.d3, s.b2, s.d3, relu: true, add: s.f2)
        conv(head, s.b2, s.d3, s.grid, s.d3, relu: false)
        encoder.memoryBarrier(scope: .buffers)
        encoder.setComputePipelineState(pack)
        encoder.setBuffer(s.grid, offset: 0, index: 0)
        var packParameters: [UInt32] = [UInt32(s.d3.0), UInt32(s.d3.1), UInt32(bins), UInt32(coefficients / 4)]
        encoder.setBytes(&packParameters, length: 16, index: 1)
        for (index, texture) in s.textures.enumerated() { encoder.setTexture(texture, index: index) }
        encoder.dispatchThreads(MTLSize(width: s.d3.0, height: s.d3.1, depth: bins),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        encoder.memoryBarrier(scope: .textures)
        }
        if stages & 2 != 0 {
        encoder.setComputePipelineState(apply)
        encoder.setTexture(original, index: 0); encoder.setTexture(source, index: 1)
        for (index, texture) in s.textures.enumerated() { encoder.setTexture(texture, index: 2 + index) }
        encoder.setTexture(output, index: 6)
        encoder.setBuffer(guide, offset: 0, index: 0)
        var applyParameters: [Float] = [split, refiner ? 1 : 0]
        encoder.setBytes(&applyParameters, length: 8, index: 1)
        encoder.dispatchThreads(MTLSize(width: output.width, height: output.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }
        encoder.endEncoding()
    }

    static let shaders = """
    #include <metal_stdlib>
    using namespace metal;

    // Adaptive average pooling of the capture (and, for the refiner, the scaled
    // Smooth Motion residual) to the guide network's input, channel-major.
    kernel void studentDownsample(texture2d<float, access::read> original [[texture(0)]],
                                  texture2d<float, access::read> smooth [[texture(1)]],
                                  device float *output [[buffer(0)]],
                                  constant uint3 &size [[buffer(1)]],
                                  constant float &residualScale [[buffer(2)]],
                                  uint2 p [[thread_position_in_grid]]) {
        uint width = size.x, height = size.y;
        if (p.x >= width || p.y >= height) return;
        uint W = original.get_width(), H = original.get_height();
        uint x0 = (p.x * W) / width, x1 = ((p.x + 1) * W + width - 1) / width;
        uint y0 = (p.y * H) / height, y1 = ((p.y + 1) * H + height - 1) / height;
        float3 sum = 0, residual = 0;
        for (uint y = y0; y < y1; y++) for (uint x = x0; x < x1; x++) {
            float3 c = original.read(uint2(x, y)).rgb;
            sum += c;
            if (size.z) residual += smooth.read(uint2(x, y)).rgb - c;
        }
        float n = float((x1 - x0) * (y1 - y0));
        uint plane = width * height, i = p.y * width + p.x;
        for (uint c = 0; c < 3; c++) output[c * plane + i] = sum[c] / n;
        if (size.z) for (uint c = 0; c < 3; c++) output[(3 + c) * plane + i] = residual[c] / n * residualScale;
    }

    struct ConvolutionParameters {
        uint inputWidth, inputHeight, inputChannels, outputWidth, outputHeight, outputChannels;
        uint stride, size, relu, add;
    };

    // Zero-padded k×k convolution (k = 1 or 3), channel-major float buffers.
    // Each thread computes four consecutive output channels and reuses its input reads.
    kernel void studentConvolution(device const float *input [[buffer(0)]],
                                   device float *output [[buffer(1)]],
                                   device const float *weights [[buffer(2)]],
                                   device const float *bias [[buffer(3)]],
                                   device const float *add [[buffer(4)]],
                                   constant ConvolutionParameters &p [[buffer(5)]],
                                   uint3 g [[thread_position_in_grid]]) {
        uint o = g.z * 4;
        if (g.x >= p.outputWidth || g.y >= p.outputHeight || o >= p.outputChannels) return;
        int pad = int(p.size) / 2;
        int ox = int(g.x * p.stride) - pad, oy = int(g.y * p.stride) - pad;
        float4 sum = float4(bias[o], bias[o + 1], bias[o + 2], bias[o + 3]);
        uint plane = p.inputWidth * p.inputHeight, taps = p.size * p.size, filter = p.inputChannels * taps;
        for (uint c = 0; c < p.inputChannels; c++) {
            device const float *source = input + c * plane;
            device const float *w = weights + o * filter + c * taps;
            for (uint ky = 0; ky < p.size; ky++) {
                int y = oy + int(ky);
                if (y < 0 || y >= int(p.inputHeight)) continue;
                for (uint kx = 0; kx < p.size; kx++) {
                    int x = ox + int(kx);
                    if (x < 0 || x >= int(p.inputWidth)) continue;
                    float v = source[y * int(p.inputWidth) + x];
                    uint t = ky * p.size + kx;
                    sum += v * float4(w[t], w[filter + t], w[2 * filter + t], w[3 * filter + t]);
                }
            }
        }
        if (p.add) sum += float4(add[o], add[o + 1], add[o + 2], add[o + 3]);
        if (p.relu) sum = max(sum, 0.0f);
        uint area = p.outputWidth * p.outputHeight, i = g.y * p.outputWidth + g.x;
        for (uint j = 0; j < 4; j++) output[(o + j) * area + i] = sum[j];
    }

    kernel void studentMean(device const float *input [[buffer(0)]], device float *output [[buffer(1)]],
                            constant uint2 &p [[buffer(2)]], uint c [[thread_position_in_grid]]) {
        if (c >= p.y) return;
        float sum = 0;
        for (uint i = 0; i < p.x; i++) sum += input[c * p.x + i];
        output[c] = sum / float(p.x);
    }

    kernel void studentDense(device const float *input [[buffer(0)]], device float *output [[buffer(1)]],
                             device const float *weights [[buffer(2)]], device const float *bias [[buffer(3)]],
                             constant uint3 &p [[buffer(4)]], uint o [[thread_position_in_grid]]) {
        if (o >= p.y) return;
        float sum = bias[o];
        for (uint i = 0; i < p.x; i++) sum += weights[o * p.x + i] * input[i];
        output[o] = p.z ? max(sum, 0.0f) : sum;
    }

    // Head output [coefficient][bin][y][x] → 3D textures of four coefficients each.
    kernel void studentPackGrid(device const float *grid [[buffer(0)]], constant uint4 &p [[buffer(1)]],
                                texture3d<half, access::write> t0 [[texture(0)]],
                                texture3d<half, access::write> t1 [[texture(1)]],
                                texture3d<half, access::write> t2 [[texture(2)]],
                                texture3d<half, access::write> t3 [[texture(3)]],
                                uint3 g [[thread_position_in_grid]]) {
        uint width = p.x, height = p.y, bins = p.z;
        if (g.x >= width || g.y >= height || g.z >= bins) return;
        uint plane = width * height, cell = g.y * width + g.x;
        for (uint q = 0; q < p.w; q++) {
            float4 v;
            for (uint j = 0; j < 4; j++) v[j] = grid[((4 * q + j) * bins + g.z) * plane + cell];
            half4 h = half4(v);
            if (q == 0) t0.write(h, g); else if (q == 1) t1.write(h, g); else if (q == 2) t2.write(h, g); else t3.write(h, g);
        }
    }

    constexpr sampler gridSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    // Guide value per pixel, trilinear slice of the grid and the local affine transform.
    kernel void studentApply(texture2d<float, access::read> original [[texture(0)]],
                             texture2d<float, access::read> smooth [[texture(1)]],
                             texture3d<float, access::sample> t0 [[texture(2)]],
                             texture3d<float, access::sample> t1 [[texture(3)]],
                             texture3d<float, access::sample> t2 [[texture(4)]],
                             texture3d<float, access::sample> t3 [[texture(5)]],
                             texture2d<float, access::write> output [[texture(6)]],
                             device const float *guide [[buffer(0)]],
                             constant float2 &p [[buffer(1)]],
                             uint2 pixel [[thread_position_in_grid]]) {
        uint W = output.get_width(), H = output.get_height();
        if (pixel.x >= W || pixel.y >= H) return;
        float3 rgb = original.read(pixel).rgb;
        float split = p.x;
        float2 uv = (float2(pixel) + 0.5f) / float2(W, H);
        float3 color = rgb;
        if (uv.x >= split) {
            float3 v = float3(dot(float3(guide[0], guide[1], guide[2]), rgb) + guide[9],
                              dot(float3(guide[3], guide[4], guide[5]), rgb) + guide[10],
                              dot(float3(guide[6], guide[7], guide[8]), rgb) + guide[11]);
            float3 curve = 0;
            for (uint k = 0; k < 16; k++) {
                float3 knot = max(v - float(k) / 16.0f, 0.0f);
                curve += float3(guide[12 + k], guide[28 + k], guide[44 + k]) * knot;
            }
            float z = clamp(dot(float3(guide[60], guide[61], guide[62]), curve) + guide[63], 0.0f, 1.0f);
            float3 coordinate = float3(uv, z);
            float4 r = t0.sample(gridSampler, coordinate), g = t1.sample(gridSampler, coordinate), b = t2.sample(gridSampler, coordinate);
            color = rgb + float3(dot(r.xyz, rgb) + r.w, dot(g.xyz, rgb) + g.w, dot(b.xyz, rgb) + b.w);
            if (p.y > 0) color += t3.sample(gridSampler, coordinate).xyz * (smooth.read(pixel).rgb - rgb);
            color = clamp(color, 0.0f, 1.0f);
        }
        if (split > 0 && split < 1 && abs(float(pixel.x) - split * W) < 1) color = float3(0.35, 0.9, 0.7);
        output.write(float4(color, 1), pixel);
    }
    """
}

/// Loads the installed weights on first use (and again when the file changes)
/// and runs the student on each capture RenderEngine presents.
final class StudentRuntime {
    private let surfaces: MetalFrames
    private var model: StudentModel?
    private var loaded: (url: URL, modified: Date?)?
    /// Diagnostics point this at another file.
    var weightsURL = StudentFiles.defaultWeights
    /// Diagnostics: runs, GPU seconds and wall seconds of the student pass.
    private(set) var profile = (count: 0, gpu: 0.0, wall: 0.0)
    func resetProfile() { profile = (0, 0, 0) }

    init(surfaces: MetalFrames) { self.surfaces = surfaces }

    /// The loaded model, or nil when no weights file is installed. A file that
    /// exists but cannot be used is an error, so a broken install is visible.
    func current() throws -> StudentModel? {
        let modified = (try? FileManager.default.attributesOfItem(atPath: weightsURL.path))?[.modificationDate] as? Date
        guard FileManager.default.fileExists(atPath: weightsURL.path) else { model = nil; loaded = nil; return nil }
        if let model, let loaded, loaded.url == weightsURL, loaded.modified == modified { return model }
        model = nil; loaded = nil
        do {
            let next = try StudentModel(url: weightsURL, device: surfaces.device)
            model = next; loaded = (weightsURL, modified)
            return next
        } catch {
            throw PortError.message("Student Model weights at \(weightsURL.path) could not be used: \(error.localizedDescription) Turn Student Model off or install a valid file.")
        }
    }

    /// Enhance `original`; the refiner variant also reads `smooth`, the Smooth
    /// Motion frame for the same capture. Without weights `smooth` comes back as is.
    func enhance(original: CVPixelBuffer, smooth: CVPixelBuffer, split: Float) async throws -> CVPixelBuffer {
        guard let model = try current() else { return smooth }
        let size = FrameSize(CVPixelBufferGetWidth(original), CVPixelBufferGetHeight(original))
        let output = try surfaces.allocate(size)
        let (originalWrapper, originalTexture) = try surfaces.texture(original)
        let (smoothWrapper, smoothTexture) = try surfaces.texture(smooth)
        let (outputWrapper, outputTexture) = try surfaces.texture(output)
        guard let command = surfaces.queue.makeCommandBuffer() else {
            throw PortError.message("Could not create the Metal command buffer.")
        }
        try model.encode(command, original: originalTexture, smooth: smoothTexture, output: outputTexture, split: split)
        let retained = RetainedMetalResources(buffers: [original, smooth, output],
                                              textures: [originalWrapper, smoothWrapper, outputWrapper])
        let began = ProcessInfo.processInfo.systemUptime
        let gpu: Double = try await withCheckedThrowingContinuation { continuation in
            command.addCompletedHandler { completed in
                withExtendedLifetime(retained) {
                    if let error = completed.error { continuation.resume(throwing: error) }
                    else { continuation.resume(returning: completed.gpuEndTime - completed.gpuStartTime) }
                }
            }
            command.commit()
        }
        profile = (profile.count + 1, profile.gpu + gpu, profile.wall + ProcessInfo.processInfo.systemUptime - began)
        return output
    }
}
