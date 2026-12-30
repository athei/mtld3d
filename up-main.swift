// Metal compiles a loop wrong whose count comes from a buffer and whose body
// picks between a constant and a buffer element by the index.
//
// Build and run:  xcrun swiftc main.swift -o repro && ./repro

import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
print("\(device.name), macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")

// `loop` and `last` give the same result: only the last round of the loop counts.
let source = """
    #include <metal_stdlib>
    using namespace metal;
    static int pick(int i, constant int4 *table) {
        return i == 1 || i == 3 || i == 5 ? 1000 : table[i].x;
    }
    kernel void loop(constant int4 *table [[buffer(0)]],
                     constant int3 &range [[buffer(1)]],
                     device int &output [[buffer(2)]]) {
        int result = -1;
        int i = range.x;
        for (int n = 0; n < range.z; ++n) {
            result = pick(i, table);
            i += range.y;
        }
        output = result;
    }
    kernel void last(constant int4 *table [[buffer(0)]],
                     constant int3 &range [[buffer(1)]],
                     device int &output [[buffer(2)]]) {
        output = pick(range.x + (range.z - 1) * range.y, table);
    }
    """

let table = (0..<Int32(10)).map { SIMD4($0 * 10, 0, 0, 0) }

func run(_ name: String, _ mode: MTLMathMode, _ range: SIMD3<Int32>) throws -> Int32 {
    let options = MTLCompileOptions()
    options.mathMode = mode
    let library = try device.makeLibrary(source: source, options: options)
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    let output = device.makeBuffer(length: 4, options: .storageModeShared)!
    var range = range
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    encoder.setBytes(table, length: table.count * 16, index: 0)
    encoder.setBytes(&range, length: 16, index: 1)
    encoder.setBuffer(output, offset: 0, index: 2)
    let one = MTLSize(width: 1, height: 1, depth: 1)
    encoder.dispatchThreads(one, threadsPerThreadgroup: one)
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    precondition(commands.status == .completed, "\(String(describing: commands.error))")
    return output.contents().load(as: Int32.self)
}

var failures = 0
for (mode, name) in [(MTLMathMode.fast, "fast"), (.safe, "safe")] {
    for (first, step, count) in [(2, 2, 2), (0, 1, 3), (2, 1, 5), (8, -1, 3), (0, 1, 4)] {
        let index = first + (count - 1) * step
        let expected = [1, 3, 5].contains(index) ? 1000 : table[index].x
        let range = SIMD3(Int32(first), Int32(step), Int32(count))
        for kernel in ["last", "loop"] {
            let actual = try run(kernel, mode, range)
            failures += actual == expected ? 0 : 1
            print("\(actual == expected ? "ok   " : "WRONG") \(name)  \(kernel)  first \(first) step \(step) "
                + "count \(count): \(actual), expected \(expected)")
        }
    }
}
exit(failures == 0 ? 0 : 1)
