import XCTest
@testable import MoGePostprocess

final class MoGePostprocessTests: XCTestCase {
    struct Fixture: Decodable {
        let name: String
        let width: Int, height: Int
        let points: [Float], mask: [Float], depth: [Float?]
        let metricScale: Float, fovX: Float, shift: Float
    }
    func testNumpyFixtures() throws {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "moge", withExtension: "json") ?? Bundle.module.url(forResource: "moge", withExtension: "json", subdirectory: "Resources"))
        let cases = try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: url))
        XCTAssertGreaterThanOrEqual(cases.count, 3)
        for f in cases {
            let result = try MoGePostprocess.process(points: f.points, width: f.width, height: f.height,
                metricScale: f.metricScale, mask: f.mask, fovX: f.fovX)
            XCTAssertLessThan(abs(result.shift - f.shift), 1e-5, f.name)
            for (actual, expected) in zip(result.depth, f.depth) {
                if let expected {
                    XCTAssertLessThan(abs(actual-expected)/max(abs(expected), 1e-10), 1e-4, f.name)
                } else { XCTAssertEqual(actual, .infinity, f.name) }
            }
        }
    }
    func testValidationAndFov() throws {
        XCTAssertEqual(MoGePostprocess.fovX(fx: 100, width: 200), 90, accuracy: 1e-5)
        XCTAssertThrowsError(try MoGePostprocess.process(points: [], width: 0, height: 1, metricScale: 1, mask: nil, fovX: 65))
    }
}
