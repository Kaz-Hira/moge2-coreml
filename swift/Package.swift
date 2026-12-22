// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MoGePostprocess",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "MoGePostprocess",
            targets: ["MoGePostprocess"]
        ),
    ],
    targets: [
        .target(
            name: "MoGePostprocess"
        ),
        .testTarget(
            name: "MoGePostprocessTests",
            dependencies: ["MoGePostprocess"],
            resources: [
                .process("Resources"),
            ]
        ),
    ]
)
