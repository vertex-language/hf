// Example: inspect and prune the local Hugging Face Hub cache (`$HF_HUB_CACHE`).
//
// Usage:
//   vertex run ./examples/cache
//   vertex run ./examples/cache -- prune

package main

import "hf"
import "env"

func main() -> Result<(), hf.Error> {
    let args = env.args()
    let cache = hf.Cache.open()?
    if args.len() >= 2 && args[1].asStr() == "prune" {
        let report = cache.prune()?
        println(
            "removed {} revisions, {} blobs, {} incomplete ({} bytes freed)",
            report.removedRevisions,
            report.removedBlobs,
            report.removedIncomplete,
            report.bytesFreed,
        )
        return Ok(())
    }
    let scan = cache.scan()?
    println("cache: {} ({} bytes)", cache.root(), scan.sizeOnDisk())
    for entry in scan.repos() {
        println(
            "  {} ({})  {} bytes  {} revisions",
            entry.id(),
            entry.id().repoType(),
            entry.sizeOnDisk(),
            entry.revisions().len(),
        )
    }
    Ok(())
}
