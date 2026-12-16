// Example: inspect a repository's metadata and file tree on the Hub.
//
// Usage:
//   vertex run ./examples/info -- openai-community/gpt2

package main

import "hf"
import "env"

async func main() -> Result<(), hf.Error> {
    let args = env.args()
    if args.len() < 2 {
        eprintln("usage: info <repo-id> [revision]")
        return Ok(())
    }
    let hub = hf.Client.new()
    var repo = hub.model(args[1].asStr())?
    if args.len() >= 3 {
        repo = repo.withRevision(args[2].asStr())
    }
    let info = repo.info().await?
    println("id: {}", info.id())
    println("commit: {}", info.commit())
    println("private: {}  gated: {}", info.isPrivate(), info.isGated())
    let files = repo.listFiles().await?
    println("files ({}):", files.len())
    for f in files.iter() {
        println("  {:>12}  {}", f.size(), f.path())
    }
    Ok(())
}
