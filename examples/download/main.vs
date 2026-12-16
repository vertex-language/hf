// Example: download a file or snapshot from the Hugging Face Hub.
//
// Usage:
//   vertex run ./examples/download -- openai-community/gpt2 config.json
//   vertex run ./examples/download -- openai-community/gpt2

package main

import "hf"
import "env"

async func main() -> Result<(), hf.Error> {
    let args = env.args()
    if args.len() < 2 {
        eprintln("usage: download <repo-id> [file-path]")
        return Ok(())
    }
    let hub = hf.Client.new().withProgress(func(p: &hf.Progress) {
        match p.total() {
            Some(total) => eprintln("{} {}/{} bytes", p.path(), p.done(), total)
            None => eprintln("{} {} bytes", p.path(), p.done())
        }
    })
    let repo = hub.model(args[1].asStr())?
    if args.len() >= 3 {
        let path = repo.downloadFile(args[2].asStr()).await?
        println("{path}")
    } else {
        let snap = repo.downloadSnapshot(&hf.SnapshotOptions.new()).await?
        println("{} files at commit {} in {}", snap.files().len(), snap.commit(), snap.dir())
    }
    Ok(())
}
