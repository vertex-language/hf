# hf

A community client for the Hugging Face Hub in Vertex, not affiliated with Hugging Face.

Finds, downloads, verifies, and caches models, datasets, and spaces using the standard `$HF_HUB_CACHE` layout and `HF_*` environment variables.

## Installation

Add `hf` to your `vs.mod`:

```text
require hf git https://github.com/vertex-language/hf
```

Or with the CLI:

```bash
vertex add hf --git https://github.com/vertex-language/hf
```

## Examples

### Downloading a File or Filtered Snapshot

Files are streamed directly to disk at constant memory, resumed automatically if interrupted, verified by SHA-256 or git blob SHA-1, and deduplicated in `$HF_HUB_CACHE`:

```vertex
package main

import "hf"

async func main() -> Result<(), hf.Error> {
    let hub = hf.Client.new()
    let repo = hub.model("openai-community/gpt2")?

    // Download a single file (cached after the first pull).
    let config = repo.downloadFile("config.json").await?
    println("config at {config}")

    // Download a filtered snapshot concurrently.
    let snap = repo.downloadSnapshot(&hf.SnapshotOptions.new()
        .withInclude(&["*.json", "*.safetensors", "tokenizer*"])
        .withExclude(&["onnx/*"])
    ).await?
    println("{} files at commit {} in {}", snap.files().len(), snap.commit(), snap.dir())
    Ok(())
}
```

### Inspecting a Repo, Dry-Run Planning, and `hf://` URIs

Check metadata, list every file in the tree, preview download vs cached bytes before pulling, or download directly from an `hf://` URI:

```vertex
import "hf"

async func inspect(hub: &hf.Client) -> Result<(), hf.Error> {
    let repo = hub.model("openai-community/gpt2")?
    let info = repo.info().await?
    println("commit: {} (gated: {})", info.commit(), info.isGated())

    let opts = hf.SnapshotOptions.new().withInclude(&["*.safetensors", "*.json"])
    let plan = repo.planSnapshot(&opts).await?
    println("{} bytes to download, {} bytes cached", plan.downloadBytes(), plan.cachedBytes())

    let uri = hf.Uri.parse("hf://datasets/stanfordnlp/imdb@main/README.md")?
    let path = hub.download(&uri).await?
    println("downloaded {path}")
    Ok(())
}
```

### Blocking Calls, Local Directories, and Cache Management

Every network call also has a `…Blocking` counterpart, snapshots can write plain files into a `--local-dir` folder, and `hf.Cache` inspects, verifies, or prunes `$HF_HUB_CACHE` offline:

```vertex
import "hf"

func main() -> Result<(), hf.Error> {
    let repo = hf.Client.new().model("openai-community/gpt2")?.withRevision("main")
    let _ = repo.downloadSnapshotBlocking(&hf.SnapshotOptions.new()
        .withInclude(&["*.json"])
        .withLocalDir("models/gpt2"))?

    let cache = hf.Cache.open()?
    for entry in cache.scan()?.repos() {
        println("{} ({} bytes)", entry.id(), entry.sizeOnDisk())
    }
    let _ = cache.prune()?
    Ok(())
}
```

## Environment Variables

- `HF_TOKEN` (and `HUGGING_FACE_HUB_TOKEN`) — authentication token (overrides token file).
- `HF_TOKEN_PATH` — path to saved token file (default `$HF_HOME/token`).
- `HF_HOME` — base directory (default `$XDG_CACHE_HOME/huggingface` or `~/.cache/huggingface`).
- `HF_HUB_CACHE` (and `HUGGINGFACE_HUB_CACHE`) — cache root (default `$HF_HOME/hub`).
- `HF_ENDPOINT` — Hub base URL (default `https://huggingface.co`).
- `HF_HUB_OFFLINE` — cache-only mode when set to `1`/`true`.
- `HF_HUB_DISABLE_IMPLICIT_TOKEN` — send the token only when a call requires authentication.
- `HF_HUB_DOWNLOAD_TIMEOUT`, `HF_HUB_ETAG_TIMEOUT` — request timeouts in seconds (default `10`).
- `HF_HUB_DISABLE_SYMLINKS` — copy blobs into snapshots instead of symlinking.

## Runnable Examples

```bash
vertex run ./examples/info -- openai-community/gpt2
vertex run ./examples/download -- openai-community/gpt2 config.json
vertex run ./examples/cache
```

## License

MIT — see [LICENSE](LICENSE).
