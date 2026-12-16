// Optional live Hub integration tests against https://huggingface.co.
// Gated behind `HF_LIVE_TESTS=1` so `vertex test` stays fast and offline by default.

package hf_tests

import "hf"
import "env"
import "fs"
import "process"

@test
async func liveGpt2ConfigDownload() {
    match env.get("HF_LIVE_TESTS") {
        Some(v) if v.asStr() == "1" => {}
        _ => return
    }
    let pid = process.id()
    let dir = env.tempDir().join(format("vertex-hf-live-{pid}").asStr())
    let _ = fs.removeDirAll(dir.asStr()).await
    let hub = hf.Client.new().withCacheDir(dir.asStr())
    let repo = hub.model("openai-community/gpt2").unwrap()
    let info = repo.info().await.unwrap()
    assert(!info.commit().isEmpty())
    let cfg = repo.downloadFile("config.json").await.unwrap()
    let text = fs.readText(cfg.asStr()).await.unwrap()
    assert(text.contains("\"model_type\""))
    let _ = fs.removeDirAll(dir.asStr()).await
}
