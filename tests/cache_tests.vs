// Shared cache layout compatibility tests (`hf.Cache` & `hf.Token`).

package hf_tests

import { Cache, RepoId, Token, ErrorKind } from "hf"
import { Sha256 } from "crypto"
import { Sha1 } from "crypto/insecure"
import "env"
import "fs"
import "process"

@test
func pythonCompatibleCacheScanFindVerifyRemoveAndPrune() {
    let pid = process.id()
    let root = env.tempDir().join(format("vertex-hf-cache-test-{pid}").asStr())
    let _ = fs.removeDirAllBlocking(root.asStr())
    fs.createDirAllBlocking(root.asStr()).unwrap()

    let repo = RepoId.model("openai-community/gpt2").unwrap()
    let commit1 = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    let commit2 = "1111111111111111111111111111111111111111"

    let cfgData = "{\"n_embd\":768}".asBytes()
    var sha1 = Sha1.new()
    sha1.update(format("blob {}\0", cfgData.len()).asBytes())
    sha1.update(cfgData)
    let cfgEtag = sha1.finalize().toHex()

    let weightsData = "fake-safetensors-weights-payload".asBytes()
    let weightsEtag = Sha256.hash(weightsData).toHex()
    let orphanEtag = Sha256.hash("orphan".asBytes()).toHex()

    // Construct a Python `huggingface_hub` cache layout by hand.
    let repoDir = root.join("models--openai-community--gpt2")
    let refsDir = repoDir.join("refs")
    let blobsDir = repoDir.join("blobs")
    let snap1 = repoDir.join("snapshots").join(commit1)
    let snap2 = repoDir.join("snapshots").join(commit2)

    fs.createDirAllBlocking(refsDir.asStr()).unwrap()
    fs.createDirAllBlocking(blobsDir.asStr()).unwrap()
    fs.createDirAllBlocking(snap1.asStr()).unwrap()
    fs.createDirAllBlocking(snap2.asStr()).unwrap()

    fs.writeTextBlocking(refsDir.join("main").asStr(), commit1).unwrap()
    fs.writeBytesBlocking(blobsDir.join(cfgEtag.asStr()).asStr(), cfgData).unwrap()
    fs.writeBytesBlocking(blobsDir.join(weightsEtag.asStr()).asStr(), weightsData).unwrap()
    fs.writeBytesBlocking(blobsDir.join(orphanEtag.asStr()).asStr(), "orphan".asBytes()).unwrap()
    fs.writeBytesBlocking(blobsDir.join(format("{weightsEtag}.incomplete").asStr()).asStr(), "partial".asBytes()).unwrap()

    fs.symlinkBlocking(format("../../blobs/{cfgEtag}").asStr(), snap1.join("config.json").asStr()).unwrap()
    fs.symlinkBlocking(format("../../blobs/{weightsEtag}").asStr(), snap1.join("model.safetensors").asStr()).unwrap()
    // `commit2` is not pointed to by any ref -> prune should remove it.
    fs.symlinkBlocking(format("../../blobs/{cfgEtag}").asStr(), snap2.join("config.json").asStr()).unwrap()

    let cache = Cache.openAt(root.asStr())

    // 1. `find` resolves `main` -> commit1 without network.
    let found = cache.find(&repo, "main", "config.json").unwrap().unwrap()
    assertEq(fs.readBytesBlocking(found.asStr()).unwrap().asSlice(), cfgData)
    assert(cache.find(&repo, "main", "missing.json").unwrap().isNone())

    // 2. `scan` finds the repo and both revisions.
    let scan = cache.scan().unwrap()
    assertEq(scan.repos().len(), 1)
    assertEq(*scan.repos()[0].id(), repo)
    assertEq(scan.repos()[0].revisions().len(), 2)

    // 3. `verify` checks both git blob SHA-1 and SHA-256.
    let vr = cache.verify(&repo, "main").unwrap()
    assert(vr.isOk())
    assertEq(vr.checked, 2)

    // 4. `prune` removes unreferenced `commit2`, `.incomplete`, and orphaned blob.
    let pr = cache.prune().unwrap()
    assertEq(pr.removedRevisions, 1)
    assertEq(pr.removedIncomplete, 1)
    assertEq(pr.removedBlobs, 1)
    assert(!fs.existsBlocking(snap2.asStr()))
    assert(fs.existsBlocking(snap1.asStr()))

    // 5. Corrupt a blob and verify `Cache.verify` catches the mismatch.
    fs.writeBytesBlocking(blobsDir.join(weightsEtag.asStr()).asStr(), "tampered!".asBytes()).unwrap()
    let vrBad = cache.verify(&repo, "main").unwrap()
    assert(!vrBad.isOk())
    assertEq(vrBad.failures.len(), 1)
    assertEq(vrBad.failures[0].path.asStr(), "model.safetensors")

    // 6. `removeRevision` removes commit1, ref `main`, and now-unreferenced blobs.
    cache.removeRevision(&repo, commit1).unwrap()
    assert(cache.find(&repo, "main", "config.json").unwrap().isNone())

    // 7. `removeRepo` removes the entire repo directory.
    cache.removeRepo(&repo).unwrap()
    assertEq(cache.scan().unwrap().repos().len(), 0)

    let _ = fs.removeDirAllBlocking(root.asStr())
}

@test
func tokenRedactionAndFilePermissions() {
    let tok = Token.new(String.from("hf_super_secret_value"))
    let debugText = format("{:?}", tok)
    assert(!debugText.contains("hf_super_secret_value"))
    assert(debugText.contains("SecretString"))
    assertEq(tok.exposeSecret(), "hf_super_secret_value")

    let pid = process.id()
    let tokPath = env.tempDir().join(format("vertex-hf-token-{pid}").asStr())
    let prevTokenPath = env.get("HF_TOKEN_PATH")
    let prevToken = env.get("HF_TOKEN")
    env.remove("HF_TOKEN")
    env.set("HF_TOKEN_PATH", tokPath.asStr())

    Token.saveBlocking("hf_saved_token_123").unwrap()
    let meta = fs.metadataBlocking(tokPath.asStr()).unwrap()
    assertEq(meta.mode() & 0o777, 0o600)

    let loaded = Token.loadBlocking().unwrap().unwrap()
    assertEq(loaded.exposeSecret(), "hf_saved_token_123")

    Token.removeBlocking().unwrap()
    assert(Token.loadBlocking().unwrap().isNone())

    // Restore env.
    match prevTokenPath {
        Some(v) => env.set("HF_TOKEN_PATH", v.asStr())
        None => env.remove("HF_TOKEN_PATH")
    }
    if let Some(v) = prevToken {
        env.set("HF_TOKEN", v.asStr())
    }
}
