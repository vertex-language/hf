// Offline tests against a fake Hub + fake CDN on 127.0.0.1 using `http`'s server.

package hf_tests

import "hf"
import {
    Client, RepoId, RepoType, Uri, SnapshotOptions, ErrorKind, Progress, globMatches,
} from "hf"
import http from "http"
import { Request, Response, StatusCode, serveWithShutdown } from "http"
import { Bytes } from "bytes"
import { TcpListener } from "net"
import { Sha256 } from "crypto"
import { Sha1 } from "crypto/insecure"
import { Arc, Mutex } from "sync"
import "channel"
import "env"
import "fs"
import "process"
import "task"

func sha256Hex(data: &[uint8]) -> string {
    Sha256.hash(data).toHex()
}

func gitBlobSha1Hex(data: &[uint8]) -> string {
    var h = Sha1.new()
    let hdr = format("blob {}\0", data.len())
    h.update(hdr.asBytes())
    h.update(data)
    h.finalize().toHex()
}

func freshTempDir(tag: &string) -> string {
    let pid = process.id()
    let dir = env.tempDir().join(format("vertex-hf-test-{tag}-{pid}").asStr())
    let _ = fs.removeDirAllBlocking(dir.asStr())
    fs.createDirAllBlocking(dir.asStr()).unwrap()
    dir.intoString()
}

// --- 1. Pure unit tests: RepoId, Uri, glob ---

@test
func repoIdUriAndGlobParsing() {
    let m1 = RepoId.model("openai-community/gpt2").unwrap()
    assertEq(m1.owner(), Some("openai-community"))
    assertEq(m1.name(), "gpt2")
    assertEq(m1.id().asStr(), "openai-community/gpt2")
    assertEq(m1.cacheDirName().asStr(), "models--openai-community--gpt2")

    let legacy = RepoId.model("gpt2").unwrap()
    assertEq(legacy.owner(), None)
    assertEq(legacy.name(), "gpt2")
    assertEq(legacy.cacheDirName().asStr(), "models--gpt2")

    let ds = RepoId.dataset("stanfordnlp/imdb").unwrap()
    assertEq(ds.cacheDirName().asStr(), "datasets--stanfordnlp--imdb")

    assertEq(RepoId.model("").unwrapErr().kind(), ErrorKind.InvalidRepoId)
    assertEq(RepoId.model("../evil").unwrapErr().kind(), ErrorKind.InvalidRepoId)
    assertEq(RepoId.model("a/b/c").unwrapErr().kind(), ErrorKind.InvalidRepoId)

    let u1 = Uri.parse("hf://datasets/stanfordnlp/imdb@main/README.md").unwrap()
    assertEq(u1.repoType(), RepoType.Dataset)
    assertEq(u1.repoId().id().asStr(), "stanfordnlp/imdb")
    assertEq(u1.revision(), "main")
    assertEq(u1.path(), Some("README.md"))

    let u2 = Uri.parse("hf://Qwen/Qwen3-8B@refs%2Fpr%2F1/config.json").unwrap()
    assertEq(u2.repoType(), RepoType.Model)
    assertEq(u2.repoId().id().asStr(), "Qwen/Qwen3-8B")
    assertEq(u2.revision(), "refs/pr/1")
    assertEq(u2.path(), Some("config.json"))

    let u3 = Uri.parse("hf:Qwen/Qwen3-8B").unwrap()
    assertEq(u3.repoId().id().asStr(), "Qwen/Qwen3-8B")
    assertEq(u3.revision(), "main")
    assertEq(u3.path(), None)

    let u4 = Uri.parse("hf://openai-community/gpt2/sub/dir/file.json").unwrap()
    assertEq(u4.repoId().id().asStr(), "openai-community/gpt2")
    assertEq(u4.revision(), "main")
    assertEq(u4.path(), Some("sub/dir/file.json"))

    // Glob matching.
    assert(globMatches("*.safetensors", "model.safetensors"))
    assert(globMatches("*.safetensors", "weights/model.safetensors"))
    assert(!globMatches("*.safetensors", "config.json"))
    assert(globMatches("onnx/*", "onnx/model.onnx"))
    assert(globMatches("onnx/*", "onnx/sub/model.onnx"))
    assert(globMatches("tokenizer*", "tokenizer_config.json"))
    assert(globMatches("shard-0000[1-4].bin", "shard-00002.bin"))
    assert(!globMatches("shard-0000[1-4].bin", "shard-00009.bin"))
    assert(globMatches("a?c", "abc"))
}

// --- 2. Full fake Hub + separate CDN server end-to-end tests ---

struct FakeState {
    cdnBase: string
    hubBase: string
    commit: string
    bigBytes: Vec<uint8>
    bigSha256: string
    smallBytes: Vec<uint8>
    smallSha1: string
    nestedBytes: Vec<uint8>
    nestedSha1: string
    cdnSawAuth: bool
    hubSawAuth: bool
    rateLimitHits: uint
    bigDownloads: uint
}

async func handleCdnRequest(st: Arc<Mutex<FakeState>>, req: Request) -> Response {
    var g = st.lock()
    if req.header("authorization").isSome() {
        g.cdnSawAuth = true
    }
    if req.path() == "/cdn/model.safetensors" {
        g.bigDownloads += 1
        let full = g.bigBytes.asSlice()
        if let Some(rangeVal) = req.header("range") {
            if rangeVal.startsWith("bytes=") && rangeVal.endsWith("-") {
                let startStr = &rangeVal[6..rangeVal.len() - 1]
                if let Ok(start) = startStr.parse<uint>() {
                    if start < full.len() {
                        let cr = format("bytes {start}-{}/{}", full.len() - 1, full.len())
                        return Response.new(StatusCode.PARTIAL_CONTENT)
                            .withHeader("content-range", cr.asStr())
                            .withBody(Bytes.copyFromSlice(&full[start..]))
                    }
                }
            }
        }
        return Response.ok().withBody(Bytes.copyFromSlice(full))
    }
    if req.path() == "/cdn/no-range.bin" {
        return Response.ok().withBody(Bytes.copyFromSlice(g.bigBytes.asSlice()))
    }
    if req.path() == "/cdn/corrupt.bin" {
        return Response.ok().withBody(Bytes.from("corrupted bytes that fail sha256"))
    }
    Response.notFound()
}

async func handleHubRequest(st: Arc<Mutex<FakeState>>, req: Request) -> Response {
    var g = st.lock()
    if req.header("authorization").isSome() {
        g.hubSawAuth = true
    }
    let path = req.path()

    if path == "/api/whoami-v2" {
        if req.header("authorization") == Some("Bearer hf_secret_test_token") {
            return Response.fromText(String.from("{\"type\":\"user\",\"name\":\"ada\",\"fullname\":\"Ada Lovelace\"}"))
        }
        return Response.new(StatusCode.UNAUTHORIZED)
            .withHeader("x-error-code", "InvalidToken")
            .withTextBody("{\"error\":\"Invalid credentials\"}")
    }

    if path == "/api/models/org/demo/revision/main" || path == format("/api/models/org/demo/revision/{}", g.commit).asStr() {
        let body = format(
            "{{\"id\":\"org/demo\",\"sha\":\"{}\",\"private\":false,\"gated\":false,\"tags\":[\"safetensors\",\"vertex\"],\"lastModified\":\"2026-12-16T00:00:00Z\",\"siblings\":[{{\"rfilename\":\"config.json\"}},{{\"rfilename\":\"model.safetensors\"}},{{\"rfilename\":\"sub/nested.json\"}},{{\"rfilename\":\"onnx/skip.onnx\"}}]}}",
            g.commit,
        )
        return Response.fromText(body)
    }

    if path == "/api/models/org/demo/tree/main" || path == format("/api/models/org/demo/tree/{}", g.commit).asStr() {
        let q = req.query().unwrapOr("")
        if q.contains("cursor=p2") {
            let body = format(
                "[{{\"type\":\"file\",\"path\":\"sub/nested.json\",\"size\":{},\"oid\":\"{}\"}},{{\"type\":\"file\",\"path\":\"onnx/skip.onnx\",\"size\":4,\"oid\":\"0000000000000000000000000000000000000000\"}}]",
                g.nestedBytes.len(),
                g.nestedSha1,
            )
            return Response.fromText(body)
        }
        let body = format(
            "[{{\"type\":\"directory\",\"path\":\"sub\",\"size\":0,\"oid\":\"\"}},{{\"type\":\"file\",\"path\":\"config.json\",\"size\":{},\"oid\":\"{}\"}},{{\"type\":\"file\",\"path\":\"model.safetensors\",\"size\":{},\"oid\":\"gitoid\",\"lfs\":{{\"oid\":\"{}\",\"size\":{}}},\"xetHash\":\"xet123\"}}]",
            g.smallBytes.len(),
            g.smallSha1,
            g.bigBytes.len(),
            g.bigSha256,
            g.bigBytes.len(),
        )
        let nextLink = format("<{}/api/models/org/demo/tree/{}?recursive=true&cursor=p2>; rel=\"next\"", g.hubBase, g.commit)
        return Response.fromText(body).withHeader("link", nextLink.asStr())
    }

    if path == "/org/demo/resolve/main/model.safetensors"
        || path == format("/org/demo/resolve/{}/model.safetensors", g.commit).asStr()
    {
        let loc = format("{}/cdn/model.safetensors", g.cdnBase)
        return Response.new(StatusCode.FOUND)
            .withHeader("location", loc.asStr())
            .withHeader("x-repo-commit", g.commit.asStr())
            .withHeader("x-linked-etag", format("\"{}\"", g.bigSha256).asStr())
            .withHeader("x-linked-size", format("{}", g.bigBytes.len()).asStr())
            .withHeader("x-xet-hash", "xet123")
    }

    if path == "/org/demo/resolve/main/config.json"
        || path == format("/org/demo/resolve/{}/config.json", g.commit).asStr()
    {
        return Response.new(StatusCode.TEMPORARY_REDIRECT)
            .withHeader("location", "/api/resolve-cache/config.json")
            .withHeader("x-repo-commit", g.commit.asStr())
            .withHeader("x-linked-etag", format("\"{}\"", g.smallSha1).asStr())
            .withHeader("x-linked-size", format("{}", g.smallBytes.len()).asStr())
    }
    if path == "/api/resolve-cache/config.json" {
        return Response.ok().withBody(Bytes.copyFromSlice(g.smallBytes.asSlice()))
    }

    if path == "/org/demo/resolve/main/sub/nested.json"
        || path == format("/org/demo/resolve/{}/sub/nested.json", g.commit).asStr()
    {
        return Response.new(StatusCode.TEMPORARY_REDIRECT)
            .withHeader("location", "/api/resolve-cache/nested.json")
            .withHeader("x-repo-commit", g.commit.asStr())
            .withHeader("x-linked-etag", format("\"{}\"", g.nestedSha1).asStr())
            .withHeader("x-linked-size", format("{}", g.nestedBytes.len()).asStr())
    }
    if path == "/api/resolve-cache/nested.json" {
        return Response.ok().withBody(Bytes.copyFromSlice(g.nestedBytes.asSlice()))
    }

    if path == "/org/demo/resolve/main/no-range.bin" {
        let loc = format("{}/cdn/no-range.bin", g.cdnBase)
        return Response.new(StatusCode.FOUND)
            .withHeader("location", loc.asStr())
            .withHeader("x-repo-commit", g.commit.asStr())
            .withHeader("x-linked-etag", format("\"{}\"", g.bigSha256).asStr())
            .withHeader("x-linked-size", format("{}", g.bigBytes.len()).asStr())
    }

    if path == "/org/demo/resolve/main/corrupt.bin" {
        let loc = format("{}/cdn/corrupt.bin", g.cdnBase)
        return Response.new(StatusCode.FOUND)
            .withHeader("location", loc.asStr())
            .withHeader("x-repo-commit", g.commit.asStr())
            .withHeader("x-linked-etag", "\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"")
            .withHeader("x-linked-size", "32")
    }

    if path == "/org/demo/resolve/main/flaky.json" {
        g.rateLimitHits += 1
        if g.rateLimitHits == 1 {
            return Response.new(StatusCode.TOO_MANY_REQUESTS)
                .withHeader("retry-after", "0")
                .withTextBody("slow down")
        }
        return Response.new(StatusCode.TEMPORARY_REDIRECT)
            .withHeader("location", "/api/resolve-cache/config.json")
            .withHeader("x-repo-commit", g.commit.asStr())
            .withHeader("x-linked-etag", format("\"{}\"", g.smallSha1).asStr())
            .withHeader("x-linked-size", format("{}", g.smallBytes.len()).asStr())
    }

    if path == "/org/demo/resolve/main/missing.txt" {
        return Response.new(StatusCode.NOT_FOUND)
            .withHeader("x-error-code", "EntryNotFound")
            .withHeader("x-error-message", "Entry not found")
    }
    if path == "/org/demo/resolve/no-such-branch/config.json" {
        return Response.new(StatusCode.NOT_FOUND)
            .withHeader("x-error-code", "RevisionNotFound")
            .withHeader("x-error-message", "Revision not found")
    }
    if path == "/org/gated/resolve/main/config.json" {
        return Response.new(StatusCode.UNAUTHORIZED)
            .withHeader("x-error-code", "GatedRepo")
            .withHeader("x-error-message", "Access to model org/gated is restricted")
    }
    if path == "/org/private/resolve/main/config.json" {
        return Response.new(StatusCode.UNAUTHORIZED)
    }

    Response.notFound()
}

@test
@allow(blockingInAsync)
async func fakeHubDownloadsRedirectsResumeErrorsAndSnapshots() {
    let commit = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    let bigStr = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-weights-payload!"
    var bigBytes: Vec<uint8> = Vec.new()
    bigBytes.extendFromSlice(bigStr.asBytes())
    let bigSha256 = sha256Hex(bigBytes.asSlice())

    let smallStr = "{\"model_type\":\"gpt2\",\"n_layer\":12}\n"
    var smallBytes: Vec<uint8> = Vec.new()
    smallBytes.extendFromSlice(smallStr.asBytes())
    let smallSha1 = gitBlobSha1Hex(smallBytes.asSlice())

    let nestedStr = "{\"nested\":true}"
    var nestedBytes: Vec<uint8> = Vec.new()
    nestedBytes.extendFromSlice(nestedStr.asBytes())
    let nestedSha1 = gitBlobSha1Hex(nestedBytes.asSlice())

    let hubListener = TcpListener.bind("127.0.0.1:0").await.unwrap()
    let hubAddr = hubListener.localAddress().unwrap()
    let hubBase = format("http://{hubAddr}")

    let cdnListener = TcpListener.bind("127.0.0.1:0").await.unwrap()
    let cdnAddr = cdnListener.localAddress().unwrap()
    let cdnBase = format("http://{cdnAddr}")

    let state = Arc.new(Mutex.new(FakeState {
        cdnBase: cdnBase.clone(),
        hubBase: hubBase.clone(),
        commit: String.from(commit),
        bigBytes: bigBytes.clone(),
        bigSha256: bigSha256.clone(),
        smallBytes: smallBytes.clone(),
        smallSha1: smallSha1.clone(),
        nestedBytes: nestedBytes.clone(),
        nestedSha1: nestedSha1.clone(),
        cdnSawAuth: false,
        hubSawAuth: false,
        rateLimitHits: 0,
        bigDownloads: 0,
    }))

    // Start fake CDN server (separate port = separate origin).
    let (cdnStopTx, cdnStopRx) = channel.bounded<()>(1)
    let cdnState = state.clone()
    let cdnTask = task.spawn(async {
        let stopFut = async { let _ = cdnStopRx.recv().await }
        let pinned = Box.pin(stopFut)
        let st = cdnState
        serveWithShutdown(cdnListener, func(req: Request) {
            handleCdnRequest(st.clone(), req)
        }, pinned).await.unwrap()
    })

    // Start fake Hub server.
    let (hubStopTx, hubStopRx) = channel.bounded<()>(1)
    let hubState = state.clone()
    let hubTask = task.spawn(async {
        let stopFut = async { let _ = hubStopRx.recv().await }
        let pinned = Box.pin(stopFut)
        let st = hubState
        serveWithShutdown(hubListener, func(req: Request) {
            handleHubRequest(st.clone(), req)
        }, pinned).await.unwrap()
    })

    let cacheRoot = freshTempDir("offline")
    let progressBytes = Arc.new(Mutex.new(0 as uint64))
    let pb = progressBytes.clone()
    let client = Client.new()
        .withEndpoint(hubBase.asStr())
        .withCacheDir(cacheRoot.asStr())
        .withToken("hf_secret_test_token")
        .withProgress(func(p: &Progress) {
            var g = pb.lock()
            if p.done() > *g {
                *g = p.done()
            }
        })

    // 1. whoami
    let me = client.whoami().await.unwrap()
    assertEq(me.name(), "ada")
    assertEq(me.fullName(), Some("Ada Lovelace"))

    // 2. Repo info + paginated tree + fileExists
    let repo = client.model("org/demo").unwrap()
    let info = repo.info().await.unwrap()
    assertEq(info.commit(), commit)
    assertEq(info.tags().len(), 2)
    assertEq(info.files().len(), 4)

    let tree = repo.listFiles().await.unwrap()
    assertEq(tree.len(), 4)
    assert(repo.fileExists("config.json").await.unwrap())
    assert(!repo.fileExists("missing.txt").await.unwrap())

    // 3. Plan snapshot before downloading.
    let snapOpts = SnapshotOptions.new()
        .withInclude(&["*.json", "*.safetensors"])
        .withExclude(&["onnx/*"])
    let planBefore = repo.planSnapshot(&snapOpts).await.unwrap()
    assertEq(planBefore.files().len(), 3)
    assertEq(planBefore.cachedBytes(), 0)
    assertEq(planBefore.downloadBytes(), (bigBytes.len() + smallBytes.len() + nestedBytes.len()) as uint64)

    // 4. Download small file (307 relative redirect, git blob SHA-1) + verify symlink.
    let cfgPath = repo.downloadFile("config.json").await.unwrap()
    assertEq(fs.readBytesBlocking(cfgPath.asStr()).unwrap().asSlice(), smallBytes.asSlice())
    let cfgLink = fs.readLinkBlocking(cfgPath.asStr()).unwrap()
    assertEq(cfgLink.asStr(), format("../../blobs/{smallSha1}").asStr())

    // 5. Download nested file and verify 3-level relative symlink.
    let nestedPath = repo.downloadFile("sub/nested.json").await.unwrap()
    assertEq(fs.readBytesBlocking(nestedPath.asStr()).unwrap().asSlice(), nestedBytes.asSlice())
    let nestedLink = fs.readLinkBlocking(nestedPath.asStr()).unwrap()
    assertEq(nestedLink.asStr(), format("../../../blobs/{nestedSha1}").asStr())

    // 6. Range resume: seed `.incomplete` with first 20 bytes, then download large file via 302 CDN.
    let cache = client.cache()
    let incPath = cache.incompletePath(repo.id(), bigSha256.asStr())
    fs.createDirAllBlocking(incPath.parent().unwrap()).unwrap()
    fs.writeBytesBlocking(incPath.asStr(), &bigBytes.asSlice()[..20]).unwrap()

    let weightsPath = repo.downloadFile("model.safetensors").await.unwrap()
    assertEq(fs.readBytesBlocking(weightsPath.asStr()).unwrap().asSlice(), bigBytes.asSlice())
    assert(*progressBytes.lock() == bigBytes.len() as uint64)
    // Verify Authorization went to Hub, NEVER to the cross-origin CDN!
    {
        let g = state.lock()
        assert(g.hubSawAuth)
        assert(!g.cdnSawAuth)
        assertEq(g.bigDownloads, 1)
    }

    // Second download hits cache (no extra CDN download).
    let weightsPath2 = repo.downloadFile("model.safetensors").await.unwrap()
    assertEq(weightsPath2, weightsPath)
    assertEq(state.lock().bigDownloads, 1)

    // 7. Plan snapshot after downloading: everything cached!
    let planAfter = repo.planSnapshot(&snapOpts).await.unwrap()
    assertEq(planAfter.downloadBytes(), 0)
    assertEq(planAfter.cachedBytes(), (bigBytes.len() + smallBytes.len() + nestedBytes.len()) as uint64)

    // 8. 200 OK answer to a Range request restarts cleanly from 0.
    let cacheRoot2 = freshTempDir("norange")
    let c2 = client.clone().withCacheDir(cacheRoot2.asStr())
    let r2 = c2.model("org/demo").unwrap()
    let inc2 = c2.cache().incompletePath(r2.id(), bigSha256.asStr())
    fs.createDirAllBlocking(inc2.parent().unwrap()).unwrap()
    fs.writeBytesBlocking(inc2.asStr(), "stale partial".asBytes()).unwrap()
    let nrPath = r2.downloadFile("no-range.bin").await.unwrap()
    assertEq(fs.readBytesBlocking(nrPath.asStr()).unwrap().asSlice(), bigBytes.asSlice())

    // 9. Checksum mismatch returns ErrorKind.Checksum and cleans up `.incomplete`.
    let corruptErr = r2.downloadFile("corrupt.bin").await.unwrapErr()
    assertEq(corruptErr.kind(), ErrorKind.Checksum)

    // 10. 429 Retry-After retry succeeds.
    let flakyPath = repo.downloadFile("flaky.json").await.unwrap()
    assertEq(fs.readBytesBlocking(flakyPath.asStr()).unwrap().asSlice(), smallBytes.asSlice())
    assertEq(state.lock().rateLimitHits, 2)

    // 11. Hub error kinds and messages.
    assertEq(repo.downloadFile("missing.txt").await.unwrapErr().kind(), ErrorKind.EntryNotFound)
    assertEq(repo.clone().withRevision("no-such-branch").downloadFile("config.json").await.unwrapErr().kind(), ErrorKind.RevisionNotFound)
    assertEq(client.model("org/gated").unwrap().downloadFile("config.json").await.unwrapErr().kind(), ErrorKind.GatedRepo)

    let privWithTok = client.model("org/private").unwrap().downloadFile("config.json").await.unwrapErr()
    assertEq(privWithTok.kind(), ErrorKind.RepoNotFound)
    assert(privWithTok.message().contains("your token can't read it"))

    let privAnon = client.clone().withoutToken().model("org/private").unwrap().downloadFile("config.json").await.unwrapErr()
    assertEq(privAnon.kind(), ErrorKind.RepoNotFound)
    assert(privAnon.message().contains("log in with a token"))

    // 12. Snapshot download into a fresh cache + into a localDir + offline mode.
    let snapCache = freshTempDir("snap")
    let snapClient = client.clone().withCacheDir(snapCache.asStr()).withConcurrency(3)
    let snap = snapClient.model("org/demo").unwrap().downloadSnapshot(&snapOpts).await.unwrap()
    assertEq(snap.commit(), commit)
    assertEq(snap.files().len(), 3)
    assert(fs.existsBlocking(snap.path("config.json").asStr()))
    assert(fs.existsBlocking(snap.path("model.safetensors").asStr()))
    assert(fs.existsBlocking(snap.path("sub/nested.json").asStr()))

    // Offline client reads the snapshot without network, and reports NotCached on misses.
    let offlineClient = Client.new().withCacheDir(snapCache.asStr()).withOffline(true)
    let offFile = offlineClient.model("org/demo").unwrap().downloadFile("config.json").await.unwrap()
    assertEq(fs.readBytesBlocking(offFile.asStr()).unwrap().asSlice(), smallBytes.asSlice())
    assertEq(offlineClient.model("org/demo").unwrap().downloadFile("not-there.bin").await.unwrapErr().kind(), ErrorKind.NotCached)

    // Local dir mode writes plain files + metadata and skips on rerun.
    let localDir = freshTempDir("localdir")
    let ldOpts = SnapshotOptions.new()
        .withInclude(&["*.json"])
        .withLocalDir(localDir.asStr())
    let ldSnap = client.model("org/demo").unwrap().downloadSnapshot(&ldOpts).await.unwrap()
    assertEq(ldSnap.files().len(), 2)
    let localCfg = ldSnap.path("config.json")
    assert(!fs.symlinkMetadataBlocking(localCfg.asStr()).unwrap().isSymlink())
    assertEq(fs.readBytesBlocking(localCfg.asStr()).unwrap().asSlice(), smallBytes.asSlice())
    let ldSnap2 = client.model("org/demo").unwrap().downloadSnapshot(&ldOpts).await.unwrap()
    assertEq(ldSnap2.files().len(), 2)

    // 13. URI download + blocking download off-runtime.
    let uri = Uri.parse("hf://org/demo@main/config.json").unwrap()
    let uriPath = client.download(&uri).await.unwrap()
    assertEq(fs.readBytesBlocking(uriPath.asStr()).unwrap().asSlice(), smallBytes.asSlice())

    let blockCache = freshTempDir("blocking")
    let blockCacheForTask = blockCache.clone()
    let blockEndpoint = hubBase.clone()
    let blockBytes = task.spawnBlocking(func() -> Vec<uint8> {
        let bc = Client.new().withEndpoint(blockEndpoint.asStr()).withCacheDir(blockCacheForTask.asStr())
        let p = bc.model("org/demo").unwrap().downloadFileBlocking("config.json").unwrap()
        fs.readBytesBlocking(p.asStr()).unwrap()
    }).await
    assertEq(blockBytes.asSlice(), smallBytes.asSlice())

    // Clean up servers and temp dirs.
    hubStopTx.send(()).await.unwrap()
    cdnStopTx.send(()).await.unwrap()
    hubTask.await
    cdnTask.await
    let _ = fs.removeDirAllBlocking(cacheRoot.asStr())
    let _ = fs.removeDirAllBlocking(cacheRoot2.asStr())
    let _ = fs.removeDirAllBlocking(snapCache.asStr())
    let _ = fs.removeDirAllBlocking(localDir.asStr())
    let _ = fs.removeDirAllBlocking(blockCache.asStr())
}

@test
@allow(blockingInAsync)
async func midFileConnectionDropResumesAndVerifies() {
    let payloadStr = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-dropped-mid-stream"
    var payload: Vec<uint8> = Vec.new()
    payload.extendFromSlice(payloadStr.asBytes())
    let expectedSha = sha256Hex(payload.asSlice())
    let commit = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

    // Raw TCP server that handles HEAD (200 direct) and drops GET after 25 bytes
    // on the first attempt, then honors `Range: bytes=25-` on the second attempt.
    let listener = TcpListener.bind("127.0.0.1:0").await.unwrap()
    let addr = listener.localAddress().unwrap()
    let base = format("http://{addr}")
    let attempts = Arc.new(Mutex.new(0 as uint))
    let attemptsSrv = attempts.clone()
    let payloadSrv = payload.clone()
    let shaSrv = expectedSha.clone()

    let srvTask = task.spawn(async {
        var handled: uint = 0
        while handled < 3 {
            let (var stream, _) = listener.accept().await.unwrap()
            var buf: Vec<uint8> = vec[0 as uint8; 4096]
            let n = stream.read(buf.asMutSlice()).await.unwrap()
            let reqText = String.fromUtf8Lossy(&buf.asSlice()[..n]).intoOwned()
            if reqText.startsWith("HEAD ") {
                let resp = format(
                    "HTTP/1.1 200 OK\r\nx-repo-commit: {commit}\r\nx-linked-etag: \"{shaSrv}\"\r\nx-linked-size: {}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    payloadSrv.len(),
                    payloadSrv.len(),
                )
                stream.writeAll(resp.asBytes()).await.unwrap()
            } else {
                var a = attemptsSrv.lock()
                *a += 1
                let cur = *a
                drop(a)
                if cur == 1 {
                    // Send full Content-Length header, write only 25 bytes, then drop.
                    let head = format(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        payloadSrv.len(),
                    )
                    stream.writeAll(head.asBytes()).await.unwrap()
                    stream.writeAll(&payloadSrv.asSlice()[..25]).await.unwrap()
                } else {
                    assert(reqText.contains("range: bytes=25-") || reqText.contains("Range: bytes=25-"))
                    let rem = &payloadSrv.asSlice()[25..]
                    let head = format(
                        "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes 25-{}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        payloadSrv.len() - 1,
                        payloadSrv.len(),
                        rem.len(),
                    )
                    stream.writeAll(head.asBytes()).await.unwrap()
                    stream.writeAll(rem).await.unwrap()
                }
            }
            let _ = stream.close().await
            handled += 1
        }
    })

    let cacheRoot = freshTempDir("drop")
    let client = Client.new().withEndpoint(base.asStr()).withCacheDir(cacheRoot.asStr())
    let p = client.model("org/drop").unwrap().downloadFile("weights.bin").await.unwrap()
    assertEq(fs.readBytesBlocking(p.asStr()).unwrap().asSlice(), payload.asSlice())
    assertEq(*attempts.lock(), 2)
    srvTask.await
    let _ = fs.removeDirAllBlocking(cacheRoot.asStr())
}
