// Streaming, resumable, verified file and snapshot downloads for `hf`.

package hf

import { Path } from "path"
import { Duration } from "time"
import "time"
import { Arc, Mutex } from "sync"
import { Sha256 } from "crypto"
import { Sha1 } from "crypto/insecure"
import { Reader, BlockingReader, SeekFrom } from "io"
import http from "http"
import "fs"
import "io"
import "task"
import "thread"

/// Metadata learned from a non-redirecting `HEAD /{id}/resolve/{rev}/{path}`.
internal struct HeadMetadata {
    commit: string
    etag: string
    size: Option<uint64>
    location: string
    xetHash: Option<string>
}

/// Strips weak `W/` prefix and surrounding quotes from an HTTP ETag header.
internal func cleanEtag(raw: &string) -> string {
    var s = raw.trim()
    if s.startsWith("W/") || s.startsWith("w/") {
        s = (&s[2..]).trim()
    }
    if s.len() >= 2 && s.startsWith("\"") && s.endsWith("\"") {
        s = &s[1..s.len() - 1]
    }
    String.from(s)
}

func extractHeadMetadata(
    resolveUrl: &string,
    rev: &string,
    res: &http.Response,
    context: &string,
) -> HfResult<HeadMetadata> {
    let commit = match res.header("x-repo-commit") {
        Some(c) if !c.trim().isEmpty() => String.from(c.trim())
        _ => {
            if isHexLen(rev, 40) {
                String.from(rev)
            } else {
                return Err(Error.fromString(
                    ErrorKind.InvalidResponse,
                    format("{context}: missing `x-repo-commit` header"),
                ))
            }
        }
    }
    let rawEtag = match res.header("x-linked-etag") {
        Some(e) if !e.trim().isEmpty() => e
        _ => match res.header("etag") {
            Some(e) if !e.trim().isEmpty() => e
            _ => {
                return Err(Error.fromString(
                    ErrorKind.InvalidResponse,
                    format("{context}: missing `x-linked-etag` / `etag` header"),
                ))
            }
        }
    }
    let etag = cleanEtag(rawEtag)
    let size = match res.header("x-linked-size").andThen(parseUint64) {
        Some(n) => Some(n)
        None => res.header("content-length").andThen(parseUint64)
    }
    let location = if res.status().isRedirection() {
        match res.header("location") {
            Some(loc) => resolveLocationUrl(resolveUrl, loc)?
            None => return Err(Error.fromString(
                ErrorKind.InvalidResponse,
                format("{context}: redirect response missing `location` header"),
            ))
        }
    } else {
        String.from(resolveUrl)
    }
    let xetHash = match res.header("x-xet-hash") {
        Some(x) if !x.trim().isEmpty() => Some(String.from(x.trim()))
        _ => None
    }
    Ok(HeadMetadata { commit, etag, size, location, xetHash })
}

internal async func headFile(
    client: &Client,
    id: &RepoId,
    rev: &string,
    path: &string,
) -> HfResult<HeadMetadata> {
    let url = resolveFileUrl(client.endpoint.asStr(), id, rev, path)
    let ctx = format("{id}@{rev}/{path}")
    let httpClient = client.headHttpClient()
    var useAuth = !client.disableImplicitToken
    var attempt: uint = 0
    loop {
        let req = attachAuthIfAllowed(client, http.Request.head(url.asStr())?, url.asStr(), useAuth)
        let res = match httpClient.send(req).await {
            Ok(r) => r
            Err(e) => {
                if attempt < 3 {
                    attempt += 1
                    time.sleep(Duration.fromMillis(retryBackoffMs(attempt))).await
                    continue
                }
                return Err(Error.fromHttp(e))
            }
        }
        let code = res.status().asUint16()
        if code == 401 && !useAuth && client.hasToken() {
            useAuth = true
            continue
        }
        if code == 429 && attempt < 4 {
            let delay = parseRetryAfterMs(res.header("retry-after")).unwrapOr(retryBackoffMs(attempt + 1))
            attempt += 1
            time.sleep(Duration.fromMillis(delay)).await
            continue
        }
        if code >= 500 && code < 600 && attempt < 3 {
            attempt += 1
            time.sleep(Duration.fromMillis(retryBackoffMs(attempt))).await
            continue
        }
        if res.status().isSuccess() || res.status().isRedirection() {
            return extractHeadMetadata(url.asStr(), rev, &res, ctx.asStr())
        }
        return Err(mapHubError(res.status(), res.headers(), useAuth && client.hasToken(), ctx.asStr()))
    }
}

internal func headFileBlocking(
    client: &Client,
    id: &RepoId,
    rev: &string,
    path: &string,
) -> HfResult<HeadMetadata> {
    let url = resolveFileUrl(client.endpoint.asStr(), id, rev, path)
    let ctx = format("{id}@{rev}/{path}")
    let httpClient = client.headHttpClient()
    var useAuth = !client.disableImplicitToken
    var attempt: uint = 0
    loop {
        let req = attachAuthIfAllowed(client, http.Request.head(url.asStr())?, url.asStr(), useAuth)
        let res = match httpClient.sendBlocking(req) {
            Ok(r) => r
            Err(e) => {
                if attempt < 3 {
                    attempt += 1
                    thread.sleep(Duration.fromMillis(retryBackoffMs(attempt)))
                    continue
                }
                return Err(Error.fromHttp(e))
            }
        }
        let code = res.status().asUint16()
        if code == 401 && !useAuth && client.hasToken() {
            useAuth = true
            continue
        }
        if code == 429 && attempt < 4 {
            let delay = parseRetryAfterMs(res.header("retry-after")).unwrapOr(retryBackoffMs(attempt + 1))
            attempt += 1
            thread.sleep(Duration.fromMillis(delay))
            continue
        }
        if code >= 500 && code < 600 && attempt < 3 {
            attempt += 1
            thread.sleep(Duration.fromMillis(retryBackoffMs(attempt)))
            continue
        }
        if res.status().isSuccess() || res.status().isRedirection() {
            return extractHeadMetadata(url.asStr(), rev, &res, ctx.asStr())
        }
        return Err(mapHubError(res.status(), res.headers(), useAuth && client.hasToken(), ctx.asStr()))
    }
}

// --- Streaming hash verification ---

enum StreamHasher {
    Sha256(Sha256)
    GitSha1(Sha1)
    None
}

implement StreamHasher {
    func forEtag(etag: &string, expectedTotalSize: Option<uint64>) -> StreamHasher {
        if isHexLen(etag, 64) {
            return StreamHasher.Sha256(Sha256.new())
        }
        if isHexLen(etag, 40) {
            if let Some(total) = expectedTotalSize {
                var h = Sha1.new()
                let header = format("blob {total}\0")
                h.update(header.asBytes())
                return StreamHasher.GitSha1(h)
            }
        }
        StreamHasher.None
    }

    func update(&mut self, data: &[uint8]) {
        match self {
            StreamHasher.Sha256(h) => h.update(data)
            StreamHasher.GitSha1(h) => h.update(data)
            StreamHasher.None => {}
        }
    }

    func verify(self, etag: &string, context: &string) -> HfResult<()> {
        let expected = toLowerAscii(etag)
        match self {
            StreamHasher.Sha256(h) => {
                let actual = h.finalize().toHex()
                if actual != expected {
                    return Err(Error.fromString(
                        ErrorKind.Checksum,
                        format("{context}: SHA-256 mismatch (expected {expected}, got {actual})"),
                    ))
                }
                Ok(())
            }
            StreamHasher.GitSha1(h) => {
                let actual = h.finalize().toHex()
                if actual != expected {
                    return Err(Error.fromString(
                        ErrorKind.Checksum,
                        format("{context}: git blob SHA-1 mismatch (expected {expected}, got {actual})"),
                    ))
                }
                Ok(())
            }
            StreamHasher.None => Ok(())
        }
    }
}

/// Streams `location` into `incompletePath`, resuming from any existing bytes,
/// retrying transient failures, verifying size and checksum, and atomically
/// renaming into `blobPath`.
async func streamToBlobAsync(
    client: &Client,
    meta: &HeadMetadata,
    incompletePath: &Path,
    blobPath: &Path,
    relPath: &string,
    filesDone: uint,
    filesTotal: uint,
) -> HfResult<()> {
    if let Some(parent) = incompletePath.parent() {
        if !parent.isEmpty() {
            fs.createDirAll(parent).await?
        }
    }
    let httpClient = client.apiHttpClient()
    let maxAttempts: uint = 5
    var attempt: uint = 0

    loop {
        let existingLen: uint64 = match fs.metadata(incompletePath.asStr()).await {
            Ok(m) => m.len()
            Err(_) => 0
        }
        var req = http.Request.get(meta.location.asStr())?
        req = attachAuthIfAllowed(client, req, meta.location.asStr(), false)
        if existingLen > 0 {
            req = req.withRangeFrom(existingLen)
        }

        var res = match httpClient.sendStreaming(req).await {
            Ok(r) => r
            Err(e) => {
                if attempt + 1 < maxAttempts {
                    attempt += 1
                    time.sleep(Duration.fromMillis(retryBackoffMs(attempt))).await
                    continue
                }
                return Err(Error.fromHttp(e))
            }
        }

        let status = res.status()
        let code = status.asUint16()
        if code == 429 && attempt + 1 < maxAttempts {
            let delay = parseRetryAfterMs(res.header("retry-after")).unwrapOr(retryBackoffMs(attempt + 1))
            attempt += 1
            time.sleep(Duration.fromMillis(delay)).await
            continue
        }
        if code >= 500 && code < 600 && attempt + 1 < maxAttempts {
            attempt += 1
            time.sleep(Duration.fromMillis(retryBackoffMs(attempt))).await
            continue
        }
        if code == 416 && existingLen > 0 {
            // Existing `.incomplete` is larger than or at the remote size; restart clean.
            let _ = fs.removeFile(incompletePath.asStr()).await
            continue
        }
        if !status.isSuccess() {
            return Err(mapHubError(status, res.headers(), client.hasToken(), relPath))
        }

        // Determine whether the server honored our Range resume.
        let resumed = existingLen > 0
            && status == http.StatusCode.PARTIAL_CONTENT
            && match res.contentRange() {
                Some(cr) => cr.start == Some(existingLen)
                None => false
            }

        let totalSize: Option<uint64> = match meta.size {
            Some(s) => Some(s)
            None => {
                if resumed {
                    match res.contentRange().andThen(func(cr) { cr.total }) {
                        Some(t) => Some(t)
                        None => res.contentLength().map(func(rem) { existingLen + rem })
                    }
                } else {
                    res.contentLength()
                }
            }
        }

        var hasher = StreamHasher.forEtag(meta.etag.asStr(), totalSize)
        var written: uint64 = 0

        var file = if resumed {
            // Hash existing bytes on disk once in streaming fashion, then append.
            var existingFile = fs.File.open(incompletePath.asStr()).await?
            var rbuf: Vec<uint8> = vec[0 as uint8; 65536]
            loop {
                let n = existingFile.read(rbuf.asMutSlice()).await?
                if n == 0 { break }
                hasher.update(&rbuf.asSlice()[..n])
                written += n as uint64
            }
            var opts = fs.OpenOptions.new()
            opts.write(true).append(true).open(incompletePath.asStr()).await?
        } else {
            var opts = fs.OpenOptions.new()
            opts.write(true).create(true).truncate(true).open(incompletePath.asStr()).await?
        }

        client.emitProgress(&Progress {
            path: String.from(relPath),
            done: written,
            total: totalSize,
            filesDone,
            filesTotal,
        })

        var chunk: Vec<uint8> = vec[0 as uint8; 65536]
        var streamFailed: Option<io.Error> = None
        loop {
            match res.read(chunk.asMutSlice()).await {
                Ok(0) => break
                Ok(n) => {
                    let slice = &chunk.asSlice()[..n]
                    file.writeAll(slice).await?
                    hasher.update(slice)
                    written += n as uint64
                    client.emitProgress(&Progress {
                        path: String.from(relPath),
                        done: written,
                        total: totalSize,
                        filesDone,
                        filesTotal,
                    })
                }
                Err(e) => {
                    streamFailed = Some(e)
                    break
                }
            }
        }
        file.flush().await?

        if let Some(err) = streamFailed {
            if attempt + 1 < maxAttempts {
                attempt += 1
                time.sleep(Duration.fromMillis(retryBackoffMs(attempt))).await
                continue
            }
            return Err(Error.fromIo(err))
        }

        if let Some(expected) = totalSize {
            if written != expected {
                if written < expected && attempt + 1 < maxAttempts {
                    attempt += 1
                    time.sleep(Duration.fromMillis(retryBackoffMs(attempt))).await
                    continue
                }
                let _ = fs.removeFile(incompletePath.asStr()).await
                return Err(Error.fromString(
                    ErrorKind.Checksum,
                    format("{relPath}: size mismatch (expected {expected} bytes, got {written})"),
                ))
            }
        }

        // Verify hash (if total size wasn't known beforehand on a 40-hex git blob,
        // verify from disk now that final size is known).
        if isHexLen(meta.etag.asStr(), 40) && totalSize.isNone() {
            let pStr = incompletePath.asStr().toString()
            let etagStr = meta.etag.clone()
            let check = task.spawnBlocking(func() -> HfResult<Result<(), string>> {
                verifyFileMatchesEtag(pStr.asStr(), etagStr.asStr())
            }).await?
            if let Err(actual) = check {
                let _ = fs.removeFile(incompletePath.asStr()).await
                return Err(Error.fromString(
                    ErrorKind.Checksum,
                    format("{relPath}: git blob SHA-1 mismatch (expected {}, got {actual})", meta.etag),
                ))
            }
        } else if let Err(e) = hasher.verify(meta.etag.asStr(), relPath) {
            let _ = fs.removeFile(incompletePath.asStr()).await
            return Err(e)
        }

        fs.rename(incompletePath.asStr(), blobPath.asStr()).await?
        return Ok(())
    }
}

/// Blocking counterpart to `streamToBlobAsync`.
func streamToBlobBlocking(
    client: &Client,
    meta: &HeadMetadata,
    incompletePath: &Path,
    blobPath: &Path,
    relPath: &string,
    filesDone: uint,
    filesTotal: uint,
) -> HfResult<()> {
    if let Some(parent) = incompletePath.parent() {
        if !parent.isEmpty() {
            fs.createDirAllBlocking(parent)?
        }
    }
    let httpClient = client.apiHttpClient()
    let maxAttempts: uint = 5
    var attempt: uint = 0

    loop {
        let existingLen: uint64 = match fs.metadataBlocking(incompletePath.asStr()) {
            Ok(m) => m.len()
            Err(_) => 0
        }
        var req = http.Request.get(meta.location.asStr())?
        req = attachAuthIfAllowed(client, req, meta.location.asStr(), false)
        if existingLen > 0 {
            req = req.withRangeFrom(existingLen)
        }

        var res = match httpClient.sendStreamingBlocking(req) {
            Ok(r) => r
            Err(e) => {
                if attempt + 1 < maxAttempts {
                    attempt += 1
                    thread.sleep(Duration.fromMillis(retryBackoffMs(attempt)))
                    continue
                }
                return Err(Error.fromHttp(e))
            }
        }

        let status = res.status()
        let code = status.asUint16()
        if code == 429 && attempt + 1 < maxAttempts {
            let delay = parseRetryAfterMs(res.header("retry-after")).unwrapOr(retryBackoffMs(attempt + 1))
            attempt += 1
            thread.sleep(Duration.fromMillis(delay))
            continue
        }
        if code >= 500 && code < 600 && attempt + 1 < maxAttempts {
            attempt += 1
            thread.sleep(Duration.fromMillis(retryBackoffMs(attempt)))
            continue
        }
        if code == 416 && existingLen > 0 {
            let _ = fs.removeFileBlocking(incompletePath.asStr())
            continue
        }
        if !status.isSuccess() {
            return Err(mapHubError(status, res.headers(), client.hasToken(), relPath))
        }

        let resumed = existingLen > 0
            && status == http.StatusCode.PARTIAL_CONTENT
            && match res.contentRange() {
                Some(cr) => cr.start == Some(existingLen)
                None => false
            }

        let totalSize: Option<uint64> = match meta.size {
            Some(s) => Some(s)
            None => {
                if resumed {
                    match res.contentRange().andThen(func(cr) { cr.total }) {
                        Some(t) => Some(t)
                        None => res.contentLength().map(func(rem) { existingLen + rem })
                    }
                } else {
                    res.contentLength()
                }
            }
        }

        var hasher = StreamHasher.forEtag(meta.etag.asStr(), totalSize)
        var written: uint64 = 0

        var file = if resumed {
            var existingFile = fs.File.openBlocking(incompletePath.asStr())?
            var rbuf: Vec<uint8> = vec[0 as uint8; 65536]
            loop {
                let n = existingFile.readBlocking(rbuf.asMutSlice())?
                if n == 0 { break }
                hasher.update(&rbuf.asSlice()[..n])
                written += n as uint64
            }
            var opts = fs.OpenOptions.new()
            opts.write(true).append(true).openBlocking(incompletePath.asStr())?
        } else {
            var opts = fs.OpenOptions.new()
            opts.write(true).create(true).truncate(true).openBlocking(incompletePath.asStr())?
        }

        client.emitProgress(&Progress {
            path: String.from(relPath),
            done: written,
            total: totalSize,
            filesDone,
            filesTotal,
        })

        var chunk: Vec<uint8> = vec[0 as uint8; 65536]
        var streamFailed: Option<io.Error> = None
        loop {
            match res.readBlocking(chunk.asMutSlice()) {
                Ok(0) => break
                Ok(n) => {
                    let slice = &chunk.asSlice()[..n]
                    file.writeAllBlocking(slice)?
                    hasher.update(slice)
                    written += n as uint64
                    client.emitProgress(&Progress {
                        path: String.from(relPath),
                        done: written,
                        total: totalSize,
                        filesDone,
                        filesTotal,
                    })
                }
                Err(e) => {
                    streamFailed = Some(e)
                    break
                }
            }
        }
        file.flushBlocking()?

        if let Some(err) = streamFailed {
            if attempt + 1 < maxAttempts {
                attempt += 1
                thread.sleep(Duration.fromMillis(retryBackoffMs(attempt)))
                continue
            }
            return Err(Error.fromIo(err))
        }

        if let Some(expected) = totalSize {
            if written != expected {
                if written < expected && attempt + 1 < maxAttempts {
                    attempt += 1
                    thread.sleep(Duration.fromMillis(retryBackoffMs(attempt)))
                    continue
                }
                let _ = fs.removeFileBlocking(incompletePath.asStr())
                return Err(Error.fromString(
                    ErrorKind.Checksum,
                    format("{relPath}: size mismatch (expected {expected} bytes, got {written})"),
                ))
            }
        }

        if isHexLen(meta.etag.asStr(), 40) && totalSize.isNone() {
            if let Err(actual) = verifyFileMatchesEtag(incompletePath.asStr(), meta.etag.asStr())? {
                let _ = fs.removeFileBlocking(incompletePath.asStr())
                return Err(Error.fromString(
                    ErrorKind.Checksum,
                    format("{relPath}: git blob SHA-1 mismatch (expected {}, got {actual})", meta.etag),
                ))
            }
        } else if let Err(e) = hasher.verify(meta.etag.asStr(), relPath) {
            let _ = fs.removeFileBlocking(incompletePath.asStr())
            return Err(e)
        }

        fs.renameBlocking(incompletePath.asStr(), blobPath.asStr())?
        return Ok(())
    }
}

// --- Local-dir metadata helpers (`--local-dir` mode) ---

func localDirMetaPath(localDir: &Path, relPath: &string) -> Path {
    localDir
        .join(".cache")
        .join("huggingface")
        .join("download")
        .join(format("{relPath}.metadata").asStr())
}

func localDirMatches(localDir: &Path, relPath: &string, expectedEtag: &string) -> bool {
    let dest = localDir.join(relPath)
    if !fs.existsBlocking(dest.asStr()) {
        return false
    }
    let mp = localDirMetaPath(localDir, relPath)
    match fs.readTextBlocking(mp.asStr()) {
        Ok(text) => {
            var lineIdx: uint = 0
            for line in text.lines() {
                if lineIdx == 1 {
                    return line.trim() == expectedEtag
                }
                lineIdx += 1
            }
            false
        }
        Err(_) => false
    }
}

func writeLocalDirMetaBlocking(localDir: &Path, relPath: &string, commit: &string, etag: &string, size: uint64) -> HfResult<()> {
    let mp = localDirMetaPath(localDir, relPath)
    if let Some(parent) = mp.parent() {
        if !parent.isEmpty() {
            fs.createDirAllBlocking(parent)?
        }
    }
    let body = format("{commit}\n{etag}\n{size}\n")
    fs.writeTextBlocking(mp.asStr(), body.asStr())?
    Ok(())
}

// --- Core single-file download (shared by `downloadFile` and `downloadSnapshot`) ---

async func downloadFileInner(
    client: &Client,
    id: &RepoId,
    rev: &string,
    relPath: &string,
    force: bool,
    localDir: Option<&Path>,
    filesDone: uint,
    filesTotal: uint,
) -> HfResult<Path> {
    let cache = client.cache()

    if client.offline {
        if let Some(ld) = localDir {
            let dest = ld.join(relPath)
            if fs.exists(dest.asStr()).await {
                return Ok(dest)
            }
        }
        match cache.find(id, rev, relPath)? {
            Some(p) => return Ok(p)
            None => {
                return Err(Error.fromString(
                    ErrorKind.NotCached,
                    format("{id}@{rev}/{relPath}: not in cache and offline mode is enabled"),
                ))
            }
        }
    }

    let meta = headFile(client, id, rev, relPath).await?

    // Local-dir mode: real files in `localDir` with `.cache/huggingface/download/*.metadata`.
    if let Some(ld) = localDir {
        let dest = ld.join(relPath)
        if !force && localDirMatches(ld, relPath, meta.etag.asStr()) {
            return Ok(dest)
        }
        if let Some(parent) = dest.parent() {
            if !parent.isEmpty() {
                fs.createDirAll(parent).await?
            }
        }
        let inc = ld
            .join(".cache")
            .join("huggingface")
            .join("download")
            .join(format("{}.incomplete", meta.etag).asStr())
        streamToBlobAsync(client, &meta, &inc, &dest, relPath, filesDone, filesTotal).await?
        let finalSize = match fs.metadata(dest.asStr()).await {
            Ok(m) => m.len()
            Err(_) => meta.size.unwrapOr(0)
        }
        let ldOwned = ld.clone()
        let rpOwned = String.from(relPath)
        let commitOwned = meta.commit.clone()
        let etagOwned = meta.etag.clone()
        task.spawnBlocking(func() -> HfResult<()> {
            writeLocalDirMetaBlocking(&ldOwned, rpOwned.asStr(), commitOwned.asStr(), etagOwned.asStr(), finalSize)
        }).await?
        return Ok(dest)
    }

    // Shared cache mode.
    let cacheForRef = cache.clone()
    let idForRef = id.clone()
    let revForRef = String.from(rev)
    let commitForRef = meta.commit.clone()
    task.spawnBlocking(func() -> HfResult<()> {
        writeRefBlocking(&cacheForRef, &idForRef, revForRef.asStr(), commitForRef.asStr())
    }).await?

    let lockPath = cache.lockPath(id, meta.etag.asStr())
    if let Some(lp) = lockPath.parent() {
        if !lp.isEmpty() {
            fs.createDirAll(lp).await?
        }
    }
    var lockOpts = fs.OpenOptions.new()
    var lockFile = lockOpts.read(true).write(true).create(true).open(lockPath.asStr()).await?
    lockFile.lock().await?

    let blobPath = cache.blobPath(id, meta.etag.asStr())
    let incompletePath = cache.incompletePath(id, meta.etag.asStr())
    let snapPath = cache.snapshotFile(id, meta.commit.asStr(), relPath)

    let blobExists = fs.exists(blobPath.asStr()).await
    let downloadRes = if force || !blobExists {
        streamToBlobAsync(client, &meta, &incompletePath, &blobPath, relPath, filesDone, filesTotal).await
    } else {
        Ok(())
    }

    if let Err(e) = downloadRes {
        let _ = lockFile.unlock().await
        return Err(e)
    }

    let bpClone = blobPath.clone()
    let spClone = snapPath.clone()
    let rpClone = String.from(relPath)
    let etagClone = meta.etag.clone()
    let disableSym = cache.disableSymlinks
    let linkRes = task.spawnBlocking(func() -> HfResult<()> {
        linkOrCopyBlobBlocking(&bpClone, &spClone, rpClone.asStr(), etagClone.asStr(), disableSym)
    }).await

    let _ = lockFile.unlock().await
    linkRes?
    Ok(snapPath)
}

func downloadFileInnerBlocking(
    client: &Client,
    id: &RepoId,
    rev: &string,
    relPath: &string,
    force: bool,
    localDir: Option<&Path>,
    filesDone: uint,
    filesTotal: uint,
) -> HfResult<Path> {
    let cache = client.cache()

    if client.offline {
        if let Some(ld) = localDir {
            let dest = ld.join(relPath)
            if fs.existsBlocking(dest.asStr()) {
                return Ok(dest)
            }
        }
        match cache.find(id, rev, relPath)? {
            Some(p) => return Ok(p)
            None => {
                return Err(Error.fromString(
                    ErrorKind.NotCached,
                    format("{id}@{rev}/{relPath}: not in cache and offline mode is enabled"),
                ))
            }
        }
    }

    let meta = headFileBlocking(client, id, rev, relPath)?

    if let Some(ld) = localDir {
        let dest = ld.join(relPath)
        if !force && localDirMatches(ld, relPath, meta.etag.asStr()) {
            return Ok(dest)
        }
        if let Some(parent) = dest.parent() {
            if !parent.isEmpty() {
                fs.createDirAllBlocking(parent)?
            }
        }
        let inc = ld
            .join(".cache")
            .join("huggingface")
            .join("download")
            .join(format("{}.incomplete", meta.etag).asStr())
        streamToBlobBlocking(client, &meta, &inc, &dest, relPath, filesDone, filesTotal)?
        let finalSize = match fs.metadataBlocking(dest.asStr()) {
            Ok(m) => m.len()
            Err(_) => meta.size.unwrapOr(0)
        }
        writeLocalDirMetaBlocking(ld, relPath, meta.commit.asStr(), meta.etag.asStr(), finalSize)?
        return Ok(dest)
    }

    writeRefBlocking(&cache, id, rev, meta.commit.asStr())?

    let lockPath = cache.lockPath(id, meta.etag.asStr())
    if let Some(lp) = lockPath.parent() {
        if !lp.isEmpty() {
            fs.createDirAllBlocking(lp)?
        }
    }
    var lockOpts = fs.OpenOptions.new()
    var lockFile = lockOpts.read(true).write(true).create(true).openBlocking(lockPath.asStr())?
    lockFile.lockBlocking()?

    let blobPath = cache.blobPath(id, meta.etag.asStr())
    let incompletePath = cache.incompletePath(id, meta.etag.asStr())
    let snapPath = cache.snapshotFile(id, meta.commit.asStr(), relPath)

    let downloadRes = if force || !fs.existsBlocking(blobPath.asStr()) {
        streamToBlobBlocking(client, &meta, &incompletePath, &blobPath, relPath, filesDone, filesTotal)
    } else {
        Ok(())
    }

    if let Err(e) = downloadRes {
        let _ = lockFile.unlockBlocking()
        return Err(e)
    }

    let linkRes = linkOrCopyBlobBlocking(
        &blobPath,
        &snapPath,
        relPath,
        meta.etag.asStr(),
        cache.disableSymlinks,
    )
    let _ = lockFile.unlockBlocking()
    linkRes?
    Ok(snapPath)
}

// --- Public download & snapshot methods on Repo ---

implement Repo {
    /// Downloads a single file into the shared cache (or returns it from cache)
    /// and returns its local path.
    public async func downloadFile(&self, path: &string) -> HfResult<Path> {
        let client = self.client.clone()
        let id = self.id.clone()
        let rev = self.revision.clone()
        let rel = String.from(path)
        Box.pin(async {
            downloadFileInner(&client, &id, rev.asStr(), rel.asStr(), false, None, 0, 1).await
        }).await
    }

    /// Blocking form of `Repo.downloadFile()`.
    public func downloadFileBlocking(&self, path: &string) -> HfResult<Path> {
        downloadFileInnerBlocking(&self.client, &self.id, self.revision.asStr(), path, false, None, 0, 1)
    }

    /// Computes what `downloadSnapshot` would fetch vs what is already cached,
    /// without downloading any files (`hf download --dry-run`).
    public async func planSnapshot(&self, options: &SnapshotOptions) -> HfResult<SnapshotPlan> {
        let repo = self.clone()
        let opts = options.clone()
        Box.pin(async {
            let info = repo.info().await?
            let commit = if info.commit.isEmpty() { repo.revision.clone() } else { info.commit.clone() }
            let entries = repo.clone().withRevision(commit.asStr()).listFiles().await?
            Ok(buildSnapshotPlan(&repo.client.cache(), &repo.id, commit, &entries, &opts))
        }).await
    }

    /// Blocking form of `Repo.planSnapshot()`.
    public func planSnapshotBlocking(&self, options: &SnapshotOptions) -> HfResult<SnapshotPlan> {
        let info = self.infoBlocking()?
        let commit = if info.commit.isEmpty() { self.revision.clone() } else { info.commit.clone() }
        let entries = self.clone().withRevision(commit.asStr()).listFilesBlocking()?
        Ok(buildSnapshotPlan(&self.client.cache(), &self.id, commit, &entries, options))
    }

    /// Downloads all matching files in the repository concurrently (up to
    /// `Client.withConcurrency`, default 8) and returns the resulting `Snapshot`.
    public async func downloadSnapshot(&self, options: &SnapshotOptions) -> HfResult<Snapshot> {
        let repo = self.clone()
        let opts = options.clone()
        Box.pin(async {
            downloadSnapshotInner(&repo, &opts).await
        }).await
    }
}

async func downloadSnapshotInner(repo: &Repo, options: &SnapshotOptions) -> HfResult<Snapshot> {
        let cache = repo.client.cache()
        if repo.client.offline {
            return offlineSnapshot(&cache, &repo.id, repo.revision.asStr(), options)
        }

        let info = repo.info().await?
        let commit = if info.commit.isEmpty() { repo.revision.clone() } else { info.commit.clone() }
        let entries = repo.clone().withRevision(commit.asStr()).listFiles().await?

        var selected: Vec<string> = Vec.new()
        var i: uint = 0
        while i < entries.len() {
            let p = entries[i].path()
            if matchesFilters(p, options.include(), options.exclude()) {
                selected.push(String.from(p))
            }
            i += 1
        }

        let outDir = match options.localDir() {
            Some(ld) => {
                fs.createDirAll(ld.asStr()).await?
                ld.clone()
            }
            None => {
                let cCopy = cache.clone()
                let idCopy = repo.id.clone()
                let revCopy = repo.revision.clone()
                let commitCopy = commit.clone()
                task.spawnBlocking(func() -> HfResult<()> {
                    writeRefBlocking(&cCopy, &idCopy, revCopy.asStr(), commitCopy.asStr())
                }).await?
                let dir = cache.snapshotDir(&repo.id, commit.asStr())
                fs.createDirAll(dir.asStr()).await?
                dir
            }
        }

        let totalFiles = selected.len()
        if totalFiles > 0 {
            let workerCount = if repo.client.concurrency < totalFiles {
                repo.client.concurrency
            } else {
                totalFiles
            }
            let filesArc = Arc.new(selected.clone())
            let nextIdx = Arc.new(Mutex.new(0 as uint))
            let doneCount = Arc.new(Mutex.new(0 as uint))
            let firstErr: Arc<Mutex<Option<Error>>> = Arc.new(Mutex.new(None))

            var handles: Vec<task.TaskHandle<()>> = Vec.withCapacity(workerCount)
            var w: uint = 0
            while w < workerCount {
                let client = repo.client.clone()
                let repoId = repo.id.clone()
                let commitRef = commit.clone()
                let localDirOpt = options.localDir.clone()
                let force = options.force
                let files = filesArc.clone()
                let cursor = nextIdx.clone()
                let done = doneCount.clone()
                let errSlot = firstErr.clone()

                let h = task.spawn(async {
                    loop {
                        if errSlot.lock().isSome() {
                            break
                        }
                        let idx = {
                            var guard = cursor.lock()
                            let cur = *guard
                            if cur >= files.len() {
                                break
                            }
                            *guard = cur + 1
                            cur
                        }
                        let path = files[idx].asStr()
                        let curDone = *done.lock()
                        let res = downloadFileInner(
                            &client,
                            &repoId,
                            commitRef.asStr(),
                            path,
                            force,
                            localDirOpt.asRef(),
                            curDone,
                            files.len(),
                        ).await
                        match res {
                            Ok(_) => {
                                var d = done.lock()
                                *d += 1
                            }
                            Err(e) => {
                                var eg = errSlot.lock()
                                if eg.isNone() {
                                    *eg = Some(e)
                                }
                                break
                            }
                        }
                    }
                })
                handles.push(h)
                w += 1
            }

            for h in handles {
                h.await
            }
            let maybeErr = firstErr.lock().take()
            if let Some(e) = maybeErr {
                return Err(e)
            }
        }

        Ok(Snapshot {
            dir: outDir,
            commit,
            files: selected,
        })
}

implement Repo {

    /// Blocking form of `Repo.downloadSnapshot()`.
    public func downloadSnapshotBlocking(&self, options: &SnapshotOptions) -> HfResult<Snapshot> {
        let cache = self.client.cache()
        if self.client.offline {
            return offlineSnapshot(&cache, &self.id, self.revision.asStr(), options)
        }

        let info = self.infoBlocking()?
        let commit = if info.commit.isEmpty() { self.revision.clone() } else { info.commit.clone() }
        let entries = self.clone().withRevision(commit.asStr()).listFilesBlocking()?

        var selected: Vec<string> = Vec.new()
        var i: uint = 0
        while i < entries.len() {
            let p = entries[i].path()
            if matchesFilters(p, options.include(), options.exclude()) {
                selected.push(String.from(p))
            }
            i += 1
        }

        let outDir = match options.localDir() {
            Some(ld) => {
                fs.createDirAllBlocking(ld.asStr())?
                ld.clone()
            }
            None => {
                writeRefBlocking(&cache, &self.id, self.revision.asStr(), commit.asStr())?
                let dir = cache.snapshotDir(&self.id, commit.asStr())
                fs.createDirAllBlocking(dir.asStr())?
                dir
            }
        }

        var idx: uint = 0
        while idx < selected.len() {
            let _ = downloadFileInnerBlocking(
                &self.client,
                &self.id,
                commit.asStr(),
                selected[idx].asStr(),
                options.force,
                options.localDir(),
                idx,
                selected.len(),
            )?
            idx += 1
        }

        Ok(Snapshot {
            dir: outDir,
            commit,
            files: selected,
        })
    }
}

func buildSnapshotPlan(
    cache: &Cache,
    id: &RepoId,
    commit: string,
    entries: &[FileEntry],
    options: &SnapshotOptions,
) -> SnapshotPlan {
    var files: Vec<PlannedFile> = Vec.new()
    var downloadBytes: uint64 = 0
    var cachedBytes: uint64 = 0
    var i: uint = 0
    while i < entries.len() {
        let e = &entries[i]
        let p = e.path()
        if matchesFilters(p, options.include(), options.exclude()) {
            let etag = e.expectedEtag()
            let isCached = if options.force {
                false
            } else if let Some(ld) = options.localDir() {
                localDirMatches(ld, p, etag)
            } else {
                (!etag.isEmpty() && fs.existsBlocking(cache.blobPath(id, etag).asStr()))
                    || fs.existsBlocking(cache.snapshotFile(id, commit.asStr(), p).asStr())
            }
            if isCached {
                cachedBytes += e.size
            } else {
                downloadBytes += e.size
            }
            files.push(PlannedFile {
                path: String.from(p),
                size: e.size,
                cached: isCached,
            })
        }
        i += 1
    }
    SnapshotPlan {
        commit,
        files,
        downloadBytes,
        cachedBytes,
    }
}

func offlineSnapshot(
    cache: &Cache,
    id: &RepoId,
    rev: &string,
    options: &SnapshotOptions,
) -> HfResult<Snapshot> {
    if let Some(ld) = options.localDir() {
        if fs.isDirBlocking(ld.asStr()) {
            var all: Vec<string> = Vec.new()
            collectFilesRecursive(ld.asStr(), "", &mut all)?
            var filtered: Vec<string> = Vec.new()
            var i: uint = 0
            while i < all.len() {
                let p = all[i].asStr()
                if !p.startsWith(".cache/") && matchesFilters(p, options.include(), options.exclude()) {
                    filtered.push(String.from(p))
                }
                i += 1
            }
            return Ok(Snapshot { dir: ld.clone(), commit: String.from(rev), files: filtered })
        }
    }
    let Some(commit) = cache.resolveCommit(id, rev)? else {
        return Err(Error.fromString(
            ErrorKind.NotCached,
            format("{id}@{rev}: snapshot not in cache and offline mode is enabled"),
        ))
    }
    let dir = cache.snapshotDir(id, commit.asStr())
    if !fs.isDirBlocking(dir.asStr()) {
        return Err(Error.fromString(
            ErrorKind.NotCached,
            format("{id}@{commit}: snapshot directory missing in cache"),
        ))
    }
    var all: Vec<string> = Vec.new()
    collectFilesRecursive(dir.asStr(), "", &mut all)?
    var filtered: Vec<string> = Vec.new()
    var i: uint = 0
    while i < all.len() {
        if matchesFilters(all[i].asStr(), options.include(), options.exclude()) {
            filtered.push(all[i].clone())
        }
        i += 1
    }
    Ok(Snapshot { dir, commit, files: filtered })
}
