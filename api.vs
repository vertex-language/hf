// Hugging Face Hub JSON API endpoints: repo info, paginated file tree,
// file existence, and whoami.

package hf

import { Debug } from "fmt"
import { Duration } from "time"
import "time"
import { Url, EncodeSet, percentEncode } from "url"
import { Bytes } from "bytes"
import http from "http"
import json from "json"
import "task"
import "thread"

/// LFS pointer metadata on a `FileEntry`.
@derive(Clone, PartialEq, Eq, Debug)
public struct LfsInfo {
    sha256: string
    size: uint64
}

implement LfsInfo {
    public func sha256(&self) -> &string { self.sha256.asStr() }
    public func size(&self) -> uint64 { self.size }
}

/// One file returned by `Repo.listFiles`.
@derive(Clone, Debug)
public struct FileEntry {
    path: string
    size: uint64
    oid: string
    lfs: Option<LfsInfo>
    xetHash: Option<string>
}

implement FileEntry {
    public func path(&self) -> &string { self.path.asStr() }
    public func size(&self) -> uint64 { self.size }
    public func oid(&self) -> &string { self.oid.asStr() }
    public func lfs(&self) -> Option<&LfsInfo> { self.lfs.asRef() }
    public func xetHash(&self) -> Option<&string> {
        match &self.xetHash {
            Some(s) => Some(s.asStr())
            None => None
        }
    }

    /// Expected blob etag in the shared cache (`lfs.sha256` for LFS/Xet files,
    /// otherwise the git blob SHA-1 `oid`).
    internal func expectedEtag(&self) -> &string {
        match &self.lfs {
            Some(l) => l.sha256.asStr()
            None => self.oid.asStr()
        }
    }
}

/// Repository metadata returned by `Repo.info`.
@derive(Clone, Debug)
public struct RepoInfo {
    id: string
    commit: string
    private: bool
    gated: bool
    tags: Vec<string>
    lastModified: Option<string>
    files: Vec<string>
    raw: json.Value
}

implement RepoInfo {
    public func id(&self) -> &string { self.id.asStr() }
    public func commit(&self) -> &string { self.commit.asStr() }
    public func isPrivate(&self) -> bool { self.private }
    public func isGated(&self) -> bool { self.gated }
    public func tags(&self) -> &[string] { self.tags.asSlice() }
    public func lastModified(&self) -> Option<&string> {
        match &self.lastModified {
            Some(s) => Some(s.asStr())
            None => None
        }
    }
    public func files(&self) -> &[string] { self.files.asSlice() }
    public func raw(&self) -> &json.Value { &self.raw }
}

/// Authenticated account info returned by `Client.whoami`.
@derive(Clone, Debug)
public struct WhoAmI {
    name: string
    fullName: Option<string>
    accountType: string
    raw: json.Value
}

implement WhoAmI {
    public func name(&self) -> &string { self.name.asStr() }
    public func fullName(&self) -> Option<&string> {
        match &self.fullName {
            Some(s) => Some(s.asStr())
            None => None
        }
    }
    public func accountType(&self) -> &string { self.accountType.asStr() }
    public func raw(&self) -> &json.Value { &self.raw }
}

// --- URL building and header helpers ---

internal func encodeRevSegment(rev: &string) -> string {
    let cow = percentEncode(rev, EncodeSet.Component)
    String.from(&*cow)
}

internal func encodeFilePath(path: &string) -> string {
    var out = String.new()
    var start: uint = 0
    let b = path.asBytes()
    var i: uint = 0
    while i <= b.len() {
        if i == b.len() || b[i] == b'/' {
            if start > 0 {
                out.push('/')
            }
            let seg = &path[start..i]
            let enc = percentEncode(seg, EncodeSet.Component)
            out.pushStr(&*enc)
            start = i + 1
        }
        i += 1
    }
    out
}

internal func resolveFileUrl(endpoint: &string, id: &RepoId, rev: &string, path: &string) -> string {
    let prefix = id.repoType.resolvePrefix()
    let repoStr = id.id()
    let encRev = encodeRevSegment(rev)
    let encPath = encodeFilePath(path)
    format("{endpoint}/{prefix}{repoStr}/resolve/{encRev}/{encPath}")
}

internal func repoInfoUrl(endpoint: &string, id: &RepoId, rev: &string) -> string {
    let plural = id.repoType.plural()
    let repoStr = id.id()
    let encRev = encodeRevSegment(rev)
    format("{endpoint}/api/{plural}/{repoStr}/revision/{encRev}")
}

internal func treeUrl(endpoint: &string, id: &RepoId, rev: &string) -> string {
    let plural = id.repoType.plural()
    let repoStr = id.id()
    let encRev = encodeRevSegment(rev)
    format("{endpoint}/api/{plural}/{repoStr}/tree/{encRev}?recursive=true")
}

internal func whoamiUrl(endpoint: &string) -> string {
    format("{endpoint}/api/whoami-v2")
}

/// Returns `true` if `a` and `b` have the exact same scheme, host, and port.
internal func sameOrigin(a: &string, b: &string) -> bool {
    let Ok(ua) = Url.parse(a) else { return false }
    let Ok(ub) = Url.parse(b) else { return false }
    ua.scheme() == ub.scheme()
        && ua.hostStr() == ub.hostStr()
        && ua.portOrDefault() == ub.portOrDefault()
}

/// Resolves a possibly-relative `Location` header against `baseUrl`.
internal func resolveLocationUrl(baseUrl: &string, location: &string) -> HfResult<string> {
    let base = Url.parse(baseUrl)?
    let next = base.resolve(location)?
    Ok(String.from(next.asStr()))
}

/// Parses `Link: <https://...>; rel="next"` headers and returns the next URL.
internal func parseNextLink(linkHeader: &string) -> Option<string> {
    var rest = linkHeader
    loop {
        let Some(lt) = rest.find("<") else {
            return None
        }
        let afterLt = &rest[lt + 1..]
        let Some(gt) = afterLt.find(">") else {
            return None
        }
        let target = (&afterLt[..gt]).trim()
        let afterGt = &afterLt[gt + 1..]
        let (params, nextRest) = match afterGt.find(",") {
            Some(comma) => (&afterGt[..comma], &afterGt[comma + 1..])
            None => (afterGt, "")
        }
        if params.contains("rel=\"next\"") || params.contains("rel=next") {
            return Some(String.from(target))
        }
        if nextRest.isEmpty() {
            return None
        }
        rest = nextRest
    }
}

/// Parses `Retry-After` (in integer seconds), returning a capped retry delay.
internal func parseRetryAfterMs(header: Option<&string>) -> Option<uint64> {
    let Some(v) = header else { return None }
    let Some(secs) = parseUint64(v.trim()) else { return None }
    let capped = if secs > 60 { 60 } else { secs }
    Some(capped * 1000)
}

internal func retryBackoffMs(attempt: uint) -> uint64 {
    let base: uint64 = 100
    let shift = if attempt > 5 { 5 } else { attempt }
    base << shift
}

internal func attachAuthIfAllowed(
    client: &Client,
    var req: http.Request,
    targetUrl: &string,
    forceAuth: bool,
) -> http.Request {
    req = req.withHeader("user-agent", "vertex-hf/0.1.0")
    if !sameOrigin(client.endpoint.asStr(), targetUrl) {
        return req
    }
    if !forceAuth && client.disableImplicitToken {
        return req
    }
    if let Some(tok) = &client.token {
        let val = format("Bearer {}", tok.exposeSecret())
        req = req.withHeader("authorization", val.asStr())
    }
    req
}

/// Maps a non-success Hub HTTP status and `x-error-code` / `x-error-message`
/// headers to an `hf.Error`.
internal func mapHubError(
    status: http.StatusCode,
    headers: &http.HeaderMap,
    hasToken: bool,
    context: &string,
) -> Error {
    let code = status.asUint16()
    let errCode = headers.get("x-error-code").unwrapOr("")
    let errMsg = headers.get("x-error-message").unwrapOr("")

    if errCode == "GatedRepo" {
        let msg = if errMsg.isEmpty() {
            format("{context}: repository is gated; accept its terms on the Hugging Face website and log in with a token")
        } else {
            format("{context}: gated repository ({errMsg})")
        }
        return Error.fromString(ErrorKind.GatedRepo, msg)
    }
    if errCode == "EntryNotFound" {
        let msg = if errMsg.isEmpty() {
            format("{context}: entry not found")
        } else {
            format("{context}: {errMsg}")
        }
        return Error.fromString(ErrorKind.EntryNotFound, msg)
    }
    if errCode == "RevisionNotFound" {
        let msg = if errMsg.isEmpty() {
            format("{context}: revision not found")
        } else {
            format("{context}: {errMsg}")
        }
        return Error.fromString(ErrorKind.RevisionNotFound, msg)
    }

    if code == 401 {
        if errCode.isEmpty() {
            if hasToken {
                return Error.fromString(
                    ErrorKind.RepoNotFound,
                    format("{context}: not found, or your token can't read it"),
                )
            } else {
                return Error.fromString(
                    ErrorKind.RepoNotFound,
                    format("{context}: not found, or private: log in with a token that can read it"),
                )
            }
        }
        let msg = if errMsg.isEmpty() {
            format("{context}: unauthorized ({errCode})")
        } else {
            format("{context}: unauthorized ({errMsg})")
        }
        return Error.fromString(ErrorKind.Unauthorized, msg)
    }
    if code == 403 {
        let msg = if errMsg.isEmpty() {
            format("{context}: forbidden")
        } else {
            format("{context}: forbidden ({errMsg})")
        }
        return Error.fromString(ErrorKind.Forbidden, msg)
    }
    if code == 404 {
        let msg = if errMsg.isEmpty() {
            format("{context}: not found")
        } else {
            format("{context}: {errMsg}")
        }
        return Error.fromString(ErrorKind.RepoNotFound, msg)
    }
    if code == 429 {
        let msg = if errMsg.isEmpty() {
            format("{context}: rate limited by Hub (HTTP 429)")
        } else {
            format("{context}: rate limited ({errMsg})")
        }
        return Error.fromString(ErrorKind.RateLimited, msg)
    }

    let detail = if errMsg.isEmpty() {
        format("HTTP {status}")
    } else {
        format("HTTP {status}: {errMsg}")
    }
    Error.fromString(ErrorKind.InvalidResponse, format("{context}: {detail}"))
}

// --- API request execution with retry + implicit-token fallback ---

internal async func sendApiGet(
    client: &Client,
    url: &string,
    forceAuth: bool,
    context: &string,
) -> HfResult<http.Response> {
    if client.offline {
        return Err(Error.fromString(
            ErrorKind.Offline,
            format("{context}: offline mode is enabled and cannot reach the network"),
        ))
    }
    let httpClient = client.apiHttpClient()
    var useAuth = forceAuth || !client.disableImplicitToken
    var attempt: uint = 0
    loop {
        let req = attachAuthIfAllowed(client, http.Request.get(url)?, url, useAuth)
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
        if !res.status().isSuccess() {
            return Err(mapHubError(res.status(), res.headers(), useAuth && client.hasToken(), context))
        }
        return Ok(res)
    }
}

internal func sendApiGetBlocking(
    client: &Client,
    url: &string,
    forceAuth: bool,
    context: &string,
) -> HfResult<http.Response> {
    if client.offline {
        return Err(Error.fromString(
            ErrorKind.Offline,
            format("{context}: offline mode is enabled and cannot reach the network"),
        ))
    }
    let httpClient = client.apiHttpClient()
    var useAuth = forceAuth || !client.disableImplicitToken
    var attempt: uint = 0
    loop {
        let req = attachAuthIfAllowed(client, http.Request.get(url)?, url, useAuth)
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
        if !res.status().isSuccess() {
            return Err(mapHubError(res.status(), res.headers(), useAuth && client.hasToken(), context))
        }
        return Ok(res)
    }
}

// --- JSON response parsers ---

func parseRepoInfo(body: &[uint8], fallbackId: &RepoId) -> HfResult<RepoInfo> {
    let raw: json.Value = json.fromSlice(body)?
    let Some(obj) = raw.asObject() else {
        return Err(Error.new(ErrorKind.InvalidResponse, "repo info response is not a JSON object"))
    }
    let id = match obj.get("id").andThen(func(v) { v.asStr() }) {
        Some(s) => String.from(s)
        None => fallbackId.id()
    }
    let commit = match obj.get("sha").andThen(func(v) { v.asStr() }) {
        Some(s) => String.from(s)
        None => String.new()
    }
    let private = match obj.get("private").andThen(func(v) { v.asBool() }) {
        Some(b) => b
        None => false
    }
    let gated = match obj.get("gated") {
        Some(v) => match v.asBool() {
            Some(b) => b
            None => match v.asStr() {
                Some(s) => !s.isEmpty() && s != "false"
                None => false
            }
        }
        None => false
    }
    var tags: Vec<string> = Vec.new()
    if let Some(arr) = obj.get("tags").andThen(func(v) { v.asArray() }) {
        var i: uint = 0
        while i < arr.len() {
            if let Some(s) = arr[i].asStr() {
                tags.push(String.from(s))
            }
            i += 1
        }
    }
    let lastModified = match obj.get("lastModified").andThen(func(v) { v.asStr() }) {
        Some(s) => Some(String.from(s))
        None => None
    }
    var files: Vec<string> = Vec.new()
    if let Some(siblings) = obj.get("siblings").andThen(func(v) { v.asArray() }) {
        var i: uint = 0
        while i < siblings.len() {
            if let Some(name) = siblings[i].get("rfilename").andThen(func(v) { v.asStr() }) {
                files.push(String.from(name))
            }
            i += 1
        }
    }
    Ok(RepoInfo { id, commit, private, gated, tags, lastModified, files, raw })
}

func parseTreePage(body: &[uint8], out: &mut Vec<FileEntry>) -> HfResult<()> {
    let raw: json.Value = json.fromSlice(body)?
    let Some(arr) = raw.asArray() else {
        return Err(Error.new(ErrorKind.InvalidResponse, "tree response is not a JSON array"))
    }
    var i: uint = 0
    while i < arr.len() {
        let item = &arr[i]
        let kind = item.get("type").andThen(func(v) { v.asStr() }).unwrapOr("file")
        if kind == "file" {
            let Some(path) = item.get("path").andThen(func(v) { v.asStr() }) else {
                i += 1
                continue
            }
            let size = item.get("size").andThen(func(v) { v.asU64() }).unwrapOr(0)
            let oid = String.from(item.get("oid").andThen(func(v) { v.asStr() }).unwrapOr(""))
            let lfs = match item.get("lfs").andThen(func(v) { v.asObject() }) {
                Some(lobj) => {
                    let sha = lobj.get("oid").andThen(func(v) { v.asStr() })
                    let lsize = lobj.get("size").andThen(func(v) { v.asU64() }).unwrapOr(size)
                    match sha {
                        Some(s) => Some(LfsInfo { sha256: String.from(s), size: lsize })
                        None => None
                    }
                }
                None => None
            }
            let xetHash = match item.get("xetHash").andThen(func(v) { v.asStr() }) {
                Some(s) => Some(String.from(s))
                None => None
            }
            out.push(FileEntry {
                path: String.from(path),
                size,
                oid,
                lfs,
                xetHash,
            })
        }
        i += 1
    }
    Ok(())
}

func parseWhoAmI(body: &[uint8]) -> HfResult<WhoAmI> {
    let raw: json.Value = json.fromSlice(body)?
    let Some(obj) = raw.asObject() else {
        return Err(Error.new(ErrorKind.InvalidResponse, "whoami response is not a JSON object"))
    }
    if let Some(errMsg) = obj.get("error").andThen(func(v) { v.asStr() }) {
        return Err(Error.fromString(ErrorKind.Unauthorized, format("whoami: {errMsg}")))
    }
    let name = match obj.get("name").andThen(func(v) { v.asStr() }) {
        Some(s) => String.from(s)
        None => return Err(Error.new(ErrorKind.InvalidResponse, "whoami response missing `name`"))
    }
    let fullName = match obj.get("fullname").andThen(func(v) { v.asStr() }) {
        Some(s) => Some(String.from(s))
        None => None
    }
    let accountType = match obj.get("type").andThen(func(v) { v.asStr() }) {
        Some(s) => String.from(s)
        None => String.from("user")
    }
    Ok(WhoAmI { name, fullName, accountType, raw })
}

// --- Public API methods on Client and Repo ---

implement Client {
    /// Returns identity information for the configured authentication token.
    public async func whoami(&self) -> HfResult<WhoAmI> {
        let client = self.clone()
        Box.pin(async {
            let url = whoamiUrl(client.endpoint.asStr())
            let res = sendApiGet(&client, url.asStr(), true, "whoami").await?
            parseWhoAmI(res.body().asSlice())
        }).await
    }

    /// Blocking form of `Client.whoami()`.
    public func whoamiBlocking(&self) -> HfResult<WhoAmI> {
        let url = whoamiUrl(self.endpoint.asStr())
        let res = sendApiGetBlocking(self, url.asStr(), true, "whoami")?
        parseWhoAmI(res.body().asSlice())
    }
}

implement Repo {
    /// Fetches repository metadata (commit hash, privacy, gated status, tags, files).
    public async func info(&self) -> HfResult<RepoInfo> {
        let repo = self.clone()
        Box.pin(async {
            let url = repoInfoUrl(repo.client.endpoint.asStr(), &repo.id, repo.revision.asStr())
            let ctx = format("{}@{}", repo.id, repo.revision)
            let res = sendApiGet(&repo.client, url.asStr(), false, ctx.asStr()).await?
            parseRepoInfo(res.body().asSlice(), &repo.id)
        }).await
    }

    /// Blocking form of `Repo.info()`.
    public func infoBlocking(&self) -> HfResult<RepoInfo> {
        let url = repoInfoUrl(self.client.endpoint.asStr(), &self.id, self.revision.asStr())
        let ctx = format("{}@{}", self.id, self.revision)
        let res = sendApiGetBlocking(&self.client, url.asStr(), false, ctx.asStr())?
        parseRepoInfo(res.body().asSlice(), &self.id)
    }

    /// Lists every file in the repository at this revision, following every
    /// `Link: <...>; rel="next"` pagination header.
    public async func listFiles(&self) -> HfResult<Vec<FileEntry>> {
        let repo = self.clone()
        Box.pin(async {
            var nextUrl = treeUrl(repo.client.endpoint.asStr(), &repo.id, repo.revision.asStr())
            let ctx = format("{}@{} tree", repo.id, repo.revision)
            var out: Vec<FileEntry> = Vec.new()
            var pages: uint = 0
            loop {
                let res = sendApiGet(&repo.client, nextUrl.asStr(), false, ctx.asStr()).await?
                parseTreePage(res.body().asSlice(), &mut out)?
                match res.header("link").andThen(parseNextLink) {
                    Some(rawNext) => {
                        pages += 1
                        if pages > 1000 {
                            return Err(Error.new(ErrorKind.InvalidResponse, "too many tree pagination pages"))
                        }
                        nextUrl = resolveLocationUrl(nextUrl.asStr(), rawNext.asStr())?
                    }
                    None => return Ok(out)
                }
            }
        }).await
    }

    /// Blocking form of `Repo.listFiles()`.
    public func listFilesBlocking(&self) -> HfResult<Vec<FileEntry>> {
        var nextUrl = treeUrl(self.client.endpoint.asStr(), &self.id, self.revision.asStr())
        let ctx = format("{}@{} tree", self.id, self.revision)
        var out: Vec<FileEntry> = Vec.new()
        var pages: uint = 0
        loop {
            let res = sendApiGetBlocking(&self.client, nextUrl.asStr(), false, ctx.asStr())?
            parseTreePage(res.body().asSlice(), &mut out)?
            match res.header("link").andThen(parseNextLink) {
                Some(rawNext) => {
                    pages += 1
                    if pages > 1000 {
                        return Err(Error.new(ErrorKind.InvalidResponse, "too many tree pagination pages"))
                    }
                    nextUrl = resolveLocationUrl(nextUrl.asStr(), rawNext.asStr())?
                }
                None => return Ok(out)
            }
        }
    }

    /// Checks whether `path` exists in this repository at this revision.
    public async func fileExists(&self, path: &string) -> HfResult<bool> {
        let repo = self.clone()
        let p = String.from(path)
        Box.pin(async {
            if repo.client.offline {
                return Ok(repo.client.cache().find(&repo.id, repo.revision.asStr(), p.asStr())?.isSome())
            }
            match headFile(&repo.client, &repo.id, repo.revision.asStr(), p.asStr()).await {
                Ok(_) => Ok(true)
                Err(e) => {
                    if e.kind() == ErrorKind.EntryNotFound {
                        Ok(false)
                    } else {
                        Err(e)
                    }
                }
            }
        }).await
    }

    /// Blocking form of `Repo.fileExists()`.
    public func fileExistsBlocking(&self, path: &string) -> HfResult<bool> {
        if self.client.offline {
            return Ok(self.client.cache().find(&self.id, self.revision.asStr(), path)?.isSome())
        }
        match headFileBlocking(&self.client, &self.id, self.revision.asStr(), path) {
            Ok(_) => Ok(true)
            Err(e) => {
                if e.kind() == ErrorKind.EntryNotFound {
                    Ok(false)
                } else {
                    Err(e)
                }
            }
        }
    }
}
