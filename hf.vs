/// Community client for the Hugging Face Hub (`hf`), not affiliated with
/// Hugging Face.
///
/// Finds, downloads, and caches models, datasets, and spaces using the same
/// shared cache layout (`$HF_HUB_CACHE`) and environment variables as Python's
/// `huggingface_hub`, JS's `@huggingface/hub`, and Rust's `hf-hub`.
package hf

import { Debug, Display, Formatter, Error as FmtError } from "fmt"
import { Hash, Hasher } from "hash"
import { Path } from "path"
import { Duration } from "time"
import { Arc } from "sync"
import { SecretString } from "crypto"
import { percentDecode } from "url"
import http from "http"
import tls from "tls"

/// Kind of repository on the Hugging Face Hub.
@derive(Clone, Copy, PartialEq, Eq, Hash, Debug)
public enum RepoType {
    Model
    Dataset
    Space
}

implement RepoType {
    /// Lowercase singular name (`"model"`, `"dataset"`, `"space"`).
    public func asStr(&self) -> &static string {
        match *self {
            RepoType.Model => "model"
            RepoType.Dataset => "dataset"
            RepoType.Space => "space"
        }
    }

    /// Plural segment used in `/api/{plural}/...` and cache directory prefixes
    /// (`"models"`, `"datasets"`, `"spaces"`).
    internal func plural(&self) -> &static string {
        match *self {
            RepoType.Model => "models"
            RepoType.Dataset => "datasets"
            RepoType.Space => "spaces"
        }
    }

    /// URL prefix before `{id}/resolve/...` (`""`, `"datasets/"`, `"spaces/"`).
    internal func resolvePrefix(&self) -> &static string {
        match *self {
            RepoType.Model => ""
            RepoType.Dataset => "datasets/"
            RepoType.Space => "spaces/"
        }
    }
}

implement Display for RepoType {
    func fmt(&self, f: &mut Formatter) -> error<FmtError> {
        f.writeStr(self.asStr())?
    }
}

/// A validated Hugging Face repository identifier (`"org/name"` or legacy `"gpt2"`).
@derive(Clone, PartialEq, Eq, Hash, Debug)
public struct RepoId {
    owner: Option<string>
    name: string
    repoType: RepoType
}

func isValidRepoSegment(seg: &string) -> bool {
    if seg.isEmpty() || seg == "." || seg == ".." {
        return false
    }
    let bytes = seg.asBytes()
    var i: uint = 0
    while i < bytes.len() {
        let b = bytes[i]
        let ok = (b >= b'a' && b <= b'z')
            || (b >= b'A' && b <= b'Z')
            || (b >= b'0' && b <= b'9')
            || b == b'-' || b == b'_' || b == b'.'
        if !ok {
            return false
        }
        i += 1
    }
    true
}

implement RepoId {
    /// Parses and validates a repository ID of `repoType`.
    public func parse(s: &string, repoType: RepoType) -> (RepoId, error<Error>) {
        let trimmed = s.trim()
        if trimmed.isEmpty() {
            return (nil, Error.new(ErrorKind.InvalidRepoId, "repository ID cannot be empty"))
        }
        match trimmed.find("/") {
            Some(idx) => {
                let owner = &trimmed[..idx]
                let name = &trimmed[idx + 1..]
                if name.find("/").isSome() || !isValidRepoSegment(owner) || !isValidRepoSegment(name) {
                    return (nil, Error.fromString(
                        ErrorKind.InvalidRepoId,
                        format("invalid repository ID `{trimmed}`"),
                    ))
                }
                RepoId {
                    owner: Some(String.from(owner)),
                    name: String.from(name),
                    repoType,
                }
            }
            None => {
                if !isValidRepoSegment(trimmed) {
                    return (nil, Error.fromString(
                        ErrorKind.InvalidRepoId,
                        format("invalid repository ID `{trimmed}`"),
                    ))
                }
                RepoId {
                    owner: None,
                    name: String.from(trimmed),
                    repoType,
                }
            }
        }
    }

    public func model(s: &string) -> (RepoId, error<Error>) { RepoId.parse(s, RepoType.Model)? }
    public func dataset(s: &string) -> (RepoId, error<Error>) { RepoId.parse(s, RepoType.Dataset)? }
    public func space(s: &string) -> (RepoId, error<Error>) { RepoId.parse(s, RepoType.Space)? }

    /// The owner/organization segment, if present.
    public func owner(&self) -> Option<&string> {
        match &self.owner {
            Some(o) => Some(o.asStr())
            None => None
        }
    }

    /// The repository name segment.
    public func name(&self) -> &string { self.name.asStr() }

    /// The repository kind (`Model`, `Dataset`, or `Space`).
    public func repoType(&self) -> RepoType { self.repoType }

    /// Full `"owner/name"` (or `"name"` for legacy repos).
    public func id(&self) -> string {
        match &self.owner {
            Some(o) => format("{o}/{}", self.name)
            None => self.name.clone()
        }
    }

    /// Directory name inside `$HF_HUB_CACHE` (e.g. `"models--Qwen--Qwen3-8B"`).
    public func cacheDirName(&self) -> string {
        let prefix = self.repoType.plural()
        match &self.owner {
            Some(o) => format("{prefix}--{o}--{}", self.name)
            None => format("{prefix}--{}", self.name)
        }
    }
}

implement Display for RepoId {
    func fmt(&self, f: &mut Formatter) -> error<FmtError> {
        match &self.owner {
            Some(o) => write(f, "{}/{}", o, self.name)?
            None => f.writeStr(self.name.asStr())?
        }
    }
}

/// A parsed `hf://[TYPE/]ID[@REVISION][/PATH]` URI (also accepts `hf:...`).
@derive(Clone, PartialEq, Eq, Debug)
public struct Uri {
    repoId: RepoId
    revision: string
    path: Option<string>
}

implement Uri {
    /// Parses an `hf://` (or `hf:`) URI.
    ///
    /// Examples:
    /// - `hf://openai-community/gpt2`
    /// - `hf://datasets/stanfordnlp/imdb@main/README.md`
    /// - `hf://Qwen/Qwen3-8B@refs%2Fpr%2F1/config.json`
    /// - `hf:Qwen/Qwen3-8B`
    public func parse(input: &string) -> (Uri, error<Error>) {
        let s = input.trim()
        let rest = if s.startsWith("hf://") {
            &s[5..]
        } else if s.startsWith("hf:") {
            &s[3..]
        } else {
            return (nil, Error.fromString(
                ErrorKind.InvalidRepoId,
                format("expected `hf://` URI, got `{s}`"),
            ))
        }
        if rest.isEmpty() {
            return (nil, Error.new(ErrorKind.InvalidRepoId, "empty `hf://` URI"))
        }

        let (repoType, afterType) = if rest.startsWith("datasets/") {
            (RepoType.Dataset, &rest[9..])
        } else if rest.startsWith("spaces/") {
            (RepoType.Space, &rest[7..])
        } else if rest.startsWith("models/") {
            (RepoType.Model, &rest[7..])
        } else {
            (RepoType.Model, rest)
        }

        // Check if `@` appears in the repo portion (before the 2nd `/`).
        var atPos: Option<uint> = None
        var slashCount: uint = 0
        let ab = afterType.asBytes()
        var idx: uint = 0
        while idx < ab.len() {
            if ab[idx] == b'@' && slashCount <= 1 {
                atPos = Some(idx)
                break
            }
            if ab[idx] == b'/' {
                slashCount += 1
            }
            idx += 1
        }

        if let Some(at) = atPos {
            let repoPart = &afterType[..at]
            let tail = &afterType[at + 1..]
            let (rawRev, pathOpt) = match tail.find("/") {
                Some(sl) => {
                    let r = &tail[..sl]
                    let p = &tail[sl + 1..]
                    if p.isEmpty() { (r, None) } else { (r, Some(String.from(p))) }
                }
                None => (tail, None)
            }
            if rawRev.isEmpty() {
                return (nil, Error.fromString(ErrorKind.InvalidRepoId, format("missing revision after `@` in `{s}`")))
            }
            let (decodedRev, err) = percentDecode(rawRev)
            if err != nil {
                return (nil, Error.fromString(ErrorKind.InvalidRepoId, format("invalid percent-encoding in revision `{rawRev}`")))
            }
            let repoId = RepoId.parse(repoPart, repoType)?
            return Uri { repoId, revision: String.from(&*decodedRev), path: pathOpt }
        }

        // No `@revision`: either `name`, `org/name`, or `org/name/path...`.
        let firstSlash = afterType.find("/")
        match firstSlash {
            None => {
                let repoId = RepoId.parse(afterType, repoType)?
                Uri { repoId, revision: String.from("main"), path: None }
            }
            Some(s1) => {
                let tail1 = &afterType[s1 + 1..]
                match tail1.find("/") {
                    None => {
                        let repoId = RepoId.parse(afterType, repoType)?
                        Uri { repoId, revision: String.from("main"), path: None }
                    }
                    Some(s2) => {
                        let repoPart = &afterType[..s1 + 1 + s2]
                        let filePart = &tail1[s2 + 1..]
                        let repoId = RepoId.parse(repoPart, repoType)?
                        let pathOpt = if filePart.isEmpty() { None } else { Some(String.from(filePart)) }
                        Uri { repoId, revision: String.from("main"), path: pathOpt }
                    }
                }
            }
        }
    }

    public func repoId(&self) -> &RepoId { &self.repoId }
    public func repoType(&self) -> RepoType { self.repoId.repoType }
    public func revision(&self) -> &string { self.revision.asStr() }
    public func path(&self) -> Option<&string> {
        match &self.path {
            Some(p) => Some(p.asStr())
            None => None
        }
    }
}

/// Progress update reported while downloading files.
@derive(Clone, Debug)
public struct Progress {
    path: string
    done: uint64
    total: Option<uint64>
    filesDone: uint
    filesTotal: uint
}

implement Progress {
    public func path(&self) -> &string { self.path.asStr() }
    public func done(&self) -> uint64 { self.done }
    public func total(&self) -> Option<uint64> { self.total }
    public func filesDone(&self) -> uint { self.filesDone }
    public func filesTotal(&self) -> uint { self.filesTotal }
}

internal trait ProgressSink: Send + Sync {
    func report(&self, p: &Progress)
}

struct ProgressFn<F> {
    f: F
}

implement<F: Fn(&Progress) + Send + Sync> ProgressSink for ProgressFn<F> {
    func report(&self, p: &Progress) {
        let cb = &self.f
        cb(p)
    }
}

/// Options for `Repo.downloadSnapshot` and `Repo.planSnapshot`.
@derive(Clone, Debug)
public struct SnapshotOptions {
    include: Vec<string>
    exclude: Vec<string>
    localDir: Option<Path>
    force: bool
}

implement SnapshotOptions {
    public func new() -> SnapshotOptions {
        SnapshotOptions {
            include: Vec.new(),
            exclude: Vec.new(),
            localDir: None,
            force: false,
        }
    }

    /// Only download files matching at least one of `patterns`.
    public func withInclude(var self, patterns: &[&string]) -> SnapshotOptions {
        self.include.clear()
        var i: uint = 0
        while i < patterns.len() {
            self.include.push(String.from(patterns[i]))
            i += 1
        }
        self
    }

    /// Skip files matching any of `patterns`.
    public func withExclude(var self, patterns: &[&string]) -> SnapshotOptions {
        self.exclude.clear()
        var i: uint = 0
        while i < patterns.len() {
            self.exclude.push(String.from(patterns[i]))
            i += 1
        }
        self
    }

    /// Download directly into a plain directory you own (like `hf download --local-dir`).
    public func withLocalDir(var self, dir: &string) -> SnapshotOptions {
        self.localDir = Some(Path.from(dir))
        self
    }

    /// Re-download files even if they are already cached.
    public func withForce(var self, force: bool) -> SnapshotOptions {
        self.force = force
        self
    }

    public func include(&self) -> &[string] { self.include.asSlice() }
    public func exclude(&self) -> &[string] { self.exclude.asSlice() }
    public func localDir(&self) -> Option<&Path> { self.localDir.asRef() }
    public func force(&self) -> bool { self.force }
}

/// Result of `Repo.downloadSnapshot`.
@derive(Clone, Debug)
public struct Snapshot {
    dir: Path
    commit: string
    files: Vec<string>
}

implement Snapshot {
    /// Directory containing the snapshot's files.
    public func dir(&self) -> &Path { &self.dir }

    /// Full commit hash of the snapshot.
    public func commit(&self) -> &string { self.commit.asStr() }

    /// Relative file paths included in the snapshot.
    public func files(&self) -> &[string] { self.files.asSlice() }

    /// Full local path to a file inside this snapshot.
    public func path(&self, name: &string) -> Path { self.dir.join(name) }
}

/// One file in a `SnapshotPlan`.
@derive(Clone, Debug)
public struct PlannedFile {
    path: string
    size: uint64
    cached: bool
}

implement PlannedFile {
    public func path(&self) -> &string { self.path.asStr() }
    public func size(&self) -> uint64 { self.size }
    public func cached(&self) -> bool { self.cached }
}

/// Dry-run plan returned by `Repo.planSnapshot`.
@derive(Clone, Debug)
public struct SnapshotPlan {
    commit: string
    files: Vec<PlannedFile>
    downloadBytes: uint64
    cachedBytes: uint64
}

implement SnapshotPlan {
    public func commit(&self) -> &string { self.commit.asStr() }
    public func files(&self) -> &[PlannedFile] { self.files.asSlice() }
    public func downloadBytes(&self) -> uint64 { self.downloadBytes }
    public func cachedBytes(&self) -> uint64 { self.cachedBytes }
}

/// Configurable Hugging Face Hub client. Cheap to clone.
@derive(Clone)
public struct Client {
    endpoint: string
    token: Option<Token>
    cacheDir: Path
    offline: bool
    disableImplicitToken: bool
    disableSymlinks: bool
    concurrency: uint
    downloadTimeout: Duration
    etagTimeout: Duration
    httpClient: http.Client
    progress: Option<Arc<dyn ProgressSink + Send + Sync>>
}

implement Client {
    /// Creates a client configured from the standard `HF_*` environment
    /// variables and saved token file (`$HF_TOKEN_PATH` / `$HF_HOME/token`).
    public func new() -> Client {
        let token = Token.loadBlocking().unwrapOrElse(func(_) { envToken() })
        let downloadTimeout = envTimeout("HF_HUB_DOWNLOAD_TIMEOUT", 10)
        let etagTimeout = envTimeout("HF_HUB_ETAG_TIMEOUT", 10)
        Client {
            endpoint: resolveEndpoint(),
            token,
            cacheDir: resolveHubCache(),
            offline: envBool("HF_HUB_OFFLINE"),
            disableImplicitToken: envBool("HF_HUB_DISABLE_IMPLICIT_TOKEN"),
            disableSymlinks: envBool("HF_HUB_DISABLE_SYMLINKS"),
            concurrency: 8,
            downloadTimeout,
            etagTimeout,
            httpClient: http.Client.new().withTimeout(downloadTimeout),
            progress: None,
        }
    }

    /// Sets an explicit authentication token, overriding env and token file.
    public func withToken(var self, token: &string) -> Client {
        let trimmed = token.trim()
        if trimmed.isEmpty() {
            self.token = None
        } else {
            self.token = Some(Token.new(String.from(trimmed)))
        }
        self
    }

    /// Sets an explicit authentication token from a `crypto.SecretString`.
    public func withSecretToken(var self, token: SecretString) -> Client {
        self.token = Some(Token.fromSecret(token))
        self
    }

    /// Disables authentication (makes anonymous requests only).
    public func withoutToken(var self) -> Client {
        self.token = None
        self
    }

    /// Sets the Hub endpoint URL (default `https://huggingface.co`).
    public func withEndpoint(var self, endpoint: &string) -> Client {
        var ep = String.from(endpoint.trim())
        while ep.endsWith("/") {
            let _ = ep.pop()
        }
        self.endpoint = ep
        self
    }

    /// Sets the Hub cache root directory (`$HF_HUB_CACHE`).
    public func withCacheDir(var self, dir: &string) -> Client {
        self.cacheDir = Path.from(dir)
        self
    }

    /// Enables or disables offline mode (cache only; never touches the network).
    public func withOffline(var self, offline: bool) -> Client {
        self.offline = offline
        self
    }

    /// Sets the maximum number of files downloaded concurrently in a snapshot.
    public func withConcurrency(var self, n: uint) -> Client {
        self.concurrency = if n == 0 { 1 } else { n }
        self
    }

    /// Sets the timeout for download/API connections and headers.
    public func withTimeout(var self, dur: Duration) -> Client {
        self.downloadTimeout = dur
        self.httpClient = self.httpClient.withTimeout(dur)
        self
    }

    /// Sets the timeout for `HEAD` metadata/etag requests.
    public func withEtagTimeout(var self, dur: Duration) -> Client {
        self.etagTimeout = dur
        self
    }

    /// Copies blobs into `snapshots/` instead of symlinking when `true`.
    public func withDisableSymlinks(var self, disable: bool) -> Client {
        self.disableSymlinks = disable
        self
    }

    /// Sends the token only when a call needs it (retries with token on 401).
    public func withDisableImplicitToken(var self, disable: bool) -> Client {
        self.disableImplicitToken = disable
        self
    }

    /// Configures custom TLS settings (e.g. custom CA roots for tests or private hubs).
    public func withTls(var self, config: tls.ClientConfig) -> Client {
        self.httpClient = self.httpClient.withTls(config)
        self
    }

    /// Installs a progress callback called as download bytes arrive.
    public func withProgress<F: Fn(&Progress) + Send + Sync + static>(var self, f: F) -> Client {
        let sink: Arc<dyn ProgressSink + Send + Sync> = Arc.new(ProgressFn { f })
        self.progress = Some(sink)
        self
    }

    /// Returns a `Cache` handle pointing at this client's cache directory.
    public func cache(&self) -> Cache {
        Cache.openAt(self.cacheDir.asStr()).withDisableSymlinks(self.disableSymlinks)
    }

    /// Returns a `Repo` handle for a model repository (default revision `main`).
    public func model(&self, id: &string) -> (Repo, error<Error>) {
        self.repo(RepoId.model(id)?)
    }

    /// Returns a `Repo` handle for a dataset repository (default revision `main`).
    public func dataset(&self, id: &string) -> (Repo, error<Error>) {
        self.repo(RepoId.dataset(id)?)
    }

    /// Returns a `Repo` handle for a space repository (default revision `main`).
    public func space(&self, id: &string) -> (Repo, error<Error>) {
        self.repo(RepoId.space(id)?)
    }

    /// Returns a `Repo` handle for an already-parsed `RepoId`.
    public func repo(&self, id: RepoId) -> Repo {
        Repo {
            client: self.clone(),
            id,
            revision: String.from("main"),
        }
    }

    /// Downloads a single file or a full snapshot identified by an `hf://` URI.
    public async func download(&self, uri: &Uri) -> (Path, error<Error>) {
        let repo = self.repo(uri.repoId.clone()).withRevision(uri.revision.asStr())
        match &uri.path {
            Some(p) => repo.downloadFile(p.asStr()).await?
            None => {
                let snap = repo.downloadSnapshot(&SnapshotOptions.new()).await?
                snap.dir
            }
        }
    }

    /// Blocking form of `Client.download()`.
    public func downloadBlocking(&self, uri: &Uri) -> (Path, error<Error>) {
        let repo = self.repo(uri.repoId.clone()).withRevision(uri.revision.asStr())
        match &uri.path {
            Some(p) => repo.downloadFileBlocking(p.asStr())?
            None => {
                let snap = repo.downloadSnapshotBlocking(&SnapshotOptions.new())?
                snap.dir
            }
        }
    }

    internal func emitProgress(&self, p: &Progress) {
        if let Some(sink) = &self.progress {
            sink.report(p)
        }
    }

    internal func headHttpClient(&self) -> http.Client {
        self.httpClient
            .clone()
            .withRedirects(http.Redirects.None)
            .withTimeout(self.etagTimeout)
    }

    internal func apiHttpClient(&self) -> http.Client {
        self.httpClient
            .clone()
            .withTimeout(self.downloadTimeout)
    }

    internal func hasToken(&self) -> bool {
        self.token.isSome()
    }
}

implement Debug for Client {
    func fmt(&self, f: &mut Formatter) -> error<FmtError> {
        f.debugStruct("Client")
            .field("endpoint", &self.endpoint)
            .field("token", &self.token)
            .field("cacheDir", &self.cacheDir)
            .field("offline", &self.offline)
            .field("concurrency", &self.concurrency)
            .finish()?
    }
}

/// Handle to a specific repository and revision on the Hub.
@derive(Clone, Debug)
public struct Repo {
    client: Client
    id: RepoId
    revision: string
}

implement Repo {
    /// Selects a branch, tag, PR ref (`refs/pr/1`), or full commit hash.
    public func withRevision(var self, rev: &string) -> Repo {
        self.revision = String.from(rev)
        self
    }

    public func id(&self) -> &RepoId { &self.id }
    public func revision(&self) -> &string { self.revision.asStr() }
    public func client(&self) -> &Client { &self.client }
}
