// Shared Hugging Face Hub cache (`hf.Cache`), compatible with Python's
// `huggingface_hub`, JS's `@huggingface/hub`, and Rust's `hf-hub`.
//
// Layout under `$HF_HUB_CACHE`:
//   models--org--name/
//     refs/<rev>
//     blobs/<etag>
//     blobs/<etag>.incomplete
//     snapshots/<commit>/<path>  -> relative symlink to ../../blobs/<etag>
//     .no_exist/<commit>/<path>
//   .locks/models--org--name/<etag>.lock

package hf

import { Path } from "path"
import { Debug } from "fmt"
import { Sha256 } from "crypto"
import { Sha1 } from "crypto/insecure"
import { HashSet, HashMap } from "collections"
import "fs"
import "io"

/// A cached revision inside a repository.
@derive(Clone, Debug)
public struct CachedRevision {
    commit: string
    refs: Vec<string>
    files: Vec<string>
    sizeOnDisk: uint64
    path: Path
}

implement CachedRevision {
    public func commit(&self) -> &string { self.commit.asStr() }
    public func refs(&self) -> &[string] { self.refs.asSlice() }
    public func files(&self) -> &[string] { self.files.asSlice() }
    public func sizeOnDisk(&self) -> uint64 { self.sizeOnDisk }
    public func path(&self) -> &Path { &self.path }
}

/// A cached repository discovered by `Cache.scan`.
@derive(Clone, Debug)
public struct CachedRepo {
    id: RepoId
    sizeOnDisk: uint64
    revisions: Vec<CachedRevision>
    path: Path
}

implement CachedRepo {
    public func id(&self) -> &RepoId { &self.id }
    public func sizeOnDisk(&self) -> uint64 { self.sizeOnDisk }
    public func revisions(&self) -> &[CachedRevision] { self.revisions.asSlice() }
    public func path(&self) -> &Path { &self.path }
}

/// Summary of the local cache returned by `Cache.scan`.
@derive(Clone, Debug)
public struct CacheScan {
    repos: Vec<CachedRepo>
    sizeOnDisk: uint64
}

implement CacheScan {
    public func repos(&self) -> &[CachedRepo] { self.repos.asSlice() }
    public func sizeOnDisk(&self) -> uint64 { self.sizeOnDisk }
}

/// Summary of items removed by `Cache.prune`.
@derive(Clone, Copy, PartialEq, Eq, Debug)
public struct PruneReport {
    public removedRevisions: uint
    public removedBlobs: uint
    public removedIncomplete: uint
    public bytesFreed: uint64
}

/// Verification result for one cached file.
@derive(Clone, Debug)
public struct VerifyFailure {
    public path: string
    public expected: string
    public actual: string
}

/// Summary returned by `Cache.verify`.
@derive(Clone, Debug)
public struct VerifyReport {
    public commit: string
    public checked: uint
    public failures: Vec<VerifyFailure>
}

implement VerifyReport {
    public func isOk(&self) -> bool { self.failures.isEmpty() }
}

/// Handle to the local Hugging Face Hub cache directory (`$HF_HUB_CACHE`).
@derive(Clone, Debug)
public struct Cache {
    root: Path
    disableSymlinks: bool
}

implement Cache {
    /// Opens the default cache directory (`$HF_HUB_CACHE`).
    public func open() -> HfResult<Cache> {
        Ok(Cache {
            root: resolveHubCache(),
            disableSymlinks: envBool("HF_HUB_DISABLE_SYMLINKS"),
        })
    }

    /// Opens a cache at an explicit directory path.
    public func openAt(path: &string) -> Cache {
        Cache {
            root: Path.from(path),
            disableSymlinks: envBool("HF_HUB_DISABLE_SYMLINKS"),
        }
    }

    internal func withDisableSymlinks(var self, disable: bool) -> Cache {
        self.disableSymlinks = disable
        self
    }

    public func root(&self) -> &Path { &self.root }

    public func repoDir(&self, id: &RepoId) -> Path {
        self.root.join(id.cacheDirName().asStr())
    }

    public func refsPath(&self, id: &RepoId, rev: &string) -> Path {
        self.repoDir(id).join("refs").join(rev)
    }

    public func blobsDir(&self, id: &RepoId) -> Path {
        self.repoDir(id).join("blobs")
    }

    public func blobPath(&self, id: &RepoId, etag: &string) -> Path {
        self.blobsDir(id).join(etag)
    }

    public func incompletePath(&self, id: &RepoId, etag: &string) -> Path {
        self.blobsDir(id).join(format("{etag}.incomplete").asStr())
    }

    public func snapshotsDir(&self, id: &RepoId) -> Path {
        self.repoDir(id).join("snapshots")
    }

    public func snapshotDir(&self, id: &RepoId, commit: &string) -> Path {
        self.snapshotsDir(id).join(commit)
    }

    public func snapshotFile(&self, id: &RepoId, commit: &string, relPath: &string) -> Path {
        self.snapshotDir(id, commit).join(relPath)
    }

    public func noExistPath(&self, id: &RepoId, commit: &string, relPath: &string) -> Path {
        self.repoDir(id).join(".no_exist").join(commit).join(relPath)
    }

    public func lockPath(&self, id: &RepoId, etag: &string) -> Path {
        self.root
            .join(".locks")
            .join(id.cacheDirName().asStr())
            .join(format("{etag}.lock").asStr())
    }

    /// Resolves `rev` (a branch/tag ref or full 40-char commit hash) to a
    /// cached commit hash without touching the network.
    public func resolveCommit(&self, id: &RepoId, rev: &string) -> HfResult<Option<string>> {
        if isHexLen(rev, 40) {
            let snap = self.snapshotDir(id, rev)
            if fs.isDirBlocking(snap.asStr()) {
                return Ok(Some(String.from(rev)))
            }
        }
        let rp = self.refsPath(id, rev)
        match fs.readTextBlocking(rp.asStr()) {
            Ok(text) => {
                let commit = text.trim()
                if commit.isEmpty() { Ok(None) } else { Ok(Some(String.from(commit))) }
            }
            Err(e) => {
                if e.kind() == io.ErrorKind.NotFound {
                    Ok(None)
                } else {
                    Err(Error.fromIo(e))
                }
            }
        }
    }

    /// Looks up a single file in the cache without touching the network.
    /// Returns `Ok(Some(path))` if present, `Ok(None)` if not cached.
    public func find(&self, id: &RepoId, rev: &string, relPath: &string) -> HfResult<Option<Path>> {
        let Some(commit) = self.resolveCommit(id, rev)? else {
            return Ok(None)
        }
        let p = self.snapshotFile(id, commit.asStr(), relPath)
        if fs.existsBlocking(p.asStr()) {
            Ok(Some(p))
        } else {
            Ok(None)
        }
    }

    /// Scans the cache directory and returns all cached repositories, revisions,
    /// files, and disk sizes (equivalent to `hf cache ls`).
    public func scan(&self) -> HfResult<CacheScan> {
        var repos: Vec<CachedRepo> = Vec.new()
        var totalSize: uint64 = 0
        if !fs.isDirBlocking(self.root.asStr()) {
            return Ok(CacheScan { repos, sizeOnDisk: 0 })
        }
        let entries = fs.readDirBlocking(self.root.asStr())?
        var i: uint = 0
        while i < entries.len() {
            let entry = &entries[i]
            let dirName = entry.fileName()
            if entry.isDir() {
                if let Some(repoId) = parseCacheDirName(dirName) {
                    let repo = scanRepoDir(repoId, entry.path())?
                    totalSize += repo.sizeOnDisk
                    repos.push(repo)
                }
            }
            i += 1
        }
        Ok(CacheScan { repos, sizeOnDisk: totalSize })
    }

    /// Removes an entire cached repository directory (and its `.locks/` dir).
    public func removeRepo(&self, id: &RepoId) -> HfResult<()> {
        let dir = self.repoDir(id)
        if fs.isDirBlocking(dir.asStr()) {
            fs.removeDirAllBlocking(dir.asStr())?
        }
        let lockDir = self.root.join(".locks").join(id.cacheDirName().asStr())
        if fs.isDirBlocking(lockDir.asStr()) {
            let _ = fs.removeDirAllBlocking(lockDir.asStr())
        }
        Ok(())
    }

    /// Removes a cached revision (`snapshots/<commit>`), any refs pointing to
    /// it, and any blobs no longer referenced by other revisions.
    public func removeRevision(&self, id: &RepoId, commit: &string) -> HfResult<()> {
        let snapDir = self.snapshotDir(id, commit)
        if fs.isDirBlocking(snapDir.asStr()) {
            fs.removeDirAllBlocking(snapDir.asStr())?
        }
        // Remove refs pointing to `commit`.
        let refsRoot = self.repoDir(id).join("refs")
        if fs.isDirBlocking(refsRoot.asStr()) {
            removeRefsPointingTo(refsRoot.asStr(), commit)?
        }
        // Garbage-collect unreferenced blobs in this repo.
        let _ = gcUnreferencedBlobs(self.repoDir(id).asStr())?
        Ok(())
    }

    /// Removes revisions that no ref points to, `.incomplete` files, and
    /// unreferenced blobs across the entire cache (equivalent to `hf cache prune`).
    public func prune(&self) -> HfResult<PruneReport> {
        var report = PruneReport {
            removedRevisions: 0,
            removedBlobs: 0,
            removedIncomplete: 0,
            bytesFreed: 0,
        }
        if !fs.isDirBlocking(self.root.asStr()) {
            return Ok(report)
        }
        let entries = fs.readDirBlocking(self.root.asStr())?
        var i: uint = 0
        while i < entries.len() {
            let entry = &entries[i]
            if entry.isDir() && parseCacheDirName(entry.fileName()).isSome() {
                let repoPath = entry.path()
                // 1. Collect all commits referenced by `refs/`.
                var referencedCommits: HashSet<string> = HashSet.new()
                let refsRoot = repoPath.join("refs")
                if fs.isDirBlocking(refsRoot.asStr()) {
                    var refPairs: Vec<(string, string)> = Vec.new()
                    collectRefs(refsRoot.asStr(), "", &mut refPairs)?
                    var r: uint = 0
                    while r < refPairs.len() {
                        referencedCommits.insert(refPairs[r].1.clone())
                        r += 1
                    }
                }
                // 2. Remove unreferenced snapshot revisions.
                let snapsDir = repoPath.join("snapshots")
                if fs.isDirBlocking(snapsDir.asStr()) {
                    let snapEntries = fs.readDirBlocking(snapsDir.asStr())?
                    var s: uint = 0
                    while s < snapEntries.len() {
                        let se = &snapEntries[s]
                        if se.isDir() && !referencedCommits.contains(se.fileName()) {
                            report.bytesFreed += dirRegularSize(se.path().asStr())
                            fs.removeDirAllBlocking(se.path().asStr())?
                            report.removedRevisions += 1
                        }
                        s += 1
                    }
                }
                // 3. Remove `.incomplete` files in `blobs/`.
                let blobsDir = repoPath.join("blobs")
                if fs.isDirBlocking(blobsDir.asStr()) {
                    let blobEntries = fs.readDirBlocking(blobsDir.asStr())?
                    var b: uint = 0
                    while b < blobEntries.len() {
                        let be = &blobEntries[b]
                        if be.fileName().endsWith(".incomplete") {
                            if let Ok(meta) = fs.metadataBlocking(be.path().asStr()) {
                                report.bytesFreed += meta.len()
                            }
                            let _ = fs.removeFileBlocking(be.path().asStr())
                            report.removedIncomplete += 1
                        }
                        b += 1
                    }
                }
                // 4. Remove orphaned blobs.
                let (removedBlobs, freed) = gcUnreferencedBlobs(repoPath.asStr())?
                report.removedBlobs += removedBlobs
                report.bytesFreed += freed
            }
            i += 1
        }
        Ok(report)
    }

    /// Verifies that every cached file in `rev` matches its blob's etag checksum
    /// (SHA-256 for 64-hex etags, git blob SHA-1 for 40-hex etags).
    public func verify(&self, id: &RepoId, rev: &string) -> HfResult<VerifyReport> {
        let Some(commit) = self.resolveCommit(id, rev)? else {
            return Err(Error.fromString(
                ErrorKind.NotCached,
                format("revision `{rev}` of `{id}` is not in the cache"),
            ))
        }
        let snapDir = self.snapshotDir(id, commit.asStr())
        if !fs.isDirBlocking(snapDir.asStr()) {
            return Err(Error.fromString(
                ErrorKind.NotCached,
                format("snapshot `{commit}` of `{id}` is not in the cache"),
            ))
        }
        var relFiles: Vec<string> = Vec.new()
        collectFilesRecursive(snapDir.asStr(), "", &mut relFiles)?
        var checked: uint = 0
        var failures: Vec<VerifyFailure> = Vec.new()
        var i: uint = 0
        while i < relFiles.len() {
            let rel = relFiles[i].asStr()
            let full = snapDir.join(rel)
            if let Ok(target) = fs.readLinkBlocking(full.asStr()) {
                if let Some(etag) = target.fileName() {
                    checked += 1
                    if let Err(actual) = verifyFileMatchesEtag(full.asStr(), etag)? {
                        failures.push(VerifyFailure {
                            path: String.from(rel),
                            expected: String.from(etag),
                            actual,
                        })
                    }
                }
            }
            i += 1
        }
        Ok(VerifyReport { commit, checked, failures })
    }
}

// --- Internal cache helpers ---

internal func isHexLen(s: &string, expectedLen: uint) -> bool {
    let b = s.asBytes()
    if b.len() != expectedLen {
        return false
    }
    var i: uint = 0
    while i < b.len() {
        let c = b[i]
        let ok = (c >= b'0' && c <= b'9') || (c >= b'a' && c <= b'f') || (c >= b'A' && c <= b'F')
        if !ok {
            return false
        }
        i += 1
    }
    true
}

internal func parseCacheDirName(name: &string) -> Option<RepoId> {
    let (repoType, rest) = if name.startsWith("models--") {
        (RepoType.Model, &name[8..])
    } else if name.startsWith("datasets--") {
        (RepoType.Dataset, &name[10..])
    } else if name.startsWith("spaces--") {
        (RepoType.Space, &name[8..])
    } else {
        return None
    }
    let repoStr = match rest.find("--") {
        Some(idx) => {
            let owner = &rest[..idx]
            let repoName = &rest[idx + 2..]
            format("{owner}/{repoName}")
        }
        None => String.from(rest)
    }
    match RepoId.parse(repoStr.asStr(), repoType) {
        Ok(id) => Some(id)
        Err(_) => None
    }
}

func collectRefs(dir: &string, prefix: &string, out: &mut Vec<(string, string)>) -> HfResult<()> {
    let entries = fs.readDirBlocking(dir)?
    var i: uint = 0
    while i < entries.len() {
        let e = &entries[i]
        let rel = if prefix.isEmpty() {
            String.from(e.fileName())
        } else {
            format("{prefix}/{}", e.fileName())
        }
        if e.isDir() {
            collectRefs(e.path().asStr(), rel.asStr(), out)?
        } else if let Ok(text) = fs.readTextBlocking(e.path().asStr()) {
            let commit = text.trim()
            if !commit.isEmpty() {
                out.push((rel, String.from(commit)))
            }
        }
        i += 1
    }
    Ok(())
}

func removeRefsPointingTo(dir: &string, commit: &string) -> HfResult<()> {
    let entries = fs.readDirBlocking(dir)?
    var i: uint = 0
    while i < entries.len() {
        let e = &entries[i]
        if e.isDir() {
            removeRefsPointingTo(e.path().asStr(), commit)?
        } else if let Ok(text) = fs.readTextBlocking(e.path().asStr()) {
            if text.trim() == commit {
                let _ = fs.removeFileBlocking(e.path().asStr())
            }
        }
        i += 1
    }
    Ok(())
}

internal func collectFilesRecursive(dir: &string, prefix: &string, out: &mut Vec<string>) -> HfResult<()> {
    let entries = fs.readDirBlocking(dir)?
    var i: uint = 0
    while i < entries.len() {
        let e = &entries[i]
        let rel = if prefix.isEmpty() {
            String.from(e.fileName())
        } else {
            format("{prefix}/{}", e.fileName())
        }
        let isSym = match fs.symlinkMetadataBlocking(e.path().asStr()) {
            Ok(m) => m.isSymlink()
            Err(_) => false
        }
        if !isSym && e.isDir() {
            collectFilesRecursive(e.path().asStr(), rel.asStr(), out)?
        } else {
            out.push(rel)
        }
        i += 1
    }
    Ok(())
}

func dirRegularSize(dir: &string) -> uint64 {
    var total: uint64 = 0
    let Ok(entries) = fs.readDirBlocking(dir) else {
        return 0
    }
    var i: uint = 0
    while i < entries.len() {
        let e = &entries[i]
        if let Ok(meta) = fs.symlinkMetadataBlocking(e.path().asStr()) {
            if meta.isSymlink() {
                // Symlink target lives in `blobs/`, counted separately.
            } else if meta.isDir() {
                total += dirRegularSize(e.path().asStr())
            } else {
                total += meta.len()
            }
        }
        i += 1
    }
    total
}

func scanRepoDir(id: RepoId, repoPath: Path) -> HfResult<CachedRepo> {
    // Map commit -> list of ref names.
    var commitRefs: HashMap<string, Vec<string>> = HashMap.new()
    let refsDir = repoPath.join("refs")
    if fs.isDirBlocking(refsDir.asStr()) {
        var pairs: Vec<(string, string)> = Vec.new()
        collectRefs(refsDir.asStr(), "", &mut pairs)?
        var i: uint = 0
        while i < pairs.len() {
            let (refName, commit) = &pairs[i]
            match commitRefs.getMut(commit.asStr()) {
                Some(list) => list.push(refName.clone())
                None => {
                    var list: Vec<string> = Vec.new()
                    list.push(refName.clone())
                    commitRefs.insert(commit.clone(), list)
                }
            }
            i += 1
        }
    }

    var revisions: Vec<CachedRevision> = Vec.new()
    var seenBlobs: HashSet<string> = HashSet.new()
    var repoSize: uint64 = 0

    let snapsDir = repoPath.join("snapshots")
    if fs.isDirBlocking(snapsDir.asStr()) {
        let snapEntries = fs.readDirBlocking(snapsDir.asStr())?
        var i: uint = 0
        while i < snapEntries.len() {
            let se = &snapEntries[i]
            if se.isDir() {
                let commit = String.from(se.fileName())
                var files: Vec<string> = Vec.new()
                collectFilesRecursive(se.path().asStr(), "", &mut files)?
                var revSize: uint64 = 0
                var f: uint = 0
                while f < files.len() {
                    let full = se.path().join(files[f].asStr())
                    if let Ok(meta) = fs.metadataBlocking(full.asStr()) {
                        revSize += meta.len()
                    }
                    if let Ok(target) = fs.readLinkBlocking(full.asStr()) {
                        if let Some(etag) = target.fileName() {
                            if !seenBlobs.contains(etag) {
                                seenBlobs.insert(String.from(etag))
                                if let Ok(meta) = fs.metadataBlocking(full.asStr()) {
                                    repoSize += meta.len()
                                }
                            }
                        }
                    } else if let Ok(meta) = fs.metadataBlocking(full.asStr()) {
                        repoSize += meta.len()
                    }
                    f += 1
                }
                let refs = match commitRefs.get(commit.asStr()) {
                    Some(list) => list.clone()
                    None => Vec.new()
                }
                revisions.push(CachedRevision {
                    commit,
                    refs,
                    files,
                    sizeOnDisk: revSize,
                    path: se.path(),
                })
            }
            i += 1
        }
    }

    // Also include any blobs in `blobs/` not already counted via snapshots.
    let blobsDir = repoPath.join("blobs")
    if fs.isDirBlocking(blobsDir.asStr()) {
        if let Ok(blobEntries) = fs.readDirBlocking(blobsDir.asStr()) {
            var b: uint = 0
            while b < blobEntries.len() {
                let be = &blobEntries[b]
                if !seenBlobs.contains(be.fileName()) {
                    if let Ok(meta) = fs.metadataBlocking(be.path().asStr()) {
                        repoSize += meta.len()
                    }
                }
                b += 1
            }
        }
    }

    Ok(CachedRepo {
        id,
        sizeOnDisk: repoSize,
        revisions,
        path: repoPath,
    })
}

func gcUnreferencedBlobs(repoDir: &string) -> HfResult<(uint, uint64)> {
    let repoPath = Path.from(repoDir)
    let blobsDir = repoPath.join("blobs")
    if !fs.isDirBlocking(blobsDir.asStr()) {
        return Ok((0, 0))
    }
    var usedBlobs: HashSet<string> = HashSet.new()
    let snapsDir = repoPath.join("snapshots")
    if fs.isDirBlocking(snapsDir.asStr()) {
        let snapEntries = fs.readDirBlocking(snapsDir.asStr())?
        var i: uint = 0
        while i < snapEntries.len() {
            let se = &snapEntries[i]
            if se.isDir() {
                var files: Vec<string> = Vec.new()
                collectFilesRecursive(se.path().asStr(), "", &mut files)?
                var f: uint = 0
                while f < files.len() {
                    let full = se.path().join(files[f].asStr())
                    if let Ok(target) = fs.readLinkBlocking(full.asStr()) {
                        if let Some(etag) = target.fileName() {
                            usedBlobs.insert(String.from(etag))
                        }
                    }
                    f += 1
                }
            }
            i += 1
        }
    }
    var removed: uint = 0
    var freed: uint64 = 0
    let blobEntries = fs.readDirBlocking(blobsDir.asStr())?
    var b: uint = 0
    while b < blobEntries.len() {
        let be = &blobEntries[b]
        let name = be.fileName()
        if !name.endsWith(".incomplete") && !usedBlobs.contains(name) {
            if let Ok(meta) = fs.metadataBlocking(be.path().asStr()) {
                freed += meta.len()
            }
            let _ = fs.removeFileBlocking(be.path().asStr())
            removed += 1
        }
        b += 1
    }
    Ok((removed, freed))
}

/// Computes the relative symlink target from `snapshots/<commit>/<relPath>` to
/// `blobs/<etag>` (e.g. `../../blobs/<etag>` for top-level files,
/// `../../../blobs/<etag>` for `dir/file.json`).
internal func relativeBlobTarget(relPath: &string, etag: &string) -> string {
    var depth: uint = 2 // `snapshots/<commit>/`
    let b = relPath.asBytes()
    var i: uint = 0
    while i < b.len() {
        if b[i] == b'/' {
            depth += 1
        }
        i += 1
    }
    var out = String.new()
    var d: uint = 0
    while d < depth {
        out.pushStr("../")
        d += 1
    }
    out.pushStr("blobs/")
    out.pushStr(etag)
    out
}

/// Links `snapshotPath` to `blobPath` using a relative symlink, or copies the
/// file if `disableSymlinks` is true or symlinking is not permitted.
internal func linkOrCopyBlobBlocking(
    blobPath: &Path,
    snapshotPath: &Path,
    relPath: &string,
    etag: &string,
    disableSymlinks: bool,
) -> HfResult<()> {
    if let Some(parent) = snapshotPath.parent() {
        if !parent.isEmpty() {
            fs.createDirAllBlocking(parent)?
        }
    }
    // Remove any pre-existing link or file at `snapshotPath`.
    if fs.symlinkMetadataBlocking(snapshotPath.asStr()).isOk() {
        let _ = fs.removeFileBlocking(snapshotPath.asStr())
    }
    if !disableSymlinks {
        let target = relativeBlobTarget(relPath, etag)
        match fs.symlinkBlocking(target.asStr(), snapshotPath.asStr()) {
            Ok(()) => return Ok(())
            Err(_) => {
                // Fall back to copy (e.g. Windows without Developer Mode).
            }
        }
    }
    let _ = fs.copyBlocking(blobPath.asStr(), snapshotPath.asStr())?
    Ok(())
}

/// Atomically writes `commit` to `refs/<rev>`.
internal func writeRefBlocking(cache: &Cache, id: &RepoId, rev: &string, commit: &string) -> HfResult<()> {
    if isHexLen(rev, 40) && rev == commit {
        return Ok(())
    }
    let rp = cache.refsPath(id, rev)
    if let Some(parent) = rp.parent() {
        if !parent.isEmpty() {
            fs.createDirAllBlocking(parent)?
        }
    }
    fs.writeTextBlocking(rp.asStr(), commit)?;
    Ok(())
}

/// Verifies `path` against `etag` (64-hex SHA-256 or 40-hex git blob SHA-1).
/// Returns `Ok(Ok(()))` if valid, `Ok(Err(actualHex))` on mismatch, or `Err` on I/O error.
internal func verifyFileMatchesEtag(path: &string, etag: &string) -> HfResult<Result<(), string>> {
    let lowerExpected = toLowerAscii(etag)
    if isHexLen(etag, 64) {
        var file = fs.File.openBlocking(path)?
        var hasher = Sha256.new()
        var buf: Vec<uint8> = vec[0 as uint8; 65536]
        loop {
            let n = file.readBlocking(buf.asMutSlice())?
            if n == 0 { break }
            hasher.update(&buf.asSlice()[..n])
        }
        let actual = hasher.finalize().toHex()
        if actual == lowerExpected {
            return Ok(Ok(()))
        }
        return Ok(Err(actual))
    }
    if isHexLen(etag, 40) {
        let meta = fs.metadataBlocking(path)?
        var file = fs.File.openBlocking(path)?
        var hasher = Sha1.new()
        let header = format("blob {}\0", meta.len())
        hasher.update(header.asBytes())
        var buf: Vec<uint8> = vec[0 as uint8; 65536]
        loop {
            let n = file.readBlocking(buf.asMutSlice())?
            if n == 0 { break }
            hasher.update(&buf.asSlice()[..n])
        }
        let actual = hasher.finalize().toHex()
        if actual == lowerExpected {
            return Ok(Ok(()))
        }
        return Ok(Err(actual))
    }
    // Non-hash etag (e.g. opaque server etag): cannot verify cryptographically.
    Ok(Ok(()))
}

internal func toLowerAscii(s: &string) -> string {
    let b = s.asBytes()
    var out = String.withCapacity(b.len())
    var i: uint = 0
    while i < b.len() {
        var c = b[i]
        if c >= b'A' && c <= b'Z' {
            c += 32
        }
        out.push(c as char)
        i += 1
    }
    out
}
