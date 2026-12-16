// Glob matching for snapshot `include` and `exclude` filters.
//
// Follows Python `huggingface_hub` (`fnmatch`) semantics: `*` matches any
// sequence of characters (including `/`), `?` matches one character, and
// `[abc]` / `[a-z]` / `[!abc]` matches a character class.

package hf

/// Matches `text` against an `fnmatch`-style glob `pattern`.
public func globMatches(pattern: &string, text: &string) -> bool {
    let p = pattern.asBytes()
    let t = text.asBytes()
    globMatchBytes(p, 0, t, 0)
}

func globMatchBytes(p: &[uint8], var pi: uint, t: &[uint8], var ti: uint) -> bool {
    var starPi: Option<uint> = None
    var starTi: uint = 0

    while ti < t.len() {
        if pi < p.len() {
            let pc = p[pi]
            if pc == b'*' {
                while pi < p.len() && p[pi] == b'*' {
                    pi += 1
                }
                if pi == p.len() {
                    return true
                }
                starPi = Some(pi)
                starTi = ti
                continue
            }
            if pc == b'?' {
                pi += 1
                ti += 1
                continue
            }
            if pc == b'[' {
                if let Some((matched, nextPi)) = matchCharClass(p, pi, t[ti]) {
                    if matched {
                        pi = nextPi
                        ti += 1
                        continue
                    }
                } else if t[ti] == b'[' {
                    pi += 1
                    ti += 1
                    continue
                }
            } else if pc == t[ti] {
                pi += 1
                ti += 1
                continue
            }
        }

        if let Some(sp) = starPi {
            starTi += 1
            ti = starTi
            pi = sp
        } else {
            return false
        }
    }

    while pi < p.len() && p[pi] == b'*' {
        pi += 1
    }
    pi == p.len()
}

/// Parses a `[...]` character class starting at `p[start] == '['`.
/// Returns `Some((matched, nextIndexAfterClosingBracket))`, or `None` if unclosed.
func matchCharClass(p: &[uint8], start: uint, ch: uint8) -> Option<(bool, uint)> {
    var i = start + 1
    if i >= p.len() {
        return None
    }
    var negate = false
    if p[i] == b'!' || p[i] == b'^' {
        negate = true
        i += 1
    }
    var matched = false
    var first = true
    while i < p.len() {
        if p[i] == b']' && !first {
            let result = if negate { !matched } else { matched }
            return Some((result, i + 1))
        }
        first = false
        let lo = p[i]
        if i + 2 < p.len() && p[i + 1] == b'-' && p[i + 2] != b']' {
            let hi = p[i + 2]
            if ch >= lo && ch <= hi {
                matched = true
            }
            i += 3
        } else {
            if ch == lo {
                matched = true
            }
            i += 1
        }
    }
    None
}

/// Returns `true` if `path` passes the `include` and `exclude` glob filters.
///
/// - When `include` is non-empty, `path` must match at least one include pattern.
/// - When `exclude` is non-empty, `path` must not match any exclude pattern.
internal func matchesFilters(path: &string, include: &[string], exclude: &[string]) -> bool {
    if !include.isEmpty() {
        var any = false
        var i: uint = 0
        while i < include.len() {
            let pat = include[i].asStr()
            if globMatches(pat, path) || (pat.endsWith("/") && path.startsWith(pat)) {
                any = true
                break
            }
            i += 1
        }
        if !any {
            return false
        }
    }
    var j: uint = 0
    while j < exclude.len() {
        let pat = exclude[j].asStr()
        if globMatches(pat, path) || (pat.endsWith("/") && path.startsWith(pat)) {
            return false
        }
        j += 1
    }
    true
}
