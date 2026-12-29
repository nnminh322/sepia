#!/usr/bin/env bash
# =============================================================================
# check_paths.sh — static filesystem-path auditor for this repository.
#
# WHY THIS EXISTS
#   A refactor moved inputs and outputs but not every reference to them:
#       <root>/CL_Benchmark      ->  <root>/data/CL_Benchmark
#       <root>/TRACE-Benchmark   ->  <root>/data/TRACE-Benchmark
#       <root>/t5_configs        ->  <root>/data/t5_configs
#       <root>/embeddings_t5     ->  <root>/data/embeddings_t5
#       <root>/logs_and_outputs  ->  <root>/outputs/logs_and_outputs
#       <root>/results           ->  <root>/outputs/results
#   A leftover reference does not fail at parse time. It fails minutes or hours
#   into a run, as a FileNotFoundError that reads like a missing artifact rather
#   than a wrong path. This script finds those references before the run starts.
#
# WHAT IT DOES NOT DO
#   It sources nothing, evaluates nothing, and starts no work. Assignments are
#   parsed and expanded textually by awk; command substitutions are reported as
#   "dyn" rather than executed. Running this can never train, download or write.
#
# USAGE
#   bash appendix/runners/check_paths.sh            # findings + summary
#   bash appendix/runners/check_paths.sh --verbose  # also list ok/write/skipped
#   bash appendix/runners/check_paths.sh --no-color
#
# SILENCING A DELIBERATE REFERENCE
#   Put `check_paths: allow` in a comment on the offending line. Nothing else
#   silences a finding: there is no allowlist file and no old-path fallback,
#   because a silent fallback is this repository's top-listed hazard.
#
# EXIT STATUS
#   0  every in-repo read path resolves and no stale directory name was found
#   1  at least one BROKEN path or STALE reference (details above the summary)
#   2  bad invocation
# =============================================================================

set -uo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
RUNNERS_DIR="$(dirname "${SELF}")"
REPO_ROOT="$(cd "${RUNNERS_DIR}/../.." && pwd)"

VERBOSE=0
USE_COLOR=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        -v|--verbose) VERBOSE=1; shift ;;
        --no-color)   USE_COLOR=0; shift ;;
        -h|--help)    sed -n '2,38p' "${SELF}" | sed 's/^#\{1,\} \{0,1\}//'; exit 0 ;;
        *) echo "check_paths.sh: unknown argument '$1' (try --help)" >&2; exit 2 ;;
    esac
done

if [[ ${USE_COLOR} -eq 1 && -t 1 ]]; then
    C_RESET=$'\033[0m'; C_BOLD=$'\033[1m'; C_DIM=$'\033[2m'
    C_RED=$'\033[31m'; C_GREEN=$'\033[32m'; C_YELLOW=$'\033[33m'; C_BLUE=$'\033[36m'
else
    C_RESET=""; C_BOLD=""; C_DIM=""; C_RED=""; C_GREEN=""; C_YELLOW=""; C_BLUE=""
fi

# The six directories that moved, each with the parent it must have NOW.
STALE_SPEC="CL_Benchmark:data,TRACE-Benchmark:data,t5_configs:data,embeddings_t5:data,logs_and_outputs:outputs,results:outputs"

N_BROKEN=0; N_STALE=0; N_EXTERNAL=0; N_OK=0; N_WRITE=0; N_CHECKED=0; N_GUARD=0

hr()      { printf '%s\n' "${C_DIM}---------------------------------------------------------------------------${C_RESET}"; }
section() { printf '\n%s%s%s\n' "${C_BOLD}${C_BLUE}" "$1" "${C_RESET}"; hr; }
rel()     { printf '%s' "${1#"${REPO_ROOT}"/}"; }

# =============================================================================
# SECTION A — path-valued assignments in the shell runners
#
# Each script's assignments are replayed top-to-bottom inside awk, expanding
# only variables the file has already defined (plus REPO_ROOT / SCRIPT_DIR,
# which every runner derives from BASH_SOURCE identically). Verdicts:
#
#   ok       the path exists right now
#   BROKEN   inside the repo, read by the script, and absent      -> exit 1
#   EXTERNAL outside the repo (a sibling checkout, /kaggle, ...)  -> shown, but
#            it cannot be validated from here, so it does not fail the run
#   write    the script creates it itself — `mkdir -p "${V}"`, `--out "${V}"`,
#            or a `>`/`tee` redirect — so absence before the run is expected
#   guard    assigned inside an `if [[ -f ... ]]` fallback branch, so it is a
#            candidate the script tests, not the path of record
#   tmpl     still holds a runtime variable; the deepest STATIC ancestor is
#            checked instead, because no run-time value can conjure that up
#   dyn/skip a command substitution we refuse to run, or not a path at all
#
# The replay is deliberately conservative: a variable known to be EMPTY stays a
# template, and an unresolvable later assignment (OUT_DIR="$2") never overwrites
# an already-resolved default.
# =============================================================================

read -r -d '' AWK_EXTRACT <<'AWK_PROGRAM'
function trim(s) { sub(/^[ \t]+/, "", s); sub(/[ \t]+$/, "", s); return s }

# Quote-aware value scanner: consumes the shell word after '=', honouring
# "..." '...' \x and ${...} nesting, and stopping at an unquoted separator.
# This is what keeps `X="${A}" Y=1  # note` from swallowing the whole line.
function take_value(s,   i, n, c, q, depth, out) {
    n = length(s); out = ""; i = 1; depth = 0
    while (i <= n) {
        c = substr(s, i, 1)
        if (c == "\\" && i < n) { out = out substr(s, i + 1, 1); i += 2; continue }
        if (c == "\"" || c == "'") {
            q = c; i++
            while (i <= n) {
                c = substr(s, i, 1)
                if (c == "\\" && q == "\"" && i < n) { out = out substr(s, i + 1, 1); i += 2; continue }
                if (c == q) { i++; break }
                out = out c; i++
            }
            continue
        }
        if (c == "$" && substr(s, i + 1, 1) == "{") { depth++; out = out "${"; i += 2; continue }
        if (c == "}" && depth > 0)                  { depth--; out = out "}";  i++;    continue }
        if (depth == 0 && (c == " " || c == "\t" || c == ";" || c == "#" || c == "&" || c == "|")) break
        out = out c; i++
    }
    return out
}

# Collapse //, resolve . and .., preserve a leading slash.
function normpath(p,   abs, n, i, parts, st, top, out) {
    abs = (substr(p, 1, 1) == "/")
    gsub(/\/+/, "/", p)
    n = split(p, parts, "/"); top = 0
    for (i = 1; i <= n; i++) {
        if (parts[i] == "" || parts[i] == ".") continue
        if (parts[i] == "..") { if (top > 0) top--; continue }
        st[++top] = parts[i]
    }
    out = ""
    for (i = 1; i <= top; i++) out = out "/" st[i]
    if (!abs) sub(/^\//, "", out)
    if (out == "") out = abs ? "/" : "."
    return out
}

# Textual expansion. Known names are substituted; unknown ones survive verbatim
# so the caller can recognise a runtime template. Nothing is ever executed.
function expand(v,   pass, out, rest, tok, inner, name, def, colon, repl, changed) {
    for (pass = 0; pass < 12; pass++) {
        changed = 0

        # A variable known to be EMPTY (`: "${RUN_NAME:=}"`) is a value supplied
        # at run time, not a resolved one. Leaving the token in place keeps the
        # path a TEMPLATE, so we check its static prefix instead of collapsing
        # "${LOG_DIR}/${RUN_NAME}/outputs" into a bogus "…/logs_and_outputs//outputs".
        out = ""; rest = v                       # ${NAME} (innermost resolves first)
        while (match(rest, /\$\{[A-Za-z_][A-Za-z0-9_]*\}/)) {
            tok = substr(rest, RSTART, RLENGTH); name = substr(tok, 3, length(tok) - 3)
            out = out substr(rest, 1, RSTART - 1)
            if (name in VAR && VAR[name] != "") { out = out VAR[name]; changed = 1 } else out = out tok
            rest = substr(rest, RSTART + RLENGTH)
        }
        v = out rest

        out = ""; rest = v                       # $NAME
        while (match(rest, /\$[A-Za-z_][A-Za-z0-9_]*/)) {
            tok = substr(rest, RSTART, RLENGTH); name = substr(tok, 2)
            out = out substr(rest, 1, RSTART - 1)
            if (name in VAR && VAR[name] != "") { out = out VAR[name]; changed = 1 } else out = out tok
            rest = substr(rest, RSTART + RLENGTH)
        }
        v = out rest

        # ${NAME:-default} / ${NAME:=default} — take the default, which is what
        # an unset environment yields. This is the "overridable path" idiom.
        if (match(v, /\$\{[A-Za-z_][A-Za-z0-9_]*:[-=][^{}]*\}/)) {
            tok = substr(v, RSTART, RLENGTH); inner = substr(tok, 3, length(tok) - 3)
            colon = index(inner, ":")
            name  = substr(inner, 1, colon - 1)
            def   = substr(inner, colon + 2)
            repl  = (name in VAR && VAR[name] != "") ? VAR[name] : def
            v = substr(v, 1, RSTART - 1) repl substr(v, RSTART + RLENGTH)
            changed = 1
        }
        # ${NAME##pat} / ${NAME%%pat} / ${NAME:+x} — value unknowable statically.
        if (match(v, /\$\{[A-Za-z_][A-Za-z0-9_]*(##|#|%%|%|:\+|\[)[^{}]*\}/)) {
            v = substr(v, 1, RSTART - 1) "\001" substr(v, RSTART + RLENGTH)
            changed = 1
        }
        if (!changed) break
    }
    return v
}

# $(cd X && pwd) is the ONE command substitution we resolve, and only textually:
# it is how every runner derives SCRIPT_DIR / REPO_ROOT / CONTINUAL_DIR.
function try_cd_pwd(v,   arg) {
    if (v !~ /^\$\(cd .* && pwd\)$/) return ""
    arg = v
    sub(/^\$\(cd[ \t]+/, "", arg); sub(/[ \t]+&&[ \t]+pwd\)$/, "", arg)
    gsub(/"/, "", arg)
    if (arg ~ /\$\(dirname[ \t]+\$\{BASH_SOURCE\[0\]\}\)/) return SCRIPTDIR
    arg = expand(arg)
    if (arg ~ /[$\001]/) return ""
    return normpath(arg)
}

function is_pathish_name(n) {
    return (n ~ /(_DIR|_ROOT|_PATH|_FILE|_CONFIG|_JSON|_CACHE|DIR|ROOT)$/ \
            || n ~ /^(DATA|LOG|OUT|EMB|ARTIFACT|RESULT|RUN_ROOT)/)
}

function emit(status, name, val, note) { printf "%s\t%d\t%s\t%s\t%s\n", status, NR, name, val, note }

# Record VAR[name], but never let an unresolvable later assignment (a CLI
# capture such as OUT_DIR="$2") destroy an already-resolved default.
function setvar(name, v) {
    if (v ~ /[$\001]/ && (name in VAR) && VAR[name] !~ /[$\001]/ && VAR[name] != "") return
    VAR[name] = v
    if (name in MKVAR && v != "" && v !~ /[$\001]/) MKPATH[name] = v
}

function classify(name, raw,   v, cdv, probe, prefix, cut, i) {
    if (name ~ /^(PYTHONPATH|PATH|LD_LIBRARY_PATH|MANPATH|CLASSPATH)$/) return
    v = take_value(trim(raw))
    if (v == "") { setvar(name, ""); return }
    if (v ~ /\$[0-9@*#]/) return                        # "$1"/"$2": a runtime CLI argument

    if (v ~ /\$\(/) {
        cdv = try_cd_pwd(v)
        if (cdv != "") { setvar(name, cdv); return }
        emit("DYN", name, v, "command substitution, not executed")
        return                                          # leave VAR[name] unset
    }

    v = expand(v)
    setvar(name, v)
    if (v ~ /\001/) { emit("DYN", name, v, "shell parameter expansion"); return }

    # A two-segment bare id on a MODEL/TOKENIZER var is a hub name, not a path.
    if (v !~ /^[\/.~]/ && v !~ /\$/ && v ~ /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/ \
        && (name ~ /MODEL/ || name ~ /TOKENIZER/)) { emit("SKIP", name, v, "hub model id"); return }

    if (index(v, "/") == 0) return                      # bare word / flag list
    if (v ~ /:\/\//)        { emit("SKIP", name, v, "URL");  return }
    if (v ~ /^-/)           { emit("SKIP", name, v, "flag"); return }
    if (v ~ /^[^\/~.$]/ && !is_pathish_name(name)) { emit("SKIP", name, v, "not path-shaped"); return }

    probe = (substr(v, 1, 1) == "/") ? v : REPO "/" v

    if (index(probe, "$") > 0) {                        # runtime template
        cut = index(probe, "$")
        prefix = substr(probe, 1, cut - 1)
        if (!match(prefix, /\/[^\/]*$/)) { emit("DYN", name, v, "no static prefix"); return }
        prefix = normpath(substr(prefix, 1, RSTART - 1))
        if (prefix == "" || prefix == "/") { emit("DYN", name, v, "no static prefix"); return }
        emit(is_write(name, prefix) ? "WRITE" : (GUARDED ? "GUARD" : "TMPL"), name, v, prefix)
        return
    }
    probe = normpath(probe)
    emit(is_write(name, probe) ? "WRITE" : (GUARDED ? "GUARD" : "PATH"), name, v, probe)
}

# A path the script creates itself (mkdir -p) must not be reported as broken.
function is_write(name, p,   i) {
    if (name in MKVAR) return 1
    for (i in MKPATH) if (MKPATH[i] != "" && index(p "/", MKPATH[i] "/") == 1) return 1
    return 0
}

BEGIN { n = split(MKVARS, a, ","); for (i = 1; i <= n; i++) if (a[i] != "") MKVAR[a[i]] = 1 }

{
    line = $0
    if (line ~ /check_paths:[ \t]*allow/) next     # same opt-out as section B

    # An assignment guarded by an existence test is a fallback branch, not the
    # path of record. Track the guard so we can say so instead of failing.
    GUARDED = (prev ~ /(if|elif)[ \t]*\[\[?[ \t]*(!?[ \t]*-[fdersx][ \t])/) ? 1 : 0
    if (line !~ /^[ \t]*$/) prev = line

    # `: "${NAME:=default}"` — the runners' idiom for a soft default.
    if (match(line, /^[ \t]*:[ \t]+"?\$\{[A-Za-z_][A-Za-z0-9_]*:=/)) {
        s = line; sub(/^[ \t]*:[ \t]+"?\$\{/, "", s); sub(/\}"?[ \t]*$/, "", s)
        c = index(s, ":=")
        if (c > 0) classify(substr(s, 1, c - 1), substr(s, c + 2))
        next
    }
    # `NAME=value` and `export NAME=value`.
    if (match(line, /^[ \t]*(export[ \t]+)?[A-Za-z_][A-Za-z0-9_]*=/)) {
        s = trim(line); sub(/^export[ \t]+/, "", s)
        eq = index(s, "=")
        classify(substr(s, 1, eq - 1), substr(s, eq + 1))
        next
    }
}
AWK_PROGRAM

scan_script() {
    local file="$1" r; r="$(rel "${file}")"
    local sdir; sdir="$(cd "$(dirname "${file}")" && pwd)"
    local header=0 out mkvars

    # Which variables does this script WRITE to? A path the runner creates
    # itself must not be reported as missing before the run happens. Three
    # signals: `mkdir -p "${V}"`, `--out…  "${V}"`, and a `>`/`tee` redirect.
    mkvars="$( { grep -oE 'mkdir[^;&|]*' "${file}"
                 grep -oE -- '--out[a-z_-]*[ =]+"?\$\{?[A-Za-z_][A-Za-z0-9_]*' "${file}"
                 grep -oE '(>>?|tee[ \t]+(-a[ \t]+)?)[ \t]*"?\$\{?[A-Za-z_][A-Za-z0-9_]*' "${file}"
               } 2>/dev/null \
               | grep -oE '\$\{?[A-Za-z_][A-Za-z0-9_]*' | tr -d '${' | sort -u | paste -sd, -)"

    out="$(awk -v REPO="${REPO_ROOT}" -v SCRIPTDIR="${sdir}" -v MKVARS="${mkvars:-}" \
              'BEGIN{VAR["REPO_ROOT"]=REPO; VAR["SCRIPT_DIR"]=SCRIPTDIR; VAR["PWD"]=REPO}
               '"${AWK_EXTRACT}" "${file}" 2>/dev/null)" || return 0
    [[ -z "${out}" ]] && return 0

    while IFS=$'\t' read -r status lineno name value note; do
        [[ -z "${status:-}" ]] && continue
        local mark="" color="" detail="" show=0
        case "${status}" in
            PATH|TMPL)
                N_CHECKED=$((N_CHECKED + 1))
                local exists=1
                if [[ "${status}" == "TMPL" ]]; then [[ -d "${note}" ]] || exists=0
                else [[ -e "${note}" ]] || exists=0; fi
                if [[ ${exists} -eq 1 ]]; then
                    N_OK=$((N_OK + 1)); color="${C_GREEN}"; show=${VERBOSE}
                    mark="ok      "
                    [[ "${status}" == "TMPL" ]] && detail="  (static prefix ${note})"
                elif [[ "${note}" != "${REPO_ROOT}"/* && "${note}" != "${REPO_ROOT}" ]]; then
                    N_EXTERNAL=$((N_EXTERNAL + 1)); color="${C_YELLOW}"; show=1
                    mark="EXTERNAL"; detail="  -> ${note} (outside the repo; cannot verify here)"
                else
                    N_BROKEN=$((N_BROKEN + 1)); color="${C_RED}"; show=1
                    mark="BROKEN  "
                    detail="  -> ${note} does not exist"
                    [[ "${status}" == "TMPL" ]] && detail="  -> static prefix ${note} does not exist"
                fi ;;
            GUARD)
                if [[ -e "${note}" ]]; then color="${C_DIM}"; mark="guard   "; show=${VERBOSE}
                else N_GUARD=$((N_GUARD + 1)); color="${C_DIM}"; mark="guard   "; show=1; fi
                detail="  -> ${note} absent; existence-guarded fallback branch" ;;
            WRITE) N_WRITE=$((N_WRITE + 1)); color="${C_DIM}"; mark="write   "
                   detail="  (this script creates it)"; show=${VERBOSE} ;;
            DYN)   color="${C_DIM}"; mark="dyn     "; detail="  (${note})"; show=${VERBOSE} ;;
            SKIP)  color="${C_DIM}"; mark="skip    "; detail="  (${note})"; show=${VERBOSE} ;;
        esac
        [[ ${show} -eq 0 ]] && continue
        if [[ ${header} -eq 0 ]]; then printf '\n%s%s%s\n' "${C_BOLD}" "${r}" "${C_RESET}"; header=1; fi
        printf '%s  %s %s:%-4s %s=%s%s%s\n' \
            "${color}" "${mark}" "${r}" "${lineno}" "${name}" "${value}" "${detail}" "${C_RESET}"
    done <<< "${out}"
}

# =============================================================================
# SECTION B — the six pre-refactor directory names across the source tree
#
# A name counts only when it is used as a whole PATH SEGMENT (preceded by "/",
# or quoted and followed by "/") AND its parent is not the new one — data/ for
# the benchmarks and caches, outputs/ for the artefacts.
#
# When the parent is a variable we cannot resolve here, the hit is reported only
# if that variable names the repo root (REPO_ROOT, SCRIPT_DIR, T5_DIR, ...),
# because "<root>/CL_Benchmark" is exactly the shape the refactor invalidated,
# whereas "${RUN_ROOT}/logs_and_outputs" is legitimate — RUN_ROOT already ends
# in outputs/. Section A resolves those variables properly; this section is the
# textual net, so the two are deliberately complementary.
#
# A hit inside a comment is suppressed only when the comment explains the move
# (says was / old / moved / renamed / legacy / stale / path fix / previously /
# no longer / pre-refactor / leftover) — the annotation a real fix leaves behind.
#
# Scope: tracked source, config and docs. Captured run logs and the data/ and
# outputs/ trees are excluded: they are historical records of pre-refactor runs,
# so old paths there are evidence, not bugs.
# =============================================================================

read -r -d '' AWK_STALE <<'AWK_PROGRAM'
BEGIN {
    n = split(NAMES, tmp, ",")
    for (i = 1; i <= n; i++) { split(tmp[i], kv, ":"); WANT[kv[1]] = kv[2]; ORDER[i] = kv[1] }
    NNAMES = n
    ROOTLIKE = "^(REPO_ROOT|PROJECT_ROOT|ROOT_DIR|ROOT|SCRIPT_DIR|TIL_DIR|T5_DIR|SEPIA_DIR|CONTINUAL_DIR|BASE_DIR|PWD|CWD|HOME)$"
}

# The maximal run of path characters immediately before position `at`.
function path_before(s, at,   i, lo, c, out) {
    out = ""; lo = (at - 160 > 1) ? at - 160 : 1
    for (i = at - 1; i >= lo; i--) {
        c = substr(s, i, 1)
        if (c ~ /[A-Za-z0-9_$.{}()~\/-]/) out = c out; else break
    }
    return out
}

{
    # grep gave us  <file>:<lineno>:<text>
    p = index($0, ":"); if (p == 0) next
    f = substr($0, 1, p - 1); r = substr($0, p + 1)
    p = index(r, ":");  if (p == 0) next
    ln = substr(r, 1, p - 1); txt = substr(r, p + 1)
    if (ln !~ /^[0-9]+$/) next
    truncated = (length(txt) > 20000)
    if (truncated) txt = substr(txt, 1, 20000)

    if (txt ~ /check_paths:[ \t]*allow/) next        # explicit, documented opt-out

    EXPLAINS = (tolower(txt) ~ /(was |old |older|mov(e|ed|ing)|relocat|renamed|legacy|stale|history|historic|path fix|used to|previously|no longer|any ?more|pre-refactor|leftover|compat|symlink|deprecat|-> now|does not resolve|resolve any)/)
    LINE_IS_COMMENT = (txt ~ /^[ \t]*(#|\/\/|%|--|\*|<!--)/)
    # Prose and record files (.md, .json, .tex, notebooks) have no comment
    # syntax, so an explanation anywhere on the line is the only signal there is.
    PROSE = (f ~ /\.(md|json|tex|ipynb|txt)$/)

    for (k = 1; k <= NNAMES; k++) {
        nm = ORDER[k]; L = length(nm)
        s = txt; base = 0
        while ((q = index(s, nm)) > 0) {
            at = base + q                                   # 1-based position in txt
            s = substr(s, q + L); base = at + L - 1

            after  = substr(txt, at + L, 1)
            before = path_before(txt, at)

            # A hit that sits inside a comment — whether the whole line is one or
            # the hit follows a trailing '#'/'//' — is forgiven when that comment
            # explains the move. That annotation is what a real fix leaves behind.
            head = substr(txt, 1, at)
            if (EXPLAINS && (PROSE || LINE_IS_COMMENT || index(head, "#") > 0 || index(head, "//") > 0)) continue

            if (before != "" && substr(before, length(before), 1) != "/") continue  # e.g. gen_..._t5_configs
            if (before == "" && after != "/") continue                              # bare word, not a directory

            # before == "/" means the parent was cut off by a character that is
            # not part of a path. Two cases: a real absolute path ("/results/x"),
            # or a placeholder ("<...>/logs_and_outputs", "*/embeddings_t5").
            # Only a placeholder that names the REPO ROOT — <repo>, <root>,
            # <TIL> — is evidence; the rest prove nothing either way.
            if (before == "/") {
                ok = 0
                pc = (at >= 3) ? substr(txt, at - 2, 1) : ""
                if (at < 3 || pc ~ /[ \t"'"'"'=(,\[]/) ok = 1
                else if (pc == ">") {
                    j = at - 3; tokn = ""
                    while (j >= 1 && j > at - 25 && substr(txt, j, 1) != "<") { tokn = substr(txt, j, 1) tokn; j-- }
                    if (j >= 1 && substr(txt, j, 1) == "<" \
                        && tolower(tokn) ~ /^(repo|root|til|sepia|project|repo.root|project.root)$/) ok = 1
                }
                if (!ok) continue
            }

            parent = before; sub(/\/$/, "", parent)
            if (match(parent, /\/[^\/]*$/)) parent = substr(parent, RSTART + 1)
            isvar = (parent ~ /^\$/)
            gsub(/[${}"'"'"'()<>]/, "", parent)

            if (parent == WANT[nm]) continue                # already relocated: data/… or outputs/…

            # Only a reference anchored at the REPO ROOT is a refactor leftover.
            # "<root>/CL_Benchmark" is the bug; "/data/gpu/logs_and_outputs/<run>"
            # (someone else's disk) and "${RUN_ROOT}/logs_and_outputs" (RUN_ROOT
            # already ends in outputs/) are not.
            if (isvar) { if (parent !~ ROOTLIKE) continue }
            else if (parent != "" && parent !~ /^(\.|\.\.|repo|root|TIL|sepia|REPO_ROOT|PROJECT)$/) continue

            # Quote a window around the hit so the excerpt always shows it.
            lo = (at - 60 > 1) ? at - 60 : 1
            snippet = ((lo > 1) ? "…" : "") substr(txt, lo, 150) ((lo + 150 <= length(txt) || truncated) ? "…" : "")
            printf "%s\t%s\t%s\t%s\n", f, ln, nm, snippet
            next
        }
    }
}
AWK_PROGRAM

# Tracked source/config/doc files only — see the scope note above.
list_files() {
    if git -C "${REPO_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
        git -C "${REPO_ROOT}" ls-files -z --cached --others --exclude-standard
    else
        (cd "${REPO_ROOT}" && find . -type f -not -path '*/.git/*' -print0 | sed 's|^\./||')
    fi \
        | tr '\0' '\n' \
        | grep -vE '^(outputs|data|logs_and_outputs|rouge|\.git)/' \
        | grep -E '\.(sh|bash|py|env|config|cfg|ini|toml|ya?ml|json|md|tex|ipynb)$'
}

STALE_GREP='/(CL_Benchmark|TRACE-Benchmark|t5_configs|embeddings_t5|logs_and_outputs|results)([/"'"'"'[:space:],)}\]|$)|[="'"'"'](CL_Benchmark|TRACE-Benchmark|t5_configs|embeddings_t5|logs_and_outputs|results)/'

# =============================================================================
printf '%s%s%s\n'  "${C_BOLD}" "check_paths.sh — static path audit" "${C_RESET}"
printf '%sroot: %s%s\n' "${C_DIM}" "${REPO_ROOT}" "${C_RESET}"
printf '%ssources nothing, executes nothing, starts no work%s\n' "${C_DIM}" "${C_RESET}"

section "SECTION A — path-valued assignments in shell runners"
shopt -s nullglob
SCAN_LIST=("${REPO_ROOT}"/scripts/*.sh "${RUNNERS_DIR}"/*.sh)
shopt -u nullglob
for f in "${SCAN_LIST[@]}"; do
    [[ "${f}" == "${SELF}" ]] && continue        # this file names all six on purpose
    scan_script "${f}"
done
[[ ${N_BROKEN} -eq 0 && ${N_EXTERNAL} -eq 0 ]] && \
    printf '%severy in-repo path in %d scripts resolves (%d checked)%s\n' \
        "${C_GREEN}" "${#SCAN_LIST[@]}" "${N_CHECKED}" "${C_RESET}"
[[ ${VERBOSE} -eq 0 ]] && printf '\n%s(ok / write / dyn / skip lines hidden — rerun with --verbose)%s\n' \
    "${C_DIM}" "${C_RESET}"

section "SECTION B — references to the six pre-refactor directory names"
SELF_REL="$(rel "${SELF}")"
STALE_OUT="$(cd "${REPO_ROOT}" && list_files \
    | grep -vxF "${SELF_REL}" \
    | tr '\n' '\0' \
    | xargs -0 grep -InE "${STALE_GREP}" 2>/dev/null \
    | awk -v NAMES="${STALE_SPEC}" "${AWK_STALE}")"

if [[ -n "${STALE_OUT//[$'\n' ]/}" ]]; then
    prev_file=""
    while IFS=$'\t' read -r sfile sline sname stext; do
        [[ -z "${sfile:-}" ]] && continue
        N_STALE=$((N_STALE + 1))
        if [[ "${sfile}" != "${prev_file}" ]]; then
            printf '\n%s%s%s\n' "${C_BOLD}" "$(rel "${sfile}")" "${C_RESET}"; prev_file="${sfile}"
        fi
        printf '%s  STALE    %s:%-5s %s%s\n' "${C_YELLOW}" "$(rel "${sfile}")" "${sline}" "${sname}" "${C_RESET}"
        printf '           %s%s%s\n' "${C_DIM}" "${stext}" "${C_RESET}"
    done <<< "${STALE_OUT}"
else
    printf '%sno stale references outside history-explaining comments%s\n' "${C_GREEN}" "${C_RESET}"
fi

section "SUMMARY"
printf '  scripts scanned        %d\n'   "${#SCAN_LIST[@]}"
printf '  paths checked          %d\n'   "${N_CHECKED}"
printf '  resolved               %s%d%s\n' "${C_GREEN}" "${N_OK}" "${C_RESET}"
printf '  write targets          %s%d%s\n' "${C_DIM}"   "${N_WRITE}" "${C_RESET}"
printf '  guarded fallbacks      %s%d%s\n' "${C_DIM}"   "${N_GUARD}" "${C_RESET}"
printf '  EXTERNAL (unverified)  %s%d%s\n' \
    "$( ((N_EXTERNAL)) && printf '%s' "${C_YELLOW}" || printf '%s' "${C_GREEN}")" "${N_EXTERNAL}" "${C_RESET}"
printf '  BROKEN                 %s%d%s\n' \
    "$( ((N_BROKEN))   && printf '%s' "${C_RED}"    || printf '%s' "${C_GREEN}")" "${N_BROKEN}"   "${C_RESET}"
printf '  STALE names            %s%d%s\n' \
    "$( ((N_STALE))    && printf '%s' "${C_YELLOW}" || printf '%s' "${C_GREEN}")" "${N_STALE}"    "${C_RESET}"
hr

if ((N_BROKEN || N_STALE)); then
    printf '%sFAIL%s  fix the paths above, or — if a reference is deliberately\n' "${C_RED}${C_BOLD}" "${C_RESET}"
    printf '      historical — annotate it with a comment saying what it was\n'
    printf '      and why it stays. Never add a fallback to the old location.\n'
    exit 1
fi
printf '%sPASS%s\n' "${C_GREEN}${C_BOLD}" "${C_RESET}"
exit 0
