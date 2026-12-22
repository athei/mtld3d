#!/bin/sh
# Updates the mtld3d plugin for NotProton.
#
#   update.sh button ...     the plugin's buttons: look for a newer release and
#                            install it once the user confirms, all in the one
#                            window of window.js
#   update.sh postexit ...   after a game: look for a newer release in the
#                            background, at most once a day, and only note it
#
# The plugin lives in NotProton's support folder:
#
#   mtld3d/<version>/        the files of one release, this script among them
#   mtld3d/current           a symlink to the installed version's folder
#   plugins/mtld3d.conf      copies of plugin.conf and variant.conf of that
#   variants/mtld3d.conf     folder, which reach its files through `current`
#
# The archive also holds INSTALL.txt for people who open it, which is not
# installed.
#
# Moving `current` is the one step that installs a release: until then nothing
# the installed version uses has changed, and afterwards the new one is whole.
# The two .conf files follow, and a run that finds them behind redoes them.
#
# The version, the digest and the archive come from the network. The version
# has to look like one before it goes into a path or a URL, and the archive has
# to match the digest and hold nothing but the plugin before any of it is used.

API=https://api.github.com/repos/athei/mtld3d/releases/latest
DOWNLOADS=https://github.com/athei/mtld3d/releases/download
PROTOCOLS='=https'
OSASCRIPT=/usr/bin/osascript

ASSET=mtld3d-notproton.tar.xz
ARCHIVE_MAX_BYTES=134217728
UNPACKED_MAX_BYTES=536870912
CHECK_INTERVAL=86400

ROOT="$HOME/Library/Application Support/notproton"
BASE="$ROOT/mtld3d"

# Whether $1 is a release tag, vX.Y.Z.
is_release() {
    case $1 in
    '' | *[!v0-9.]*) return 1 ;;
    esac
    printf '%s\n' "$1" |
        grep -Eqx 'v(0|[1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})'
}

# Whether $1 can name a version folder. A build between two releases carries
# `git describe`, such as v0.19.1-5-g119c0db, and one without tags a bare hash.
is_folder_name() {
    case $1 in
    '' | [!A-Za-z0-9]* | *[!A-Za-z0-9._-]* | current) return 1 ;;
    esac
}

# Whether release $1 is newer than version $2. A version that names no release
# is older than every release.
newer() {
    is_release "$1" || return 1
    installed_release=${2%%-*}
    is_release "$installed_release" || return 0
    left=${1#v} right=${installed_release#v}
    for _ in major minor patch; do
        [ "${left%%.*}" -gt "${right%%.*}" ] && return 0
        [ "${left%%.*}" -lt "${right%%.*}" ] && return 1
        left=${left#*.} right=${right#*.}
    done
    return 1
}

# The installed version, which names the folder `current` points at.
installed_version() {
    [ -L "$BASE/current" ] || return 1
    version=$(readlink "$BASE/current") || return 1
    is_folder_name "$version" && [ -d "$BASE/$version" ] || return 1
    printf '%s\n' "$version"
}

# Take the lock, waiting $1 seconds, and set up a work folder that goes away
# with this process. The folder is inside mtld3d/, so what is prepared in it is
# renamed into place. The lock is held until this process and its children end.
begin() {
    [ -w "$BASE" ] || return 1
    exec 9>>"$BASE/.lock"
    ${window:+attended} /usr/bin/lockf -s -t "$1" 9 || return 1
    rm -rf "$BASE"/.work.*
    work=$(mktemp -d "$BASE/.work.XXXXXX") || return 1
    trap 'rm -rf "$work"' EXIT
    trap 'exit 1' HUP INT TERM
}

# Remove the folders of the releases before the installed one. This runs at
# the start of the next run and not after an install, when a game that is
# starting may still copy files out of the folder it found.
#
# A folder of the installed release or a newer one stays: the install command in
# INSTALL.md takes no lock and may be filling it. One that was left unfinished
# goes when that version is installed, or once a newer one is.
prune() {
    for folder in "$BASE"/v*; do
        name=${folder##*/}
        [ -d "$folder" ] && [ ! -L "$folder" ] && is_release "${name%%-*}" || continue
        newer "${installed%%-*}" "$name" && rm -rf "$folder"
    done
}

# The release noted by the last check, when it is newer than the installed one.
noted_release() {
    noted=$(head -c 64 "$BASE/.available" 2>/dev/null) || return 1
    newer "$noted" "$installed" || return 1
    printf '%s\n' "$noted"
}

# plugin.conf of the installed version, with the "Update" row when a newer
# release is noted.
render_plugin() {
    row=
    if noted=$(noted_release); then
        row="[NOTPROTON_MTLD3D_UPDATE]
label       = Update
description = mtld3d $noted is available. The button asks before it installs it.
group       = Graphics: mtld3d ($installed)
depends     = NOTPROTON_MTLD3D
type        = button
button      = Update to $noted
run         = Library/Application Support/notproton/mtld3d/current/update.sh"
    fi
    while IFS= read -r line || [ -n "$line" ]; do
        printf '%s\n' "$line"
        if [ "$line" = '#@UPDATE@' ] && [ -n "$row" ]; then
            printf '\n%s\n' "$row"
        fi
    done <"$BASE/current/plugin.conf"
}

# Put $1 in the place of $2 when the two differ. A file that is not there stays
# away: the user removed the plugin.
replace() {
    [ -s "$1" ] && [ -f "$2" ] || return 1
    cmp -s "$1" "$2" || mv -f "$1" "$2"
}

# Bring the two .conf files in line with the installed version and the noted
# release.
sync_confs() {
    render_plugin >"$work/plugin.conf" &&
        cp "$BASE/current/variant.conf" "$work/variant.conf" &&
        replace "$work/variant.conf" "$ROOT/variants/mtld3d.conf" &&
        replace "$work/plugin.conf" "$ROOT/plugins/mtld3d.conf"
}

# Fetch $1 into the file $2 of at most $3 bytes, with the curl options after
# them. `-q` keeps the user's .curlrc out of it. While the window is open, the
# download does not outlive it.
fetch() {
    url=$1 file=$2 limit=$3
    shift 3
    ${window:+attended} /usr/bin/curl -q -fsSL --proto "$PROTOCOLS" --proto-redir "$PROTOCOLS" \
        --max-redirs 5 --max-filesize "$limit" "$@" -o "$file" "$url"
}

# One value out of the release's JSON; fails for one that is missing or null.
field() {
    /usr/bin/plutil -extract "$1" raw -o - "$work/release.json" 2>/dev/null
}

# Ask GitHub for the latest release within $1 seconds, into $latest, and the
# SHA-256 of its plugin archive, into $digest. $latest alone is set for a
# release that is not newer, whose archive nobody needs.
fetch_latest() {
    latest='' digest=''
    fetch "$API" "$work/release.json" 4194304 --connect-timeout 5 --max-time "$1" || return 1
    tag=$(field tag_name) && is_release "$tag" || return 1
    if newer "$tag" "$installed"; then
        find_digest || return 1
    fi
    latest=$tag
}

# The digest GitHub recorded for the archive, out of the release's file list.
find_digest() {
    count=$(field assets) || return 1
    case $count in
    '' | *[!0-9]* | ????*) return 1 ;;
    esac
    index=0
    while [ "$index" -lt "$count" ]; do
        if [ "$(field "assets.$index.name")" = "$ASSET" ]; then
            digest=$(field "assets.$index.digest") || return 1
            case $digest in
            sha256:*[!0-9a-f]*) return 1 ;;
            sha256:*) digest=${digest#sha256:} ;;
            *) return 1 ;;
            esac
            [ "${#digest}" -eq 64 ]
            return
        fi
        index=$((index + 1))
    done
    return 1
}

# Look for a newer release and note it, or that there is none. The time is
# noted first, so a check that fails counts as the day's check too.
check() {
    date +%s >"$BASE/.last-check" || return 1
    fetch_latest "$1" || return 1
    if newer "$latest" "$installed"; then
        printf '%s\n' "$latest" >"$work/available" &&
            mv -f "$work/available" "$BASE/.available"
    else
        rm -f "$BASE/.available"
    fi
}

# Whether a day has passed since the last check. A time in the future, left by
# a clock that was wrong, does not hold the check back.
check_is_due() {
    last=$(head -c 32 "$BASE/.last-check" 2>/dev/null)
    case $last in
    '' | *[!0-9]* | ?????????????*) return 0 ;;
    esac
    now=$(date +%s)
    [ "$last" -gt "$now" ] || [ $((now - last)) -ge "$CHECK_INTERVAL" ]
}

# Whether the archive $1 holds release $2 and nothing else: regular files and
# folders of the plugin under plain names, one symlink, `current`, to the
# release, and no more than the size limit. `tar -tv` prints a symlink as
# `name -> target` and a hard link as `name link to target`, so an entry of any
# other kind has another number of columns. The owners are printed as numbers,
# since a name out of the archive can be blank and take a column away.
archive_is_plugin() {
    tar --numeric-owner -tvf "$1" >"$work/list" 2>/dev/null || return 1
    LC_ALL=C awk -v version="$2" -v limit="$UNPACKED_MAX_BYTES" '
        BEGIN { folder = "mtld3d/" version "/" }
        /^l/ {
            if (NF != 11 || $9 != "mtld3d/current" || $10 != "->" || $11 != version) bad = 1
            next
        }
        !/^[-d]/ || NF != 9 { bad = 1; next }
        { size += $5 }
        /^d/ && ($9 == "mtld3d/" || $9 == "plugins/" || $9 == "variants/") { next }
        /^-/ && ($9 == "INSTALL.txt" || $9 == "plugins/mtld3d.conf" || $9 == "variants/mtld3d.conf") { next }
        index($9, folder) != 1 { bad = 1; next }
        $9 ~ /[^A-Za-z0-9._\/-]/ || $9 ~ /\/\./ || $9 ~ /\/\// { bad = 1 }
        END { exit (bad || NR == 0 || size > limit) }
    ' "$work/list"
}

# Whether the folder $1 is a whole release: files and folders only, and every
# file the two .conf files lead to.
release_is_whole() {
    [ -d "$1" ] && [ ! -L "$1" ] || return 1
    [ -z "$(find "$1" ! -type f ! -type d)" ] || return 1
    for file in stage64/d3d9.dll stage32/d3d8.dll stage32/d3d9.dll \
        variant/aarch64-unix/mtld3d.so variant/aarch64-windows/mtld3d.dll \
        variant/i386-windows/mtld3d.dll plugin.conf variant.conf update.sh \
        window.js; do
        [ -f "$1/$file" ] && [ -s "$1/$file" ] || return 1
    done
    [ -x "$1/update.sh" ] && sh -n "$1/update.sh" 2>/dev/null
}

# Download release $latest, check all of it, and make it the installed one.
install_latest() {
    archive=$work/$ASSET
    show busy "Downloading mtld3d $latest…"
    fetch "$DOWNLOADS/$latest/$ASSET" "$archive" "$ARCHIVE_MAX_BYTES" \
        --connect-timeout 10 --speed-limit 1024 --speed-time 30 --max-time 900 || return 1
    show busy "Installing mtld3d $latest…"
    sum=$(/usr/bin/shasum -a 256 "$archive") || return 1
    [ "${sum%% *}" = "$digest" ] || return 1
    archive_is_plugin "$archive" "$latest" || return 1
    mkdir "$work/new" || return 1
    tar -xf "$archive" -C "$work/new" "mtld3d/$latest" || return 1
    release_is_whole "$work/new/mtld3d/$latest" || return 1

    # A folder of this name is left over from a run that ended before `current`
    # moved, as long as `current` still points at the older version.
    [ "$(installed_version)" = "$installed" ] || return 1
    rm -rf "${BASE:?}/$latest" &&
        mv "$work/new/mtld3d/$latest" "$BASE/$latest" &&
        ln -s "$latest" "$work/current" || return 1
    /bin/sync
    window_is_open && mv -fh "$work/current" "$BASE/current" || return 1
    installed=$latest
    rm -f "$BASE/.available"
    sync_confs
    return 0
}

# Open the window, whose process is $window. It reads what to show from the
# folder $panel, which it removes when it ends.
open_window() {
    panel=$(mktemp -d "${TMPDIR:-/tmp}/mtld3d.XXXXXX") || return 1
    show busy 'Looking for a new version…'
    "$OSASCRIPT" -l JavaScript "$BASE/current/window.js" "$panel" "$BASE/.front" &
    window=$!
}

window_is_open() {
    kill -0 "$window" 2>/dev/null
}

# Put the text $2 into the window, with what belongs to the kind $1: `busy` a
# progress bar, `ask` the question's two buttons, `done` one to close it.
show() {
    { printf '%s\n%s\n' "$1" "$2" >"$panel/state.new" &&
        mv -f "$panel/state.new" "$panel/state"; } 2>/dev/null
}

# Show $1 as the end of the run, and wait until the user closes the window.
tell() {
    show done "$1"
    wait "$window" 2>/dev/null
}

# Ask $1; fails when the window goes away without the answer "Install".
confirm() {
    show ask "$1"
    while window_is_open; do
        [ -e "$panel/install" ] && return 0
        sleep 0.05
    done
    return 1
}

# Run a command that ends early when the window does, by the user or because
# this script ended. It runs in the background, so a signal ends the wait.
attended() {
    (
        "$@" &
        command=$!
        while kill -0 "$command" 2>/dev/null; do
            window_is_open || kill "$command" 2>/dev/null
            sleep 0.05
        done
        wait "$command"
    ) &
    wait $!
}

button() {
    if [ -w "$BASE" ]; then
        # Held by this script and its window, so one window is open at a time.
        exec 8>>"$BASE/.window"
        if ! /usr/bin/lockf -s -t 0 8; then
            : >"$BASE/.front"
            return
        fi
        rm -f "$BASE/.front"
    fi
    open_window || return
    if ! installed=$(installed_version); then
        tell 'This mtld3d install is damaged. Install it again to repair it.'
        return
    fi
    # The check after a game may be running, and ends within its time limit.
    if ! begin 15; then
        tell "Could not check for a new mtld3d: its folder is in use or cannot be written. $installed stays installed."
        return
    fi
    prune
    if ! check 20; then
        sync_confs
        tell "Could not check for a new mtld3d. $installed stays installed."
        return
    fi
    sync_confs
    if ! newer "$latest" "$installed"; then
        tell "mtld3d $installed is up to date."
        return
    fi
    confirm "mtld3d $latest is available. You have $installed. Install it now?" || return
    if install_latest; then
        tell "mtld3d $latest is installed. Games use it from their next start. The new version number only shows after you reopen the game's settings page."
    else
        tell "mtld3d $latest could not be installed. $(installed_version) stays installed."
    fi
}

background() {
    begin 0 || return
    check_is_due || return
    installed=$(installed_version) || return
    prune
    check 10
    sync_confs
}

main() {
    PATH=/usr/bin:/bin:/usr/sbin:/sbin
    export PATH
    window=
    umask 022
    case $HOME in
    /*) ;;
    *) return 1 ;;
    esac
    [ -d "$BASE" ] || return 1
    case $1 in
    button) button ;;
    postexit)
        # NotProton waits for this command before it reports the game as
        # ended, so the check goes on without it, in a process group of its
        # own that a signal to NotProton's does not reach.
        set -m
        (background) </dev/null >/dev/null 2>&1 &
        ;;
    *) return 1 ;;
    esac
    return 0
}

# On one line with its exit, so the shell has read the whole file before an
# update moves it.
main "$@"; exit
