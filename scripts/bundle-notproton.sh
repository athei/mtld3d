#!/bin/sh
# Packs the NotProton plugin out of an assembled `make bundle` stage.
#
#   scripts/bundle-notproton.sh <bundle stage> <version> <stage> <archive>
#
# <bundle stage> holds wine/, native/ and LICENSE as the bundle packs them,
# <stage> is a directory this script empties and fills, and <archive> is the
# .tar.xz it writes. The archive unpacks into NotProton's support folder;
# notproton/update.sh describes the layout, which it installs updates by.
set -eu

bundle=$1
version=$2
stage=$3
archive=$4
plugin=$(dirname "$0")/../notproton

case $version in
'' | [!A-Za-z0-9]* | *[!A-Za-z0-9._-]* | current)
    echo "bundle-notproton: '$version' cannot name the folder of a version" >&2
    exit 1
    ;;
esac

rm -rf "$stage" "$archive"
release=$stage/mtld3d/$version
mkdir -p "$stage/plugins" "$stage/variants" "$release/stage64" "$release/stage32" \
    "$release/variant/aarch64-unix" "$release/variant/aarch64-windows" \
    "$release/variant/i386-windows"

cp "$bundle/native/aarch64-windows/d3d9.dll" "$release/stage64/"
cp "$bundle/native/i386-windows/d3d9.dll" "$release/stage32/"
cp "$bundle/native/i386-windows/d3d8.dll" "$release/stage32/"
cp "$bundle/wine/aarch64-unix/mtld3d.so" "$release/variant/aarch64-unix/"
cp "$bundle/wine/aarch64-windows/mtld3d.dll" "$release/variant/aarch64-windows/"
cp "$bundle/wine/i386-windows/mtld3d.dll" "$release/variant/i386-windows/"
cp "$bundle/LICENSE" "$plugin/variant.conf" "$plugin/update.sh" "$plugin/window.js" "$release/"
sed "s/@VERSION@/$version/g" "$plugin/plugin.conf" >"$release/plugin.conf"
# NotProton ignores a row whose heading is longer, and with it the plugin.
if grep -Eq '^group *= *.{65}' "$release/plugin.conf"; then
    echo "bundle-notproton: a group is over 64 characters with '$version'" >&2
    exit 1
fi

cp "$release/plugin.conf" "$stage/plugins/mtld3d.conf"
cp "$release/variant.conf" "$stage/variants/mtld3d.conf"
ln -s "$version" "$stage/mtld3d/current"
cp "$plugin/INSTALL.txt" "$stage/"

# NotProton tells one set of variant files from another by their sizes and
# times, so every archive carries the time it was packed.
find "$stage" -type d -exec chmod 755 {} +
find "$stage" -type f -exec chmod 644 {} +
chmod 755 "$release/update.sh" "$release/variant/aarch64-unix/mtld3d.so"
find "$stage" -type f -exec touch {} +

# The order installs: a run cut short before `current` leaves the version that
# was installed in place, and one cut short after it still has its .conf files,
# which reach the new version through `current`.
tar --no-mac-metadata --no-xattrs --no-acls --no-fflags \
    --uid 0 --gid 0 --uname root --gname wheel -cJf "$archive" -C "$stage" \
    INSTALL.txt "mtld3d/$version" mtld3d/current variants/mtld3d.conf plugins/mtld3d.conf
