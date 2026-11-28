#!/usr/bin/env bash
# Build Relate for Android (arm64) and prepare its Java client, for the :android module.
#
# Relate has no official Android build yet (relatedb/relate#957), but it needs
# no engine changes: relate-ffi cross-compiles as-is with cargo-ndk, and the
# Java client only needs NativeLoader to load "relate_ffi" by name on Android
# (scripts/android-nativeloader.patch). Everything goes into kotlin/build/relate/
# (not in git): src/ (the Relate source), jniLibs/arm64-v8a/librelate_ffi.so, client/.
#
# Needs: the Android NDK (r30), rustup, cargo-ndk, git.
# Usage (from kotlin/):  scripts/build-relate-android.sh      RELATE_REF=v1.4.0 by default
set -euo pipefail

RELATE_REF="${RELATE_REF:-v1.4.0}"   # keep in step with the relate version in gradle/libs.versions.toml
NDK="${ANDROID_NDK_HOME:-$HOME/Library/Android/sdk/ndk/30.0.16248370}"
KOTLIN="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$KOTLIN/build/relate"
export PATH="$HOME/.cargo/bin:$PATH"

mkdir -p "$WORK"
if [ ! -d "$WORK/src" ]; then
  git clone --depth 1 --branch "$RELATE_REF" https://github.com/relatedb/relate.git "$WORK/src"
fi

# 1. The engine: librelate_ffi.so for arm64 phones (Android 12, API 31, and newer).
cd "$WORK/src"
rustup target add aarch64-linux-android    # for the toolchain pinned by rust-toolchain.toml
command -v cargo-ndk >/dev/null || cargo install cargo-ndk --locked
# Keep local paths out of the binary, then strip symbols (about 19 MB left).
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$HOME=/home"
ANDROID_NDK_HOME="$NDK" cargo ndk -t arm64-v8a -P 31 -o "$WORK/jniLibs" build -p relate-ffi --release
"$NDK/toolchains/llvm/prebuilt/$(ls "$NDK/toolchains/llvm/prebuilt" | head -1)/bin/llvm-strip" \
  --strip-unneeded "$WORK/jniLibs/arm64-v8a/librelate_ffi.so"

# 2. The Java client of the same version, with the Android loading patch.
rm -rf "$WORK/client"
mkdir -p "$WORK/client"
cp -R "$WORK/src/clients/java/src/main/java" "$WORK/client/java"
mkdir -p "$WORK/client/resources/ai/relatedb"
cp "$WORK/src/clients/java/src/main/resources/ai/relatedb/relate.properties" "$WORK/client/resources/ai/relatedb/"
patch -p5 "$WORK/client/java/ai/relatedb/NativeLoader.java" < "$KOTLIN/scripts/android-nativeloader.patch"

ls -lh "$WORK/jniLibs/arm64-v8a/librelate_ffi.so"
echo "Relate $RELATE_REF for Android is ready in $WORK"
