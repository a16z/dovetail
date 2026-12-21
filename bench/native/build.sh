#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
out="$PWD/target/native"
src="$out/upstream"
tag=v2.1.0
commit=c9999d77599a9f0f0281ad745ad59a83f177b22c
mkdir -p "$out"
export TMPDIR="$out"
if [ ! -d "$src" ]; then
    git clone --depth 1 --branch "$tag" https://github.com/pq-code-package/mldsa-native.git "$src"
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$commit" ] ||
   [ -n "$(git -C "$src" status --porcelain --untracked-files=all)" ]; then
    echo "Expected clean mldsa-native $tag at $commit in $src" >&2
    exit 1
fi

cc=${CC:-cc}
case $(uname -m) in
    arm64|aarch64) cpu=-mcpu=native ;;
    *) cpu=-march=native ;;
esac
set -- -O3 "$cpu" -I"$src/mldsa" -DMLD_CONFIG_NAMESPACE_PREFIX=mldsa \
    -DMLD_CONFIG_MULTILEVEL_BUILD -DMLD_CONFIG_NO_RANDOMIZED_API \
    -DMLD_CONFIG_NO_KEYPAIR_API -DMLD_CONFIG_NO_SIGN_API \
    -DMLD_CONFIG_USE_NATIVE_BACKEND_ARITH -DMLD_CONFIG_USE_NATIVE_BACKEND_FIPS202
{
    echo "mldsa-native $tag $commit"
    "$cc" --version
    echo "$@"
    "$cc" "$@" -DMLD_CONFIG_PARAMETER_SET=44 -DMLD_CONFIG_MULTILEVEL_WITH_SHARED \
        -E -dD "$src/mldsa/mldsa_native.c" > "$out/macros"
    grep -E '^#define MLD_(SYS_|ARITH_BACKEND_|FIPS202_.*_NEED_)' "$out/macros"
} > "$out/build.txt"
cat "$out/build.txt"

shared=-DMLD_CONFIG_MULTILEVEL_WITH_SHARED
for set in 44 65 87; do
    "$cc" "$@" -std=c11 "$shared" -DMLD_CONFIG_PARAMETER_SET=$set \
        -c "$src/mldsa/mldsa_native.c" -o "$out/$set.o"
    shared=-DMLD_CONFIG_MULTILEVEL_NO_SHARED
done
"$cc" "$@" -DMLD_CONFIG_MULTILEVEL_WITH_SHARED -DMLD_CONFIG_PARAMETER_SET=44 \
    -c "$src/mldsa/mldsa_native_asm.S" -o "$out/asm.o"
"$cc" "$@" -std=c11 -Wall -Wextra -Werror bench/native/native.c \
    "$out/44.o" "$out/65.o" "$out/87.o" "$out/asm.o" -o "$out/native"
