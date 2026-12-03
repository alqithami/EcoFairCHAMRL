#!/bin/sh
set -eu

capu_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
capu_out=${1:-"$capu_dir/build/capu_native"}
mkdir -p -- "$(dirname -- "$capu_out")"
"${CC:-cc}" -std=c99 -O2 -Wall -Wextra -Werror -pedantic \
    -I "$capu_dir/core" \
    "$capu_dir/core/capu_core.c" \
    "$capu_dir/core/capu_stream.c" \
    "$capu_dir/native/main.c" \
    -o "$capu_out"
printf '%s\n' "$capu_out"
