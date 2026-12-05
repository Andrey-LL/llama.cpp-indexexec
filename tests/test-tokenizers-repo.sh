#!/usr/bin/env bash

if [ $# -lt 2 ]; then
    printf "Usage: $0 <git-repo> <target-folder> [<test-exe>]\n"
    exit 1
fi

if [ $# -eq 3 ]; then
    toktest=$3
else
    toktest="./test-tokenizer-0"
fi

if [ ! -x $toktest ]; then
    printf "Test executable \"$toktest\" not found!\n"
    exit 1
fi

repo=$1
folder=$2

if [ -d $folder ] && [ -d $folder/.git ]; then
    (cd $folder; git pull)
else
    git clone $repo $folder

    # byteswap models if on big endian
    if [ "$(uname -m)" = s390x ]; then
        for f in $folder/*/*.gguf; do
            echo YES | python3 "$(dirname $0)/../gguf-py/gguf/scripts/gguf_convert_endian.py" $f big
        done
    fi
fi

shopt -s globstar
tested=0
for gguf in $folder/**/*.gguf; do
    if [ -f $gguf.inp ] && [ -f $gguf.out ]; then
        first_line=$(head -n 1 "$gguf")
        if [ "$first_line" = "version https://git-lfs.github.com/spec/v1" ]; then
            printf 'Skipping "%s": Git LFS content is not hydrated (install git-lfs to run this fixture)\n' "$gguf"
            continue
        fi
        $toktest $gguf
        tested=$((tested + 1))
    else
        printf "Found \"$gguf\" without matching inp/out files, ignoring...\n"
    fi
done

if [ "$tested" -eq 0 ]; then
    printf 'No hydrated tokenizer GGUF fixtures were available\n'
    exit 77
fi

