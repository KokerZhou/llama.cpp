#!/bin/bash
# CANNGE 仓库对齐：克隆（或更新）fork 的 cannge 分支。
# 用法: bash scripts/01_clone_repo.sh [目标目录]
# 使用本机 SSH 配置，也可通过 GIT_SSH_COMMAND 指定已授权的密钥。
set -euo pipefail

DEST="${1:-cannge-ggml}"
REPO="git@github.com:KokerZhou/llama.cpp.git"

if [[ -e "$DEST/.git" ]]; then
    origin="$(git -C "$DEST" remote get-url origin)"
    case "$origin" in
        "$REPO"|https://github.com/KokerZhou/llama.cpp.git) ;;
        *) printf '%s\n' '目标目录的 origin 不是预期的 CANNGE fork。' >&2; exit 1 ;;
    esac
    if [[ "$(git -C "$DEST" branch --show-current)" != cannge || -n "$(git -C "$DEST" status --porcelain)" ]]; then
        printf '%s\n' '更新前请确认目标目录位于 cannge 分支，且工作树干净。' >&2
        exit 1
    fi
    git -C "$DEST" pull --ff-only "$REPO" cannge
    git -C "$DEST" remote set-url origin "$REPO"
else
    git clone --branch cannge --single-branch "$REPO" "$DEST"
fi

echo "== 当前 HEAD =="
git -C "$DEST" log --oneline -3
