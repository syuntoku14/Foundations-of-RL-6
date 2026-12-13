#!/usr/bin/env bash
set -euo pipefail

: "${GITHUB_SHA:?Source commit is required}"
: "${GITHUB_REPOSITORY:?Repository name is required}"
pdf_file=$(realpath "${1:?Path to the generated PDF is required}")
test -s "$pdf_file"

# Use a separate worktree so the checked-out sources are never replaced.
publish_dir=$(mktemp -d)
cleanup() {
  git worktree remove --force "$publish_dir" >/dev/null 2>&1 || rmdir "$publish_dir" 2>/dev/null || true
}
trap cleanup EXIT

remote_ref=$(git ls-remote --heads origin refs/heads/pdf)
if [[ -n "$remote_ref" ]]; then
  git fetch origin refs/heads/pdf
  git worktree add --detach "$publish_dir" FETCH_HEAD
else
  git worktree add --detach "$publish_dir" HEAD
  git -C "$publish_dir" switch --orphan pdf-export
fi

cp "$pdf_file" "$publish_dir/slides.pdf"
printf '%s\n' "$GITHUB_SHA" > "$publish_dir/source-commit.txt"
cat > "$publish_dir/README.md" <<EOF_PDF
# 講義PDF

- [PDFを表示](slides.pdf)
- [PDFをダウンロード](https://github.com/${GITHUB_REPOSITORY}/raw/refs/heads/pdf/slides.pdf)
- [生成元のコミット](https://github.com/${GITHUB_REPOSITORY}/commit/${GITHUB_SHA})

このブランチはGitHub Actionsが自動更新します。講義資料はmainブランチで編集してください。
EOF_PDF

git -C "$publish_dir" add -- slides.pdf source-commit.txt README.md
if ! git -C "$publish_dir" diff --cached --quiet; then
  git -C "$publish_dir" \
    -c user.name='github-actions[bot]' \
    -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
    commit -m "Export lecture PDF from $GITHUB_SHA"
  pdf_commit=$(git -C "$publish_dir" rev-parse HEAD)
  # Push from the source checkout to use actions/checkout's credentials.
  git push origin "$pdf_commit:refs/heads/pdf"
fi

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  printf '[講義PDFを表示](https://github.com/%s/blob/pdf/slides.pdf)\n' \
    "$GITHUB_REPOSITORY" >> "$GITHUB_STEP_SUMMARY"
fi
