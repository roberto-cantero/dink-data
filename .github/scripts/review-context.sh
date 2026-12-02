#!/usr/bin/env bash
# Writes the context the Claude review reads into .review/ (ADR 0021).
# Only text written by the two owners, or by this workflow's earlier runs, gets in. Anyone on
# GitHub can comment on a public issue, so other people's comments never reach the reviewer.
# The files are JSON: each entry's author comes from GitHub, so a comment body can't pose as
# another entry or another author.
# Usage: review-context.sh <pr_number>. Needs GH_TOKEN and GITHUB_REPOSITORY.
set -euo pipefail

pr="$1"
repo="$GITHUB_REPOSITORY"
owners='["roberto-cantero","probablynotmarti"]'
bot='github-actions[bot]'
out=.review
mkdir -p "$out"

# The PR itself and its diff. Its title and body are the author's text.
gh pr view "$pr" --repo "$repo" --json number,title,body,author,baseRefName,files \
  --jq '{number, title, author: .author.login, base: .baseRefName, body,
         files: [.files[] | {path, additions, deletions}]}' >"$out/pr.json"
gh pr diff "$pr" --repo "$repo" >"$out/diff.patch"

# The linked tickets and their parent specs: bodies an owner wrote, and owners' comments.
ticket() {
  gh issue view "$1" --repo "$repo" --json number,title,author,body,comments |
    jq --argjson owners "$owners" --arg role "$2" '
      def owner: . as $a | $owners | index($a) != null;
      {role: $role, number, title, author: .author.login,
       body: (if (.author.login | owner) then .body else null end),
       comments: [.comments[] | select(.author.login | owner)
                  | {author: .author.login, created_at: .createdAt, body}]}'
}
issues=$(gh pr view "$pr" --repo "$repo" --json closingIssuesReferences \
  --jq '.closingIssuesReferences[].number')
{
  for n in $issues; do
    ticket "$n" ticket
    parent=$(gh api "repos/$repo/issues/$n/parent" --jq '.number' 2>/dev/null || true)
    # The API prints an error body when there is no parent, so keep only a number.
    if [[ "$parent" =~ ^[0-9]+$ ]]; then ticket "$parent" parent_spec; fi
  done
} | jq -s '{note: "body is null when no owner wrote it", tickets: .}' >"$out/ticket.json"

# Earlier review findings on this PR, and the owners' comments, replies and review summaries.
{
  gh api --paginate "repos/$repo/pulls/$pr/comments" |
    jq '.[] | {kind: "inline_comment", id, author: .user.login, in_reply_to: .in_reply_to_id,
               path, line: (.line // .original_line), line_changed_since: (.line == null),
               created_at, body}'
  gh api --paginate "repos/$repo/pulls/$pr/reviews" |
    jq '.[] | select(.body != "") | {kind: "review", id, author: .user.login, state,
               created_at: .submitted_at, body}'
  gh api --paginate "repos/$repo/issues/$pr/comments" |
    jq '.[] | {kind: "pr_comment", id, author: .user.login, created_at, body}'
} | jq -s --argjson owners "$owners" --arg bot "$bot" '
    map(select(.author == $bot or (.author as $a | $owners | index($a) != null)))
    | sort_by(.created_at)' >"$out/history.json"
