#!/usr/bin/env bash
# Writes the context the Claude review reads into .review/ (ADR 0021).
# Only text written by the two owners, or by this workflow's earlier runs, gets in. Anyone on
# GitHub can comment on a public issue, so other people's comments never reach the reviewer.
# Usage: review-context.sh <pr_number>. Needs GH_TOKEN and GITHUB_REPOSITORY.
set -euo pipefail

pr="$1"
repo="$GITHUB_REPOSITORY"
owners='["roberto-cantero","probablynotmarti"]'
bot='github-actions[bot]'
out=.review
mkdir -p "$out"

# The linked tickets: their bodies when an owner wrote them, and owners' comments.
{
  echo "# Linked tickets"
  issues=$(gh pr view "$pr" --repo "$repo" --json closingIssuesReferences \
    --jq '.closingIssuesReferences[].number')
  if [ -z "$issues" ]; then
    echo
    echo "The PR links no ticket."
  fi
  for n in $issues; do
    gh issue view "$n" --repo "$repo" --json number,title,author,body,comments |
      jq -r --argjson owners "$owners" '
        "\n## #\(.number): \(.title)\n",
        (if (.author.login as $a | $owners | index($a)) then .body
         else "(Body left out: not written by an owner.)" end),
        (.comments[] | select(.author.login as $a | $owners | index($a))
         | "\n### Comment by \(.author.login)\n\n\(.body)")'
    parent=$(gh api "repos/$repo/issues/$n/parent" --jq '.number' 2>/dev/null || true)
    if [ -n "$parent" ]; then
      gh issue view "$parent" --repo "$repo" --json number,title,author,body |
        jq -r --argjson owners "$owners" '
          "\n## Parent spec #\(.number): \(.title)\n",
          (if (.author.login as $a | $owners | index($a)) then .body
           else "(Body left out: not written by an owner.)" end)'
    fi
  done
} >"$out/ticket.md"

# Earlier review findings on this PR and the owners' replies to them.
{
  echo "# Earlier review findings and replies"
  gh api --paginate "repos/$repo/pulls/$pr/comments" |
    jq -s -r --argjson owners "$owners" --arg bot "$bot" '
      add // [] | map(select(.user.login == $bot or (.user.login as $a | $owners | index($a))))
      | sort_by(.created_at)[]
      | "\n## Comment \(.id) by \(.user.login)"
        + (if .in_reply_to_id then ", reply to \(.in_reply_to_id)" else "" end)
        + " on \(.path):\(.line // .original_line)"
        + (if .line == null then " (line changed since)" else "" end)
        + "\n\n\(.body)"'
  gh api --paginate "repos/$repo/pulls/$pr/reviews" |
    jq -s -r --argjson owners "$owners" '
      add // [] | map(select((.user.login as $a | $owners | index($a)) and .body != ""))
      | sort_by(.submitted_at)[]
      | "\n## Review by \(.user.login) (\(.state))\n\n\(.body)"'
  gh api --paginate "repos/$repo/issues/$pr/comments" |
    jq -s -r --argjson owners "$owners" --arg bot "$bot" '
      add // [] | map(select(.user.login == $bot or (.user.login as $a | $owners | index($a))))
      | sort_by(.created_at)[]
      | "\n## PR comment by \(.user.login)\n\n\(.body)"'
} >"$out/history.md"
