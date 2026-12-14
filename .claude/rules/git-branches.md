<!-- Generated from kenseehart/shared claude-rules/git-branches.md (7beadfd) by host tools/rules-sync. Edit it there: changes here are overwritten. -->
# Git branches (all of Ken's repos)

Ken is the only engineer. Keep branches to a minimum and get work onto main fast.

- Work on main. When tests pass, commit, merge and push to main yourself. No PRs.
- If a branch is really needed (a risky change, or the platform makes one for you), call it
  `wip/<channel-or-agent>/<topic>` when you can choose, and merge or delete it within 2 days.
- Before you stop, finish your branch: merge it to main and delete it. If you can't, end your report
  with "Branch <name> is not merged: <why>".
- Nothing lives only on one machine: push what you commit; no long-lived stashes or uncommitted work.
- A daily sweep deletes branches already fully merged into main and lists branches unmerged for over
  2 days. If it names your branch, merge it, delete it, or say why it must stay.
