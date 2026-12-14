---
paths:
  - "host.yaml"
  - "**/host.yaml"
  - ".github/workflows/deploy*.yml"
  - "site/**"
  - "**/site/**"
---
<!-- Generated from kenseehart/shared claude-rules/deploy-policy.md (1637028) by host tools/rules-sync. Edit it there: changes here are overwritten. -->
# Site deploys (all of Ken's web sites)

Every site deploys to A2 through the shared action in kenseehart/shared `web/site-deploy`
(README there), called at a pinned commit from the site's `.github/workflows/deploy.yml`.

- **Stage:** every push to main deploys `https://stage.<domain>` (noindex, its own sign-in data).
  Merge to main and push; that is the only way to stage. Check stage before a release.
- **Live:** only a release. Run the site's Deploy workflow with mode `release`: it tags main's newest
  stage-passed commit `deploy-YYYYMMDD-HHMM` (UTC) and deploys it. Claude sessions may release (Ken,
  2026-12-13). Mode `preview` shows what a release would change, changing nothing.
- **Rollback:** mode `rollback` with an older `deploy-*` tag. It puts back the site's files only, not
  data outside the docroot (sign-in state, the church site's hymn data).
- Never move or delete a `deploy-*` tag. No dev, stage or deploy branches.
- `host.yaml` remotes are relative to the docroot (`.` or a folder): each tier's key is confined to
  its own folder on A2 (kenseehart/host `sites.yaml`, step `stage` and `secrets`).
- A failed deploy, origin check or Cloudflare purge is a failed deploy: fix the cause and re-run.
  Never work around it, and never use `rsync -a`/`-t` or the account's shared key.
- Change the sync, the checks or the purge only in the shared action, then move each site's pin.
