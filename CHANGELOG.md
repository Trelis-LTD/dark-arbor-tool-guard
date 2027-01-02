# Changelog

All notable changes to `dark-arbor-tool-guard` are documented here.

## [Unreleased]

### Removed
- Removed the public `sync` CLI subcommand, `dark_arbor_tool_guard/r2_sync.py`, R2 inbox re-exports from `dark_arbor_tool_guard.export` (`sync_inbox`, `r2_put_bytes`, `resolve_inbox_r2_config`, `resolve_source_id`, `format_sync_summary`), and its README instructions (replaced by daily collection; scheduled to ship with the next security release). Offline local `dark-arbor-tool-guard export` is unchanged.
