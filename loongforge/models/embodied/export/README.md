# PhyAI bundle export

A bundle is a directory PhyAI loads directly. It is the only interface
between this repository and PhyAI: nothing here imports `phyai`, and
nothing in `phyai` imports `loongforge`.

This package owns the parts every exporter shares — the on-disk layout
(`bundle.py`), the manifest and capability claim (`manifest.py`), the
export-time self-check (`report.py`), the declarative key-name transform
(`keymap.py`), and the `config.json` field-coverage assertion
(`config_bridge.py`).

A per-model exporter lives next to its `modeling_<name>.py`, so that a
change to the model and a change to its export rules land in the same
directory and the same review. Each one exposes:

```python
def key_map() -> KeyMap: ...
def translate_config(model_cfg) -> dict: ...
def export(model, model_cfg, dest, ...) -> ExportReport: ...
```

Implemented: `pi05` (`../pi05/export_pi05.py`), `dreamzero`
(`../dreamzero/export_dreamzero.py`) and `vpp2` (`../vpp2/export_vpp2.py`).
The user-facing walkthrough is `docs/source/advance/phyai_quickstart.md`.

## Two layouts

Most plugins resolve everything from `checkpoint_dir`: one `config.json`
holding the plugin's own config, plus `model.safetensors`. `write_bundle`
writes exactly that.

The `vpp2` plugin does not. Its `config.json` is a *release manifest*
(`variants.<name>.{video_checkpoint,action_checkpoint}` and
`shared_assets.wan_model_dir`), and it loads the two experts from
separate files. `export_vpp2.py` therefore assembles that layout itself
from this package's primitives — `prepare_dest`, `materialise`,
`write_weights`, `write_json` — rather than through `write_bundle`.

## Gate severities

`ExportReport` has three, and the difference is where the failure lands:

| Method | On failure |
| --- | --- |
| `require` | Raises at the call site. |
| `record` | Deferred; the write refuses the bundle. |
| `advise` | Never blocks; shows up in `unmet`. |

A bundle whose blocking gates failed must not exist on disk, because a
bundle without a passing report is indistinguishable from a good one at
load time.
