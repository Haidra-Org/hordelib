# The ComfyUI bridge

How hordelib embeds ComfyUI: which native ComfyUI surfaces it couples to, which behaviors it
deliberately overrides, and how each coupling is protected against drift when the pinned
ComfyUI version (see `hordelib/installation/manifest.json`) is bumped. The code lives in
`hordelib/comfy_horde.py` (the `Comfy_Horde` orchestrator) and `hordelib/execution/`
(the typed seams). Everything above this layer talks to the `ExecutionBackend` protocol
(`hordelib/execution/interface.py`) and never touches ComfyUI.

## The embedding shape

ComfyUI is designed to run behind its aiohttp `PromptServer`, but its executor only needs a
server-shaped object. hordelib runs the real `PromptExecutor` against
`HeadlessComfyServer` (`hordelib/execution/server_shim.py`), a named class exposing exactly
the surface the executor touches headless: `client_id` (assigned from `extra_data` each
run), `last_node_id` (written per node), `last_prompt_id` (written when a prompt
starts executing nodes), `sockets_metadata` (read only when previews are enabled), and
`send_sync` (every execution event). That surface is pinned by a strict fake
in `tests/test_comfy_contract_drift.py` that raises on any attribute access outside it, so
growth in ComfyUI's server expectations is discovered as a named test failure.

A fresh `PromptExecutor` is built per run, on purpose: a persistent executor's node caches
would pin tensors in RAM/VRAM directly against the worker's aggressive unload policy, and
executor construction is cheap. A consequence worth knowing: cross-run node caching never
happens, so the `cache_type`/`cache_args` plumbing in `_get_executor` only configures
within-run caching.

### Releasing a run's outputs

A discarded executor does not free what its run produced. Each cache keeps a binding per prompt
(`BasicCache.prompts`) that holds the prompt's `IsChangedCache`, whose `outputs_cache` points back at
the outputs cache, so the model patchers
a stock loader built, the conditioning, the latents and the decoded images are reachable only
by the cyclic collector. ComfyUI also tracks loaded models by weak reference, so such a patcher
stays in `current_loaded_models` until that collect. Without the release below, each stock-loader
job would leave its text encoder in host memory until such a collect.

The run path's `finally` block therefore ends every run, failed ones included, with two steps.
`Comfy_Horde._release_executor_caches` clears the entries, subcaches and per-prompt bindings of the
outputs and objects caches and sets each bound `IsChangedCache.outputs_cache` to `None`, which frees
the run's outputs by reference counting. It runs after the end-of-job unload, so a stock loader's patcher is still alive when the
unload walks the loaded set. `_collect_garbage_after_run` then calls `clear_gc_and_torch_cache`
at most once per `POST_RUN_COLLECT_MIN_INTERVAL_SECONDS` (10 s, the spacing of ComfyUI's prompt
worker), as a net for cycles the release does not know about. Every `clear_gc_and_torch_cache`
call restarts that spacing, so a run whose unload already collected does not collect twice.

## Event flow

During a run, ComfyUI pushes events (`execution_start`, `executing`, `executed`,
`progress_state`, `execution_error`, ...) into the shim's `send_sync`, which forwards them
to `Comfy_Horde.send_sync`. There they are parsed into typed models by
`hordelib.execution.comfy_events.parse_event` and dispatched on type: errors and interrupts
are logged with their full exception context, the raw event is forwarded to the embedder's
`comfyui_callback`. Every string key of a ComfyUI event payload lives only in
`comfy_events.py`; unknown labels or drifted payload shapes parse to `UnknownEvent` rather
than raising, and the drift tests assert every label the pinned ComfyUI actually emits
parses into a typed model.

## Output retrieval

Artifacts are not scraped from events. `execute()` returns a `PromptRun` with
`success`, `status_messages`, and `history_result` (`{"outputs": {node_title: ui_dict},
"meta": ...}`); `Comfy_Horde._collect_run_result` turns those into a typed
`PipelineRunResult` (`hordelib/execution/results.py`). Collection walks every list-valued
ui key of each output node's ui dict, keeping entries that carry an in-memory `BytesIO`
(the contract hordelib output nodes implement, e.g. `node_image_output.py`), and tags each
with its source node title. `HordeImageOutput` takes an optional `encode_png` input (default
true); when false it skips the PNG encode and its entries carry a PIL image under `pil_image`
with type `PIL` (`UI_ENTRY_IMAGE_KEY`, `UNENCODED_IMAGE_TYPE`), which collection keeps as well. The backend
turns such an entry into an `UnencodedImageArtifact` (`hordelib/execution/interface.py`), returned
only by `run_pipeline_unencoded`; `run_pipeline` returns `OutputArtifact`s and raises on an unencoded
entry, and `run_pipeline_unencoded` raises on an encoded one. Graphs are title-keyed (`ComfyGraph`), so the `history_result`
key is the node title declared in the pipeline's `OutputSpec`s; `run_pipeline` fails
loudly, naming the node and the typed error summary, when a declared output produced
nothing.

Two ComfyUI behaviors this relies on, both pinned by the drift tests: `history_result` is
assigned on the success and handled-error paths alike (a run is not returned when an
exception escapes the executor), and cached output nodes are delivered into it only when the
server has a `client_id`, which is why `extra_data` always carries one.

## Progress channels

Three channels exist, in priority order:

1. **The native global hook** (`comfy.utils.set_progress_bar_global_hook`, installed by
   `hordelib/execution/progress_hook.py`): the primary sampling-progress stream feeding the
   embedder's progress callback.
2. **`progress_state` events**: per-node pending/running/finished state for the whole
   graph, delivered for free because ComfyUI force-registers its `WebUIProgressHandler`
   against our server shim every run. Parsed by the typed event layer; useful for
   multi-stage graphs.
3. **The tqdm fallback**: the `OutputCollector` stdout parser, for processes without the
   native hook.

ComfyUI's newer `ProgressRegistry`/`ProgressHandler` API was evaluated and deliberately not
adopted: a registry and its handlers exist for one prompt only. `execute_async` creates the
registry with ComfyUI's handler and clears it when the prompt ends, so a handler of ours
would need a new monkeypatch to be registered for each run. The global hook is a
public, stable seam. The drift tests pin both facts so the decision is revisited if ComfyUI
changes either.

## Per-job measured VRAM footprint

Every image job publishes what it actually occupied on the device, so a consumer can price a model
from measurement instead of from a registry constant. `hordelib.api.record_job_vram_footprint`
brackets both execution paths: the monolithic run in `HordeLib._run_materialized`, and the sampler
stage of a disaggregated job in `HordeLib.sample_stage`. It wraps `record_job_vram_profile` (which
wraps `load_models_gpu` for the component union and samples on-device weights and device-wide use on
a background thread) and hands the result to the metrics collector as
`JobPhaseMetrics.vram_footprint`, alongside the rest of the job's phase metrics. The sampling period
is `JOB_VRAM_FOOTPRINT_POLL_INTERVAL_S` (50 ms): every job pays it, so it is looser than the interval
a dedicated calibration run uses.

The record (`hordelib.metrics.JobVramFootprint`) carries four measurements:

- `peak_resident_weights_mb`: the largest the on-device weight set ever got at one instant. This is
  the co-residency figure, and it sits below the component sum whenever the backend evicted or
  block-swapped something mid-run.
- `peak_device_used_mb`: device-wide used VRAM at its high-water, weights plus transient activation.
- `sum_component_weights_mb`: the union of every component loaded during the run, the conservative
  upper bound.
- `resident_weights_after_job_mb`: what the next job inherits on the card (0 when the run returned it).

It also carries the keying context: model name, baseline, width, height, batch size, and `stage`
(`whole_job` or `sample_stage`). Occupancy is only comparable within that bucket; a sampler-only
stage loads the UNet alone and carries the whole sampling activation, so its numbers describe a
different thing from a whole job on the same model. Every field defaults to `None`, so a producer
that cannot measure (no ComfyUI, no device) and an older producer both still emit a valid record.

**A footprint is one observation, not a budget.** It carries no safety margin, no allowance for a
neighbouring process, and no smoothing across runs: it is what one job did on one card under one
driver state. A consumer turning footprints into a forecast has to bucket them, aggregate across
runs, and add its own headroom. hordelib publishes the measurement and changes no registry constant
in `hordelib/feature_impact.py` on the strength of it.

Separately, the native progress hook samples two VRAM high-waters per step:
`JobPhaseMetrics.vram_used_high_water_mb` (the process-local view, which counts the torch allocator's
reclaimable cache as free and therefore under-states device occupancy) and
`vram_device_used_high_water_mb` (the device-wide reading from `get_torch_device_free_vram_mb`). The
first is kept unchanged for consumers already calibrated against it; the second is the one to compare
against hardware capacity.

## Model directories

Model paths are registered through `folder_paths.add_model_folder_path` via the
`MODEL_CATEGORY_DIRS` table in `hordelib/execution/model_dirs.py`, which is the single
declaration of the horde-directory-to-ComfyUI-category mapping. Registration appends, so
ComfyUI's own default directories (empty in horde deployments) keep precedence. The one
direct registry touch left is setting the extension filter for categories hordelib itself
introduces (`facerestore_models`), because the setter API cannot; it is confined to
`model_dirs.py`. `invalidate_filename_cache` covers the mid-process rescan needed when
files (textual inversions) appear between jobs.

## Checkpoint RAM cache

`SharedModelManager._models_in_ram` is a content-addressed, MB-budgeted LRU
(`hordelib/execution/component_cache.py`, `ComponentCache`) of loaded component tuples. Each entry is keyed
by a `ComponentCacheKey(kind, identity)`:

- **Full or subset checkpoint** (`file_type is None`): `kind=CHECKPOINT`, `identity=<model name>`. Every
  full-or-subset load of a model shares one entry, and the identity is free to derive so a warm hit resolves
  no record or disk path. A cached tuple is only reused when it covers every component the current request
  asks for: a component-subset load (a text-encode stage loads only the CLIP, an image lane only the VAE)
  caches `None` in the omitted slots, and a later, broader request treats such an entry as a miss, reloading
  from disk and replacing the entry with the fuller tuple. Seamless-tiling state is re-applied on reuse to
  whichever of the UNet and VAE are present.
- **Bare component** (`file_type` in {unet, vae, text_encoder}, loaded via `comfy.sd.load_diffusion_model`):
  `kind` is the component's slot (UNET/CLIP/VAE), `identity=<model name>:<file_type>`.
- **Which key a model loads under.** The main model loader's `file_type` comes from
  `main_loader_file_type(baseline)` (`pipeline/families/image_gen/baselines.py`): `unet` for a split-files
  baseline (Qwen-Image, Krea2, Anima, Z-Image), None for a checkpoint. The run's graph
  (`apply_main_model`) and the preload (`HordeLib.preload_model`, through `HordeCheckpointLoader.preload`)
  both read it, so a preloaded split-files model is the `UNET` entry `<model name>:unet` the run then hits.
  A preload under the checkpoint key would leave the run a miss that maps the multi-gigabyte file a second
  time.
- **Standalone VAE** (see below): `kind=VAE`, `identity=vae@<content-hash>`.
- **Split-files loaders** (ComfyUI's `CLIPLoader` and `VAELoader`, used by the split-files graphs such as
  Qwen and Z-Image): `kind=CLIP`, `identity=text_encoders/<file>:<clip type>:<device>`, and `kind=VAE`,
  `identity=vae/<file>`. The stock loaders build a new object, and so a new ModelPatcher, on every call, and
  ComfyUI tracks loaded models by patcher identity. On a process whose diffusion model is retained across
  jobs, so no unload runs between them, each job's fresh text encoder and VAE were uploaded beside the
  previous jobs' copies. Serving the resident copy keeps one patcher per file. A name that resolves to no
  file in its folder (`pixel_space`, the tiny autoencoders) goes straight to the stock loader. These entries
  keep the same lifetime as every other entry (see **Lifetime** below).

**Budget and eviction.** The budget is `HORDE_COMPONENT_CACHE_MB` megabytes, read once per process. A load
inserts its entry and the cache evicts the least-recently-used entries until the summed approximate RAM cost
fits the budget (the just-loaded entry is never evicted, so a single component larger than the budget still
loads). Each entry's cost is estimated from the checkpoint's component-identity sidecar (the UNet-ish
residual for the model slot, the text-encoder bytes for the CLIP slot, the VAE bytes for the VAE slot), or a
conservative per-kind constant when no sidecar is available; the estimate bounds intent, it is not a measured
resident-set delta. Evictions, hits, misses, and resident megabytes are recorded per job on the metrics
collector (`component_cache_*` fields on `JobPhaseMetrics`).

**Default (`0`) is the rollback lever.** With the budget unset or `0`, the cache holds one model's worth of
components, which is one entry per kind, where a whole checkpoint occupies every kind. An insert, and the
release before a cold load, evicts each entry of its own kind and any checkpoint entry. A checkpoint insert
evicts everything. A split-files model's diffusion model, text encoder and VAE are three entries of different kinds,
so they stay resident together the way a checkpoint's do inside its one entry. Larger residency still needs a
positive budget.

**Lifetime.** The size rule above is an entry's whole lifetime. An entry leaves the cache when an insert
evicts it for room, when a RAM unload clears the cache (`ComponentCache.evict_all`), or when the host evicts
it by identity. A retention denial is a device decision. A run that ends without `defer_vram_unload` frees
the card, and every entry, a checkpoint or a split-files text encoder and VAE alike, keeps its host-RAM copy,
so the model's next job on that process skips the disk read. The held-component report
(`HeldComponentSnapshot`, `approx_ram_mb`) lists every resident entry, so the host sees and prices what a
denial leaves in RAM. `release_component_device_weights()` is the device half for an idle process. It unpatches
to the offload device every entry whose components still claim loaded weight memory, keeps each entry and
returns how many it moved. ComfyUI's full unload already detaches every component it tracks, so after one the
call normally finds nothing.

**LoRA serving.** Every entry is shared with later jobs, including LoRA-bearing ones. The graph's LoRA
loader (`comfy.sd.load_lora_for_models`) clones the base ModelPatcher/CLIP before patching, but a clone
shares the underlying module and patch backup with the base, so a LoRA job's patches do reach the cached
weights while its clone is loaded. Sharing is safe anyway because ComfyUI restores lazily at the
component's next load: a patcher whose patch set differs from the one the module's weights currently hold
triggers a full unpatch before the load proceeds, so a component always reaches a job carrying that job's
own patches. Residency reporting exposes whether a resident entry currently carries another patcher's
weights (`HeldComponentSnapshot.mutated`), and `hordelib.api.restore_components` returns named entries to
their loaded state on demand (see `docs/plans/component-restore-contract.md`).

### Standalone-VAE path (content-addressed VAE sharing)

A VAE-only decode of a monolithic checkpoint (`output_vae` set, `output_model`/`output_clip` clear,
`file_type is None`) otherwise subset-loads the whole multi-gigabyte checkpoint and caches the VAE under
the *model* name, so two models that embed byte-identical VAE weights never share a cached VAE. When
horde_model_reference has written a component-identity sidecar beside the checkpoint (see below), the loader
instead loads the small pre-extracted standalone VAE and caches it under `vae@<content-hash>`, so those two
models resolve to one cache entry (a cross-model cache hit). The result tuple mirrors the subset path's
`(model, clip, vae, clipvision)` shape with only the VAE populated, and seamless tiling is applied exactly as
on the subset path. Any absence (no fresh sidecar, no extracted file) falls back to the unchanged subset
load; non-VAE-only requests are untouched.

The sidecar (and the extracted `vae/<...>.safetensors`) is written by `CompVisModelManager` after a
successful checkpoint download, and can be (re)built for every on-disk image checkpoint via
`CompVisModelManager.ensure_component_identity_sweep()` (idempotent; never run automatically at init, so a
child process pays no boot-time hashing cost). Extraction targets the same `vae/` folder ComfyUI searches
(`hordelib/execution/model_dirs.py`), so the loader finds the file with no extra wiring.

Set `HORDE_DISABLE_STANDALONE_VAE_PATH` truthy (`1`/`true`/`yes`/`on`) to disable the path entirely and
restore the prior subset-load behaviour for every VAE-only request.

### Weight page-in and CPU-side weight retention

The zero-copy loader leaves a checkpoint's weights as views over the memory-mapped file, so their bytes are
read from disk only when first touched, which is ComfyUI's `.to(device)` inside the model load: a page-fault
driven read at a fraction of the disk's rate, sitting inside the sampling window. `hordelib/execution/
weight_prefetch.py` moves that read off the critical path: after a cold checkpoint load
(`node_model_loader`) and again before the sampling lease is acquired (`sampling_lease`), a daemon thread
asks the OS to prefetch the module's CPU-resident weight ranges (`PrefetchVirtualMemory` on Windows,
`madvise(MADV_WILLNEED)` elsewhere) and then touches one byte per page so the pages join the process's
working set (a prefetch alone leaves them on the standby list, and the copy still soft-faults them in at a
fraction of memory speed). Kill switch: `HORDELIB_DISABLE_WEIGHT_PREFETCH=1`.

A split-files model's text encoder and VAE get the same prefetch when the `CLIPLoader` and `VAELoader` hijacks
serve them, from the cache or from disk. Their label is `<file name>:text_encoder` or `<file name>:vae`,
because those nodes are given only a file name. A preload of a split-files model also starts the prefetch
of its text encoder and VAE when they are already in the component cache, labelled with the horde model
name. The preload does not load a component that is not cached.

The prefetch thread holds its module through a weakref and touches one tensor at a time. Between tensors it
stops when the module has been collected or its stop flag is set. The loader passes the serving cache
entry's `ComponentCacheEntry.prefetch_stop`, and every cache eviction path sets it. An evicted component, and
the file mapping behind its weights, is therefore released as soon as its last holder drops it. A strong
reference would keep it, and its host commit, alive beside a replacement load until the read finished.

The matching unload path (`hordelib/execution/cpu_weight_retention.py`, hooked into `ModelPatcher.load` and
`ModelPatcher.unpatch_model`) records each CPU tensor before the load replaces it and points the parameter
back at that tensor at unload, so ComfyUI's device-to-host copy-back (over a second per UNet on every
eviction, and a private copy of the weights per process) becomes a no-op; the retained tensor is byte-identical
to what the copy would have produced. LoRA-patched keys (the patcher's own `backup`) are left to ComfyUI.
Kill switch: `HORDELIB_DISABLE_CPU_WEIGHT_RETENTION=1`.

Tensor-subclass weights (comfy_kitchen `QuantizedTensor`, as in fp8 scaled checkpoints) are kept another way.
ComfyUI's quantized ops (`comfy.ops._quantized_apply`) register a new `Parameter` on every move, and a `.data`
assignment on a wrapper moves only its outer metadata. The load records each CPU `Parameter` object in a table
on its owning module, keyed by parameter name, and the patched `_quantized_apply` notes the device `Parameter`
it makes from that origin. Inside `unpatch_model` and `partially_unload` to the CPU, a move of that device
`Parameter` back registers the origin `Parameter` on the module and the device-to-host copy is never made. A
weight a patch replaced on the device is not the noted one; ComfyUI restores it from the backup it took before
patching, which for a CPU-resident quantized weight is the origin `Parameter` itself, and the `set_attr_param`
patch registers that object as it is (ComfyUI's own `Parameter` wrap of a quantized tensor allocates a private
copy, the size of every LoRA-patched weight, kept for the life of the cached model). ComfyUI's partial
unload then pins the origin itself (a file-backed origin is refused by the `pin_memory` patch), and its unpin
before the next load or at the full unload releases that registration.

Two further ComfyUI paths would undo the sharing and are covered by the same modules. ComfyUI registers every
weight it leaves off the device as pinned host memory (`pin_memory`, on by default), and registering a
copy-on-write file mapping makes the kernel copy each page into private memory: measured on Linux, a
partially loaded SDXL UNet went from 0 to 4.9 GB anonymous memory in the one process, the size of the weight,
and stayed that way after the unload. The zero-copy loader tags each weight adopted from a mapping
(`is_file_backed`), and the `pin_memory` hijack declines those weights. Weights that are already private (a
dtype-cast copy, a patched weight) are pinned as before. A weight is tagged by state-dict key when a load
assigns it. ComfyUI's quantized layers take their weight out of the state dict and adopt it themselves, and
the split `CLIPLoader` and `VAELoader` run ComfyUI's stock load, so those weights are tagged by address
(`tag_file_backed_weights`) inside the mapping guard, which records where each mapping lies. The tag is kept
on the weight's storage as well as on the tensor, because a mixed-precision layer registers a new `Parameter`
over the same storage on every move. On Windows, an untagged 5 GB quantized text encoder left off the device
beside a resident diffusion model took 2.2 s for its first registration, which copied 4.2 GB of mapped
pages. Every later job spent 0.5 s registering and releasing it. `ModelPatcher.partially_unload` moves
modules back to the host one at a time with `Module.to` and then pins each moved weight. ComfyUI's plain op
classes (`comfy.ops.disable_weight_init` and its `manual_cast` and `fp8_ops` subclasses) inherit torch's
`Module._apply`, which would copy each weight into fresh private memory, so hordelib gives them an `_apply` that,
inside the unload's restore scope (`restoring_cpu_origins`), first points each unpatched device weight at its
retained origin when the move is to the CPU. Torch's move then finds the weight on the CPU and copies nothing,
and ComfyUI pins the origin itself (or the `pin_memory` patch refuses it when it is file-backed). A key the
patcher has backed up when the unload starts, a weight whose device tensor differs from its origin in shape or
dtype, and a module that is not a comfy op class are moved by torch's copy as before; `release_copied_back_weights`
runs after the partial unload, unpins each such unpatched copy and points the parameter back at its origin, so
the copy is freed and the next load again restores to the mapping. The cost is that an offloaded (low-VRAM)
weight that still lives in the mapping is streamed from pageable memory; on an 8 GB card running SDXL with the
UNet fully offloaded that measured about 20% slower sampling.

A job's text encoder leaves the device whole once its conditioning is computed. With a sampling lease set, the hook
on `CFGGuider.sample` (`sampling_lease`) unloads every text encoder on the sampling device before it waits for a stage
or sampling grant, unless a node of the running prompt that has not finished takes a `CLIP` input. That is read from
the prompt's graph and ComfyUI's per-node progress, so a pipeline that encodes again after sampling keeps its encoder.
The unload is ComfyUI's full unload (`free_memory` with every other model kept), which restores each weight to its CPU
origin and copies nothing. An encoder left on the device holds room through the grant wait, the room a stage grant
needs, and the diffusion load's `free_memory` then unloads it partially, pointing each moved weight back at its CPU
origin. The component cache keeps the encoder in host RAM, so the next job's encode uploads it
from there instead of finding it on the device. Beside a diffusion model kept from the previous job, the encoder is
streamed instead (see the `load_models_gpu` entry below).

## The monkeypatches

The ComfyUI internals below are patched at import time (`hordelib/execution/comfy_patches.py`),
all policy injections with no native hook:

- `load_models_gpu` and `ModelPatcher.load`: force full GPU loads (with VRAM-overflow and
  model-class guards) so sibling worker processes sharing a GPU behave predictably. When the
  overflow guard declines the full load, ComfyUI sizes a partial (low-VRAM) load instead, and the
  `ModelPatcher.load` hijack lets that stand for those patchers (`_partial_load_allowed`) rather
  than forcing the whole weight set into free VRAM the guard just found too small. Before that
  partial load, ComfyUI's `free_memory` still unloads residents to reach its request, which is the
  weights times 1.1 plus its inference floor and the reserve. For a text encoder that request would
  page out the diffusion model for the same job's sample, and the sample would then upload it
  again. The job's diffusion model is the component cache entry served to the running prompt's
  `HordeCheckpointLoader` (`_job_diffusion_model_patchers`), or a clone of it, so ComfyUI unloads a
  model left by another job in the usual way. For a text-encoder load beside the job's model,
  `_plan_text_encoder_eviction_cap` measures the room left once every other resident (a VAE, say) is
  unloaded, and compares it with the encode's floor. The floor is ComfyUI's inference floor without
  the reserve, or the encoder's memory estimate when the encoder declares a larger one. When the room
  covers the floor, `free_memory` is capped at that room and the diffusion model is added to its
  `keep_loaded`, so ComfyUI places what fits and streams the rest of the encoder through the forward.
  The encode does not have an OOM fallback. When the room is under the floor, the cap is the
  encoder's bytes still to load plus the floor, and the diffusion model may give up that much. The
  cap only lowers a request. It replaces the module function for the load, so it also covers the
  second `free_memory` call made by ComfyUI when free memory is still under the load's minimum. Each
  capped load logs one line starting `Text encoder load capped beside the job's diffusion model`,
  with the mode (`keep_diffusion` or `shortfall`), the protected model, ComfyUI's requests, the cap,
  the free memory, the room and the floor. Small
  support-model loads (VAEs) additionally have their caller-supplied working-memory estimate
  clamped *and* the free-memory target capped near their own weights for the duration of the
  load: ComfyUI otherwise frees the worst-case decode estimate (or, failing that, its ~1GB
  inference-reserve floor) up front, evicting a co-resident diffusion model (a multi-second
  PCIe round-trip each way, every job) to host a few hundred MB of autoencoder, when a genuine
  shortfall would only mean a tiled decode. Eviction remains possible when free VRAM cannot
  host even the support weights themselves. After every load, `_place_resident_model_modules` moves
  every module of a fully loaded model to its load device. ComfyUI moves modules only inside
  `ModelPatcher.load`. When the model's weights are already whole on the device, `partially_load`
  swaps the object patches and returns before `load`. A module built on the CPU for the job and
  installed with `ModelPatcher.add_object_patch` (the transparent-image attention sharing does this)
  would stay on the CPU. So would an original module that was out of the model while a patch stood in
  for it, once the next job without the patch puts it back. Either way the sample would fail on mixed
  devices. Partial loads, dynamic patchers and CPU load devices are left to ComfyUI.
- `ModelPatcher.unpatch_model`: restore the recorded CPU tensors instead of copying weights back from the
  device (see the section above). An unpatch inside `torch.inference_mode` (a failed mid-sample load
  detaching the patcher) first clones, under that mode, each backed-up normal tensor subclass that is not a
  recorded CPU origin, because ComfyUI's `set_attr_param` cannot wrap a normal tensor subclass such as an
  fp8 `QuantizedTensor` in a `Parameter` there, and that failure would replace the error that caused the
  unpatch. A plain tensor wraps there sharing its storage and a recorded origin is registered without a
  wrap, so neither is cloned: a clone is the weight's size in private memory, and cloning every patched key
  of a quantized checkpoint would cost the checkpoint again on the host that just refused the load.
- `ModelPatcher.partially_unload` and `comfy.model_management.pin_memory`: restore CPU origins in place of the
  copies a partial unload would make, release the copies it still makes, and never pin a weight still backed by
  its checkpoint mapping (see the section above).
- `_apply` on each class of `comfy.ops.disable_weight_init` and `comfy.ops._quantized_apply`: inside an unload's
  restore scope, a move to the CPU ends each unpatched weight on its retained CPU origin without a copy (see the
  section above). The mixed-precision op classes keep their own `_apply`, which calls `_quantized_apply`.
- `comfy.utils.set_attr_param`: register a quantized backup that is the recorded CPU origin as that `Parameter`
  object, since ComfyUI's wrap of a quantized tensor copies it (see the section above).
- `text_encoder_initial_device`: load text encoders on CPU first.
- `unet_inital_load_device`: build the diffusion model on the CPU when loading a checkpoint from disk
  with a registered sampling lease. `HordeCheckpointLoader` wraps `load_checkpoint_guess_config` in
  `comfy_patches.leased_checkpoint_construction`. ComfyUI can build the model on the GPU when reported
  free VRAM exceeds free system RAM. That reading does not account for sibling processes.
  The host budgets system RAM for the initial load and grants GPU memory for sampling. Loading on the CPU
  defers the transfer until the grant. Without a lease, the loader uses ComfyUI's choice of device.
  The patch does not affect the split diffusion loader.
- `CLIPLoader.load_clip` and `VAELoader.load_vae`: serve the split-files loaders through the component
  cache (see Checkpoint RAM cache above).
- `comfy.lora.calculate_weight`: repair malformed "diff" patch tuples.
- `IsChangedCache.get`: prompt-change logging.
- `comfy.samplers.ksampler`: bound the adaptive sampler and apply per-run solver options (below).

ComfyUI's native `force_full_load=` parameter cannot replace the first two: comfy's
internal call sites would never pass horde's policy. Each patch stores its original,
supports temporary-state swaps, and is guarded by `assert_force_load_class_names_exist`
plus the signature pins in `tests/test_comfy_contract_drift.py`.

### spandrel DAT attention masks

One patch targets spandrel, the library ComfyUI's upscale nodes run their models through
(`hordelib/execution/dat_mask_patch.py`, applied in `do_comfy_import()` once spandrel is imported). A DAT
shifted-window block holds registered attention masks for the one size the model was built for. For any
other input size stock spandrel builds two `(windows, tokens, tokens)` masks from CPU tensors on every
forward pass and copies them to the device, so a tiled upscale pays that construction in every shifted
block of every tile: 18 masks of 256 MB each for one 512x512 tile of a 4x DAT2 model, about two thirds of
the upscale's wall time. The patch replaces `Adaptive_Spatial_Attention.calculate_mask` with a method that
builds the same masks on the block's own device.

- The output is bit-identical. A call for the model's native size (the constructor filling the registered
  buffers) is passed to spandrel's method, and no other architecture is touched.
- Nothing is kept between forward passes, so the patch holds no memory after an upscale and has nothing to
  release when the model is unloaded. Both masks of a block are on the device at once, where stock spandrel
  copies them over one at a time, which adds one mask (256 MB for a 512x512 tile) to the upscale's peak VRAM.
- The patch is installed only when the installed spandrel has the expected class, method and signature, and
  a small real block built at install time registers its native masks through the method, calls it once for
  a forward pass at another size, and returns masks the replacement reproduces exactly. Otherwise spandrel
  is left untouched and one warning is logged. The upscale is then slow but correct.

It keeps its own original and is not in the `comfy_patches` registry, so the temporary-state helpers do not
toggle it. `remove_dat_mask_patch()` restores spandrel's method. `tests/test_dat_mask_patch.py` covers the
bit-identity, the call counts and each decline path on a randomly initialised model on the CPU.

### bfloat16 DAT upscales

ComfyUI's `ImageUpscaleWithModel` calls every upscale model in float32 and never reads the precision support
the model's spandrel descriptor declares. The replacement table (`HORDE_NODE_REPLACEMENTS`) substitutes
`HordeImageUpscaleWithModel` (`hordelib/nodes/node_image_upscale_with_model.py`), which runs a DAT model and
its input tiles in bfloat16 and is otherwise the stock node step for step: the model load, tile 512 and
overlap 32, blending on the intermediate device, the out-of-memory retry that halves the tile down to 128,
progress reporting, and the clamp and layout of the float32 image it returns.

- The rule is `select_upscale_dtype` in `hordelib/execution/upscale_dtype.py`: bfloat16 if and only if the
  descriptor's architecture id is in `BFLOAT16_APPROVED_ARCHITECTURE_IDS` and the descriptor declares
  `supports_bfloat16`. The architecture is read from the descriptor, never from the file name. Every other
  architecture gets the stock float32 call and its output is bit-identical to the stock node's.
- DAT is approved because spandrel declares it stable in bfloat16 (and not in float16), and a visual
  comparison of float32 and bfloat16 outputs across content types (faces, flat-shaded line art, fine
  texture, dark low-contrast scenes, hard edges and lettering, a non-square frame) found no perceptible
  difference. The 8-bit outputs differ at 48 to 52 dB PSNR, below the error of a lossy upload encode.
  spandrel's flag says the arithmetic is stable and says nothing about the picture, so another architecture
  joins the set only after the same comparison.
- It halves the upscale: about 0.5 of the float32 tiling time and 0.5 of its peak allocated VRAM. The node's
  `memory_required` estimate follows, through the element-size term of ComfyUI's formula.
- Each tile is cast to bfloat16 on its way into the model and to float32 on its way out, so the tiler blends
  float32 tiles and the node's output dtype is unchanged.
- The model is cast in place after it is loaded, and only when its dtype differs from the one the run needs,
  so a model that arrives in either dtype runs in the right one. The cast back is lossy: a model that ran in
  bfloat16 and is then run in float32 keeps weights rounded to bfloat16 precision until it is reloaded from
  disk.

Kill switch: `HORDELIB_DISABLE_UPSCALE_BFLOAT16=1` runs every upscale in float32. It is read at each upscale.
`tests/test_upscale_dtype.py` covers the rule, the switch, both cast directions and the float32 identity on
randomly initialised DAT and ESRGAN models on the CPU.

### Per-run free-VRAM clamp

ComfyUI sizes every free by the shortfall it computes from `get_free_memory`, which reads the CUDA
driver's process-local view. Under WDDM that view reports memory sibling processes hold as free, so the
shortfall comes out too small and the load overcommits the card. A caller that measures free VRAM at the
device level (the worker parent, which holds the NVML figure) passes it as `device_free_truth_mb` on
`run_pipeline`/`basic_inference`/`generate`, and on the disaggregated `sample_stage` and `decode_stage`
(ComfyUI sizes each VAE decode pass by the free VRAM it reads, so an unclamped batch decode on the image
lane allocates its whole activation set at once); for the duration of that run
`comfy_patches.free_memory_view_clamped` interposes `get_free_memory` so the reported free total is the
lower of ComfyUI's own answer and a ceiling of what the process can obtain without evicting anything: the
supplied figure, less this process's allocator growth since the run started, plus the memory free inside
torch's own reserved pool. Own growth and the reclaimable pool are both honest under WDDM; sibling growth
is bounded by the caller's dispatch admission. The reclaimable term is not optional: ComfyUI's own total
is defined the same way (device free plus `reserved - active`), and after sampling that cache is often
gigabytes, so a ceiling without it would invent a shortfall at the decode-time VAE load and evict the
resident diffusion model mid-job.
The swap is a plain local capture/restore (like the support-model free cap above), so it is invisible to
the monkeypatch registry and cannot double-restore against it. With no figure supplied, or on a non-CUDA
device, nothing is interposed.

When a grant for sampling or model upload includes a newer host reading, the sampling lease hook
rebases the clamp (`comfy_patches.rebase_free_memory_view_clamp`). The clamp measures growth from the
allocator's reservation at the time of the reading. The process records a reservation checkpoint on
the active clamp at the start of the run. It also records checkpoints before and after each call to
`load_models_gpu` and before and after the text encoder release that precedes the lease wait
(`comfy_patches.record_reservation_checkpoint`, `comfy_patches.own_release_span`).
If the lease reports the measurement time (`sampling_lease.ClearanceFigureTimeLease`), the clamp uses
the latest checkpoint at or before that time. If the host issues a grant before the encoder release,
the reading still counts the encoder memory as used. When the process applies that grant after the
release, the clamp adds the freed memory back so the staged upload is sized on the room the card has.
Within the clock's resolution of a checkpoint, the measurement could fall on either side of it.
The clamp uses the lower of the two reservations to avoid overstating free VRAM. For a reading
timestamped during the encoder release, the clamp uses the reservation after the release. The host
records the timestamp after reading free memory, so the reading may already include the freed memory.
Counting it twice could raise the ceiling above the card's capacity. That choice leaves the freed
memory out of the view when the reading did not include it, and a model that fits is then loaded
partially. To avoid sizing a load on such a reading, the hook checks the standing figure's
measurement time before it takes the first permit after a release
(`sampling_lease.ClearanceFigurePeekLease`, `sampling_lease._await_figure_after_release`). While that
time lies inside the release, widened by the clock's resolution on both sides, the hook waits for
the host's next figure, for at most `_FIGURE_AFTER_RELEASE_WAIT_SECONDS`. The check and the acquire
are separate reads, so a figure the host writes between them is taken as it is. If the lease does not report
measurement times or the reading lacks a timestamp, the clamp uses the reservation at rebase time.

A figure measured inside one of the process's own loads is ignored and the clamp in force is kept. A host
reading taken mid-upload already excludes the part of the load that had landed, and the only checkpoint
the lookup can date it by is the one before the load, so the rebase would subtract that part again and the
next load would unload the weights the upload had just placed. The spans come from the checkpoints the
load hijack takes either side of each load, and a figure within the clock's resolution of a span's edge
counts as inside. A figure measured after the load ends is used as described above, so a sibling's release
after the load is still credited.
The clamp kept in that case can date from the start of the job, when another lane still held the card. If
the grant arrives while the text encoder is uploading, a model that fits would be loaded partially on that
older view. The wait before the first permit after a release therefore also covers a standing figure that the
rebase would ignore (`comfy_patches.rebase_would_ignore_figure`), within the same bound.

A figure measured inside a node that streamed weights is ignored the same way. A streamed component (a text
encoder beside a kept diffusion model, or a partially loaded diffusion model) grows the allocator by its cast
buffers during the node, and the buffer release in the `get_output_data` wrapper returns them to the driver at
the node's end. Checkpoints do not date that growth, so a figure measured during the node counts the buffers as
used after they are freed. For a job with a kept diffusion model, a grant written during the streamed encode
would size the sample-time load short by the buffers, several hundred MB for the Krea2 encoder, on every job.
After the release the wrapper records the node's span on the clamp and takes a checkpoint
(`comfy_patches._record_streamed_node_span`). The clamp in force at the sample is then the run's own figure,
less the process's growth since, and the sample-time load sizes the kept model to the room on the card. The
wrapper also logs one line per streamed node, starting `Streamed node allocator high-water`, with the
allocator's growth from the node's start to just before the release, and the clamp's free figure at the start.

The size of that load follows from two sizing rules. The force-full overflow check passes
when the bytes still to load plus the grant's activation reserve fit in 95% of the free figure, and the model is
then loaded whole. Otherwise ComfyUI sizes a partial load that leaves its minimum free. The minimum is the
activation reserve plus ComfyUI's reserve (`--reserve-vram`). The staged upload and `prepare_sampling` each run
the check, so a partial staged upload followed by a forced load of the rest can still end with the model whole.

### Retention grants, and reporting when the device did not honour one

A host that knows the next job reuses the model passes `defer_vram_unload=True`, which suppresses the
bridge's own end-of-run eviction so the weights survive the job boundary and the next job skips the
host-to-device upload. The grant is a *prediction*, not a guarantee: ComfyUI satisfies an allocation by
freeing memory on the device, and the `load_models_gpu` patch above falls back to an unbounded
requirement, so a single load inside the run can unload every other model on the card, including the
checkpoint the grant covers. Nothing outside the process can see that happen, and a host that keeps
believing its own prediction charges VRAM to weights the card does not hold and routes later jobs to a
process that has to reload them anyway.

So the bridge reports it. At the end of a run that was granted the deferral,
`comfy_horde.device_holds_no_loaded_model()` reads `current_loaded_models` for the inference device; an
empty device means the grant kept nothing. The verdict rides `OutputArtifact.metadata` under
`RETAINED_WEIGHTS_EVICTED_METADATA_KEY` (the same channel the sampler-truncation record uses, and for the
same reason: it is a property of the whole run) and lands on `ResultingImageReturn.retained_weights_evicted`
and `SampleStageResult.retained_weights_evicted`, so the monolithic and disaggregated paths disclose it
identically. It is always `False` for a run that asked for no deferral, whose own evictor empties the
device by design. An entry whose device cannot be read counts as being on this one, so an unrecognised
ComfyUI build reports no eviction rather than a false one.

### A full unload reports what it actually freed

`unload_all_models_vram()` (and `ExecutionBackend.free_vram()` through it) returns a `VramUnloadResult`
rather than `None`. The free is a request: ComfyUI walks `current_loaded_models` and drops what it can,
skipping any entry a live reference still pins, and it tells the caller nothing about what it skipped. A
host that reports the weights moved to host RAM on the strength of having asked then carries gigabytes the
card is holding but its ledger is not, and every later admission decision is made against room that does not
exist.

The result carries `freed_mb` (the gain between the device-free readings taken either side of the free, a
floor rather than an exact figure since the reading is process-local), `remaining_loaded_models`,
`remaining_loaded_weights_mb` (`None` when the figure cannot be read, which a caller must not treat as zero),
and `dead_model_refs_dropped`. Its `complete` property is the verdict: nothing still listed, or nothing above
`_UNLOAD_REMAINDER_FLOOR_MB` still resident.

Dead references are dropped here. A `LoadedModel` whose patcher weakref has been collected raises on every
accessor (`'NoneType' object has no attribute 'model_size'`), pins nothing, and can never be unloaded, so
leaving it in the list would keep the loaded count non-zero forever and make every later unload read as
incomplete. Removing it is the same thing ComfyUI's own `cleanup_models` does for its dead references. The
existing log lines (`comfy.models_after_unload`, the free-RAM traces) are unchanged; the result is additive.

## The bounded adaptive sampler

`dpm_adaptive` is the one sampler whose iteration count is chosen by the solver rather than by
the schedule: `DPMSolver.dpm_solver_adaptive` is a `while` loop under a PID step-size
controller, and the nominal steps only set the sigma range it integrates over. On some model
and payload combinations the controller never reaches its tolerance and the loop does not
terminate, while the sample is already essentially converged.

`hordelib/execution/adaptive_sampler_bound.py` bounds it at
`ADAPTIVE_ITERATION_BUDGET_MULTIPLIER` (1.25) times the nominal step count and delivers the
best-effort sample. Iterations past the schedule are tolerance polish with approximately no
marginal quality, so a looser bound pays multiples of the advertised GPU cost for nothing.
The multiplier is derived from the SDK policy, and `hordelib.api` exports
`SAMPLER_EXECUTION_CONTRACT_VERSION` for bridges to place directly in their worker check-in. The
contract version is fixed deliberately rather than following the SDK's latest version automatically:
a dependency update must never claim backend behavior that hordelib has not implemented and tested.

The seam is `comfy.samplers.ksampler` rather than `sample_dpm_adaptive`, because the factory is
where the sampler function is built as a closure over the full `sigmas` tensor; the replacement
reads `len(sigmas) - 1` from its own arguments, so no state has to be threaded through globals
or context. Below the bound nothing is reimplemented: the replacement constructs the stock
`DPMSolver`, runs the stock `dpm_solver_adaptive`, and only chains a check onto the solver's
info callback, which unwinds the loop with the working `x` at the bound.

A truncated run is recorded as a `SamplerTruncation` (sampler, nominal steps, iterations, the
multiplier, `capped`). The record is scoped to one backend `run_pipeline` call, rides
`OutputArtifact.metadata`, and lands on `ResultingImageReturn.sampler_truncation` for the
consumer to disclose. `faults` is a fixed enum schema and cannot express the counts, which is
why the record has its own typed field. The disaggregated `sample_stage` carries it across the
lane split the same way: it returns a `SampleStageResult` (the LATENT plus the record read off
the stage run's artifact), because the sample and the decode that produces the image run in
different processes and a bare `bytes` return would drop the record at the split.

## Solver options

The stock `KSampler` node exposes the sampler name and the schedule, and nothing else. The
tuning arguments the sampler functions themselves take (`eta`, `s_noise`, `s_churn` with its
`s_tmin`/`s_tmax` sigma window, `solver_type`, and the multistep `order`/`max_order`) have no
graph inputs, so they can only be reached where the sampler object is built. That is the same
`comfy.samplers.ksampler(name, extra_options)` call upstream's dedicated per-sampler nodes make;
`SamplerCustom` only runs a `SAMPLER` it is handed.

`hordelib/pipeline/payload.py` maps the payload's `sampler_*` fields onto the upstream argument
names, `hordelib/execution/sampler_options.py` holds them for the duration of one run, and the
`ksampler` hijack merges them into the options the factory receives. A sampler is only handed
arguments its own function signature declares, because an unaccepted keyword raises `TypeError`
from inside graph execution rather than at the call site. `option_bounds` is the one place
per-sampler ranges are consulted; the values a sampler cannot use are held inside its range
instead of dropped, so the request keeps the control it asked for. Every field defaults to
unset, and an unset run builds samplers exactly as before.

## Sigma schedules with no name

`comfy.samplers.calculate_sigmas` resolves a schedule name through `SCHEDULER_HANDLERS`, which holds
the schedules computable from the model's sigma range. Align Your Steps and GITS are not in it: both
are measured tables rather than functions, and upstream exposes each as a node emitting SIGMAS, which
only the custom-sampler graph shape consumes. The graphs here name their schedule on a `KSampler` or
`BasicScheduler` input instead.

They are therefore carried beside the graph. `hordelib/execution/sigma_schedules.py` holds the
requested schedule for one run, `comfy.samplers.calculate_sigmas` is patched to supply it, and the
graph's own scheduler input carries `SIGMA_GENERATOR_GRAPH_SCHEDULE` because an input outside the
node's declared list fails prompt validation for the whole graph. The patched function is the seam
because both graph shapes reach it: `KSampler` calls it as a module global, `BasicScheduler` as a
module attribute. The tables and the interpolation are imported from the pinned `comfy_extras`
modules rather than copied, so a schedule computed here is the one its node would have produced.

Align Your Steps noise levels were measured per model family, so the request carries the family
resolved from the model's baseline (`ALIGN_YOUR_STEPS_MODEL_TYPES`). A baseline with no published
levels is refused rather than served another family's schedule. GITS tables are keyed by coefficient
and hold for any model, so it needs no family.

## Flow-model shift

Flow-matching models take a timestep shift that moves where the sampler spends its steps. The qwen
graph already carries `ModelSamplingAuraFlow`, so the payload's `flow_shift` sets that node's input;
flux graphs get a `ModelSamplingFlux` inserted between the model (or the last LoRA) and the sampling
nodes, with `base_shift` and `max_shift` set equal so the node's area interpolation is constant and
the requested value is the shift the model runs with. Unset leaves every graph exactly as it was.

## Seamless tiling

A tiling request is served in one of two ways, chosen by the model's baseline
(`BaselineProfile.native_seamless_tiling`, read through `uses_native_seamless_tiling`).

- **Convolutional baselines** (Stable Diffusion 1.x, 2.x and XL): `HordeCheckpointLoader` switches the
  padding mode of every `Conv2d` in the UNet and the VAE to circular, and resets it on the next load
  without tiling.
- **Transformer baselines** (Flux, Qwen-Image, Krea 2, MOSS-Image, Z-Image): a transformer does not have
  convolutions whose padding could wrap, so the loader's tiling leaves seams in its output. The
  `apply_seamless_tiling` patch step turns the loader's tiling off and inserts ComfyUI's nodes.
  `SeamlessTiling` goes between the model (after the LoRA chain and the shift node) and the sampling
  nodes, and wraps the model's attention around both image edges. `SeamlessTilingVAE` goes between the
  VAE's source and every input reading it, and pads each encode and decode from the opposite edge
  before cropping the result. Both nodes act on clones, so a cached component is left as loaded and
  does not need a reset afterwards.

A baseline joins the second group only when ComfyUI's `SeamlessTiling` node supports its model class.
Anima shares the Qwen graph and is not supported there, so it keeps the loader's tiling.

## Removed ComfyUI arguments

ComfyUI's argument parser exits the process on an undefined flag, so an argument removed from
ComfyUI must not reach the parser. `--directml` is such a flag. `do_comfy_import` removes it from
`sys.argv` and from `extra_comfyui_args` (`strip_directml_arguments`), and `device_pin_env` does not
return an argument for `AcceleratorKind.directml`. Each logs a deprecation warning stating that the
request is ignored and that the process uses the device selected by torch.

## Custom nodes: classic and V3

The existing horde nodes (`hordelib/nodes/`) are classic-API (`NODE_CLASS_MAPPINGS` +
`INPUT_TYPES`), which remains a first-class path in the pinned ComfyUI; they are not being
migrated. **New nodes are written against the typed V3 API** (`comfy_api.latest`
`ComfyExtension`/`comfy_entrypoint`, typed sockets including `Audio`, `Video`, `SVG`,
`Voxel`), which is the intended path for new modalities. `node_v3_canary.py` is the living
proof: it registers headless, executes, and returns BytesIO ui entries through the same
collection path, verified by the drift tests. See `docs/modality-readiness.md` for the
end-to-end modality recipe.

## Drift protection summary

`tests/test_comfy_contract_drift.py` runs a real CPU-only execution round trip (no GPU, no
models) against the pinned ComfyUI and pins: the `validate_prompt` 4-tuple, the returned
run's result attributes, the event label set (and that every emitted event parses typed), the
error payload shape, the headless server surface, the progress-hook and registry
lifecycles, the monkeypatched signatures, the folder_paths surface, the V3 canary, and the
executor cache attributes the end-of-run release clears (with a run whose intermediate output must
be freed with the cyclic collector disabled).
`tests/test_node_schema_freshness.py` separately pins the node input schemas pipelines bind
against. A ComfyUI version bump that breaks any bridge assumption fails there first, by
name, instead of deep inside a GPU run.
