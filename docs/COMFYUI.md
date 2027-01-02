# Photos from your own ComfyUI

Optional. Without it, photos come from Kie.ai. By default (`COMFYUI_PRIMARY=false`), [ComfyUI](https://github.com/comfyanonymous/ComfyUI) on your own computer acts as a free fallback when GPT Image 2.6 gives a soft refusal or Kie.ai is unavailable. With opt-in **Use local ComfyUI first** (`COMFYUI_PRIMARY=true`), ComfyUI runs first and Kie.ai is only asked when ComfyUI does not deliver. Local renders cost nothing.

## What you need

- ComfyUI, running on the same computer as the character. If the character runs on a server, ComfyUI on your PC cannot be reached from there without further steps.
- A workflow that makes a picture from text and already works in ComfyUI.
- A LoRA trained on your character, for the same model as the workflow. **Without one, every photo can show a different face:** ComfyUI does not get the pictures under Appearance. For training your own photorealistic character LoRA, see the [training-photoreal-character-lora](https://github.com/Protoxid/training-photoreal-character-lora) skill.

## Set it up

In Studio, open **Settings** and go to **Local extras**:

| Field | What to enter |
| --- | --- |
| Local ComfyUI URL | Usually `http://127.0.0.1:8188`. While this is empty, ComfyUI is off. The desktop app may use another port; its settings show which |
| Local ComfyUI workflow | The name of a workflow saved in ComfyUI, or the path to a JSON file |
| Local ComfyUI LoRA | The file name as ComfyUI shows it, or the whole path. Empty keeps the one in the workflow |
| Local ComfyUI LoRA strength | Empty keeps the one in the workflow |
| Local ComfyUI trigger words | The words the LoRA was trained with. Empty takes the ones the workflow's prompt starts with |
| Local ComfyUI body anchor | Optional short proportion description added to selfies and body shots for local LoRA consistency. Empty by default; omitted on POV and hands/feet shots, and skipped only when buried under bedding |
| Local ComfyUI timeout (seconds) | `COMFYUI_TIMEOUT` (default `180`). How long to wait for a local render before falling back |

Press **Test ComfyUI**. It checks the address, the workflow, its files and the LoRA, and makes no picture. Then save, and restart the character.

## Which workflows work

The app replaces the prompt, the picture's size and the seed, and leaves everything else as it is.

- The sampler's positive input has to come from a **CLIP Text Encode** node. If the app cannot find that box, it does not use the workflow, because ComfyUI would draw the old prompt.
- It has to end in a **Save Image** node.
- The size is set in **Empty Latent Image** and **EmptySD3LatentImage** (or in **ResolutionSelector** when wired to the latent node). With another node, the size in the workflow stays.
- Linked seeds from **Seed (rgthree)** or **RandomNoise** are updated at the provider node (up to `2**50` for `Seed (rgthree)`) without breaking the link.
- Stale **PreviewBridge** temp image inputs are cleared automatically before submission.
- **Power Lora Loader (rgthree)** is supported: helper LoRAs (`turbo`, `lightning`, `detail`, `4step`, etc.) stay untouched while the character LoRA slot is updated for selfies/body shots and turned off for POV or extremity-only close-ups.
- Distinct negative **CLIP Text Encode** nodes are reinforced automatically with deduplicated plastic-skin, watermark/text, solo-subject, and (on headless body close-ups) anti-symmetry terms; shared positive/negative nodes and `ConditioningZeroOut` graphs are never modified.
- Non-mirror selfies sanitize handheld, phone, and screen-light phrasing and add matte-skin and no-phone negatives automatically. Mirror selfies add double-phone negatives automatically (`two phones`, `multiple phones`, etc.).
- Custom nodes and subgraphs often lose their settings in a workflow that was saved the normal way. Save it with **Export (API)** and enter the path to that file.
- With several LoRAs, the ones with names like `turbo`, `lightning` or `detail` count as helpers and stay as they are. The others count as the character's.

## Fallback order

- **Everyday / SFW photos (`COMFYUI_PRIMARY=false`, recommended default):**
  1. GPT Image 2.6 (via Kie.ai) runs first.
  2. On a soft refusal or Kie unavailability (missing `KIE_API_KEY`, HTTP `402` out of credits, `401`/`429`/`5xx`, network error or timeout, or reference upload failure), Unscriptle tries local ComfyUI when `COMFYUI_URL` and `COMFYUI_WORKFLOW` are configured.
  3. If ComfyUI is offline or fails after a soft refusal, Unscriptle tries a face-only GPT Image retry.
  4. If that still soft-refuses, Unscriptle falls back to Seedream 5.5.
  - **Hard safety refusals never fall back.**
- **Opt-in `COMFYUI_PRIMARY=true`:** local ComfyUI runs first, then falls back to Kie.ai if ComfyUI does not deliver.
- **Fanvue creator shoots:** ComfyUI-first coherent 1 to 3 photo sets when reachable (never calling Kie), or single-photo fallback from `persona/pictures/fanvue_queue/` when offline. See [docs/FANVUE.md](FANVUE.md).

## When a photo still comes from elsewhere

The character moves on to the next service when ComfyUI is closed, reports an error or takes longer than the time limit (180 seconds). The reason is in the character's log, on lines that start with `[ComfyUI]`.
