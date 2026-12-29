# Photos from your own ComfyUI

Optional. Without it, photos come from Kie.ai. With it, [ComfyUI](https://github.com/comfyanonymous/ComfyUI) on your own computer makes a photo when GPT Image refuses one, before Seedream is tried. With **Use local ComfyUI first** it makes every photo, and Kie.ai is only asked when ComfyUI does not deliver. These photos cost nothing.

## What you need

- ComfyUI, running on the same computer as the character. If the character runs on a server, ComfyUI on your PC cannot be reached from there without further steps.
- A workflow that makes a picture from text and already works in ComfyUI.
- A LoRA trained on your character, for the same model as the workflow. **Without one, every photo can show a different face:** ComfyUI does not get the pictures under Appearance.

## Set it up

In Studio, open **Settings** and go to **Local extras**:

| Field | What to enter |
| --- | --- |
| Local ComfyUI URL | Usually `http://127.0.0.1:8188`. While this is empty, ComfyUI is off. The desktop app may use another port; its settings show which |
| Local ComfyUI workflow | The name of a workflow saved in ComfyUI, or the path to a JSON file |
| Local ComfyUI LoRA | The file name as ComfyUI shows it, or the whole path. Empty keeps the one in the workflow |
| Local ComfyUI LoRA strength | Empty keeps the one in the workflow |
| Local ComfyUI trigger words | The words the LoRA was trained with. Empty takes the ones the workflow's prompt starts with |

Press **Test ComfyUI**. It checks the address, the workflow, its files and the LoRA, and makes no picture. Then save, and restart the character.

## Which workflows work

The app replaces the prompt, the picture's size and the seed, and leaves everything else as it is.

- The sampler's positive input has to come from a **CLIP Text Encode** node. If the app cannot find that box, it does not use the workflow, because ComfyUI would draw the old prompt.
- It has to end in a **Save Image** node.
- The size is set in **Empty Latent Image** and **EmptySD3LatentImage**. With another node, the size in the workflow stays.
- Custom nodes and subgraphs often lose their settings in a workflow that was saved the normal way. Save it with **Export (API)** and enter the path to that file.
- With several LoRAs, the ones with names like `turbo`, `lightning` or `detail` count as helpers and stay as they are. The others count as the character's.

## When a photo still comes from elsewhere

The character moves on to the next service when ComfyUI is closed, reports an error or takes longer than the time limit (180 seconds). The reason is in the character's log, on lines that start with `[ComfyUI]`.
