"""
ComfyUI Custom Node: Save Image (Exact Name)
============================================

Saves generated images as PNG files using the exact `filename_prefix` without
ComfyUI's default `_00001_` counter suffix. Supports dynamic `%Node.widget%`
token substitution and automatically strips file extensions from resolved
widget values (such as `.jpg` or `.png` from a Load Image node).

How to Set the Filename (`filename_prefix`)
-------------------------------------------
1. Add the **Save Image (Exact Name)** node (found under the `image` category)
   and connect your `IMAGE` output to its `images` input.
2. In the `filename_prefix` field, enter your desired filename pattern.
3. To insert a value from another node, use the token syntax:
       %<Node Class Name or Node ID>.<widget_name>%
   - Node matching ignores spaces and letter case (e.g., `%Load Image.image%`
     and `%LoadImage.image%` both match a `LoadImage` node, and `%4.image%`
     matches node ID `4`).
   - Any file extension on the resolved value is automatically stripped.
   - Subfolders can be included with `/` (e.g., `upscaled/%Load Image.image%`).

Expected Saved Filenames
------------------------
Given input file:
    my_image.jpg

Pattern (`filename_prefix`):
    desired_prefix_here %Load Image.image% desired_suffix_here
Saved as:
    desired_prefix_here my_image desired_suffix_here.png

Example (`filename_prefix`):
    %Load Image.image% kandinsky_image_sr x4
Saved as:
    my_image kandinsky_image_sr x4.png

Batch & Overwrite Behavior
--------------------------
- Single image: Saved directly as `<resolved_name>.png`. Saving with the same
  name again will overwrite the existing file.
- Batch of multiple images: Appends `_1`, `_2`, ... before `.png`
  (e.g., `my_image kandinsky_image_sr x4_1.png`).
- Unresolved tokens (if the node or widget is not found) are kept verbatim.
"""

import os
import re
import numpy as np
from PIL import Image
import folder_paths


class SaveImageExact:
    """ComfyUI output node that saves PNG images with exact resolved filenames."""

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"

    @classmethod
    def INPUT_TYPES(s):
        """Define required node inputs and hidden ComfyUI prompt metadata."""
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
            },
            "hidden": {
                "prompt": "PROMPT",
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def _resolve_tokens(self, text, prompt):
        """Resolve `%<Node>.<widget>%` tokens against the workflow prompt graph.

        Args:
            text (str): Raw `filename_prefix` string containing zero or more
                `%<target>.<widget>%` tokens.
            prompt (dict | None): Hidden ComfyUI workflow prompt dictionary
                mapping node IDs to their `class_type` and `inputs`.

        Returns:
            str: String with matched tokens replaced by the referenced widget's
            value (with any file extension stripped). Unmatched tokens remain
            unchanged.
        """
        if not prompt:
            return text

        def repl(match):
            target, widget = match.group(1).strip(), match.group(2).strip()
            norm_target = target.replace(" ", "").lower()
            for node_id, node in prompt.items():
                class_type = node.get("class_type", "").replace(" ", "").lower()
                if node_id == target or class_type == norm_target:
                    val = node.get("inputs", {}).get(widget)
                    if val is not None:
                        return os.path.splitext(str(val))[0]
            return match.group(0)

        return re.sub(r"%([^.%]+)\.([^%]+)%", repl, text)

    def save_images(self, images, filename_prefix="ComfyUI", prompt=None):
        """Save a batch of image tensors to ComfyUI's output directory as PNGs.

        Args:
            images (torch.Tensor): Batch of images in `[B, H, W, C]` format
                with float values in `[0.0, 1.0]`.
            filename_prefix (str): Desired output filename (or relative
                subfolder/filename) supporting `%<Node>.<widget>%` tokens.
            prompt (dict | None): Hidden workflow prompt passed by ComfyUI.

        Returns:
            dict: UI payload listing saved filenames, subfolders, and types for
            ComfyUI's preview and Media Assets panel.
        """
        resolved = self._resolve_tokens(filename_prefix, prompt)
        full_output_folder, filename, _, subfolder, _ = folder_paths.get_save_image_path(
            resolved, self.output_dir, images[0].shape[1], images[0].shape[0]
        )
        results = []
        for idx, image in enumerate(images):
            i = 255.0 * image.cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
            suffix = f"_{idx+1}" if len(images) > 1 else ""
            file = f"{filename}{suffix}.png"
            img.save(os.path.join(full_output_folder, file), compress_level=4)
            results.append({"filename": file, "subfolder": subfolder, "type": self.type})
        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS = {"SaveImageExact": SaveImageExact}
NODE_DISPLAY_NAME_MAPPINGS = {"SaveImageExact": "Save Image (Exact Name)"}