"""
Patch for torchaudio melscale_fbanks meta-tensor crash.

PROBLEM:
  When IndicF5 is loaded via AutoModel.from_pretrained(), transformers wraps
  __init__ in accelerate's init_empty_weights() context manager.  Inside that
  context ALL tensors are "meta" tensors (shape/dtype only, no data).
  torchaudio's MelScale.__init__ calls melscale_fbanks(), which does:

      if (fb.max(dim=0).values == 0.0).any():

  .any() internally calls .item(), which raises:
      RuntimeError: Tensor.item() cannot be called on meta tensors

PATCH:
  Wrap the check in try/except RuntimeError so it is silently skipped when
  running in a meta-device context.  The check is only a warning — skipping it
  has no effect on output quality.

HOW TO APPLY:
  python patches/torchaudio_melscale_fix.py

  Or manually edit the line in:
    <venv>/lib/pythonX.Y/site-packages/torchaudio/functional/functional.py

  Find:
      if (fb.max(dim=0).values == 0.0).any():
          warnings.warn(...)

  Replace with:
      try:
          if (fb.max(dim=0).values == 0.0).any():
              warnings.warn(...)
      except RuntimeError:
          pass  # skip when tensors are on meta device
"""

import sys
import pathlib
import site

def apply():
    # Find the torchaudio functional.py across all site-packages
    candidates = []
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        p = pathlib.Path(sp) / "torchaudio" / "functional" / "functional.py"
        if p.exists():
            candidates.append(p)

    if not candidates:
        print("ERROR: torchaudio not found in site-packages.")
        sys.exit(1)

    OLD = (
        "    if (fb.max(dim=0).values == 0.0).any():\n"
        "        warnings.warn(\n"
        '            "At least one mel filterbank has all zero values. "\n'
        '            f"The value for `n_mels` ({n_mels}) may be set too high. "\n'
        '            f"Or, the value for `n_freqs` ({n_freqs}) may be set too low."\n'
        "        )"
    )
    NEW = (
        "    try:\n"
        "        if (fb.max(dim=0).values == 0.0).any():\n"
        "            warnings.warn(\n"
        '                "At least one mel filterbank has all zero values. "\n'
        '                f"The value for `n_mels` ({n_mels}) may be set too high. "\n'
        '                f"Or, the value for `n_freqs` ({n_freqs}) may be set too low."\n'
        "            )\n"
        "    except RuntimeError:\n"
        "        pass  # skip check when running on meta device"
    )

    for path in candidates:
        src = path.read_text()
        if NEW.splitlines()[0].strip() in src:
            print(f"Already patched: {path}")
            continue
        if OLD.splitlines()[0].strip() not in src:
            print(f"Pattern not found (different torchaudio version?): {path}")
            continue
        # Do a line-by-line replacement to handle indentation variants
        lines = src.splitlines(keepends=True)
        out = []
        i = 0
        while i < len(lines):
            if "(fb.max(dim=0).values == 0.0).any():" in lines[i]:
                indent = len(lines[i]) - len(lines[i].lstrip())
                sp = " " * indent
                # collect the warnings.warn block
                block = [lines[i]]
                j = i + 1
                while j < len(lines) and lines[j].startswith(sp + " "):
                    block.append(lines[j])
                    j += 1
                out.append(sp + "try:\n")
                for bl in block:
                    out.append("    " + bl)
                out.append(sp + "except RuntimeError:\n")
                out.append(sp + "    pass  # skip check on meta device\n")
                i = j
            else:
                out.append(lines[i])
                i += 1
        path.write_text("".join(out))
        print(f"Patched: {path}")

if __name__ == "__main__":
    apply()
