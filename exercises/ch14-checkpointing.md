# Chapter 14: Checkpointing: Exercises

Read the chapter online: https://jackluu.io/book/section-4-training/ch14-checkpointing/

## Try It

`src/examples/ch14_inspect_checkpoint.py` peeks directly inside `checkpoints/model.pt` in four lines without even constructing a `GPT` class:

```python
checkpoint_path = Path(__file__).resolve().parents[2] / "checkpoints" / "model.pt"
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
print("Keys in checkpoint:", list(checkpoint.keys()))
print("Training step:", checkpoint.get("step"))
```

```console
$ python src/examples/ch14_inspect_checkpoint.py
Keys in checkpoint: ['model_state', 'gpt_cfg', 'step', 'val_loss']
Training step: 3000
```

**Watch Out**
Forgetting `model.eval()` after `load_state_dict` leaves `10%` random dropout active during generation, injecting needless jitter into every prediction and breaking reproducibility even under greedy decoding! Also note a key cybersecurity rule: standard `torch.load(..., weights_only=False)` uses Python's `pickle` serializer, which can execute arbitrary code inside untrusted files; in production, load external weights only from verified sources or `safetensors` files.

## Check Your Understanding

1. Why does `load_state_dict` fail if you try to pour a 4-layer checkpoint into a freshly constructed 6-layer `GPT` skeleton?
2. What bug appears at generation time if a developer forgets to call `model.eval()` after loading weights?
3. Roughly how many megabytes or gigabytes on disk do `1,000,000,000` (1 billion) float32 weights require at 4 bytes per weight?

## Discussion Questions

1. A `4.18 MB` checkpoint holds `824,832` weight numbers and zero text files, yet an overtrained model can sometimes recite verbatim passages from its training archive when prompted. If your company shares a fine-tuned checkpoint file with an outside vendor, what privacy or confidentiality risks can travel inside the weights even though the raw documents stayed behind?
2. Standard Python `pickle` serialization (`weights_only=False`) can execute arbitrary code embedded inside a malicious file upon loading. What security and governance controls (such as safe tensor formats, checksum verification, and isolated staging) should an IT organization enforce before loading third-party checkpoints?
3. Overwriting a single `model.pt` file at the end of training discards every intermediate milestone. During a multi-day training run where corrupted batches or gradient spikes can appear midway, what checkpoint retention policy protects both model quality and compute budget?

## Assignment

**Assignment 14: Open the save file**

**About 15 minutes. You change one word and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/examples/ch14_inspect_checkpoint.py` unchanged and copy both printed lines.
2. **Change one word.** Locate `print("Training step:", checkpoint.get("step"))`, replace `"step"` with `"gpt_cfg"`, and run the script again.
3. **Compare.** What structure prints after `Training step:` now? Match its fields against `4 layers, 128 embd, 4 heads` and name the remaining three hyperparameters you recognize from earlier chapters.
4. **Explain it.** In two or three plain sentences for a manager, explain why a deployment file must bundle this architectural blueprint alongside the learned weights.

**Hand in:** both outputs, your answers to step 3, and your explanation.
