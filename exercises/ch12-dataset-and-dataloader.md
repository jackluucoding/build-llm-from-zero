# Chapter 12: Dataset and DataLoader: Exercises

Read the chapter online: https://jackluu.io/book/section-4-training/ch12-dataset-and-dataloader/

## Try It

`src/examples/ch12_batching_demo.py` shrinks the corpus to seven numbers (`[10, 20, 30, 40, 50, 60, 70]`) with `block_size = 3` so every overlapping window prints cleanly:

```python
for i in range(len(data) - block_size):
    x = data[i : i + block_size]
    y = data[i + 1 : i + block_size + 1]
```

```console
$ python src/examples/ch12_batching_demo.py
Data: [10, 20, 30, 40, 50, 60, 70]
Block size: 3

Example 1:
  Input  : [10, 20, 30]
  Target : [20, 30, 40]
Example 2:
  Input  : [20, 30, 40]
  Target : [30, 40, 50]
Example 3:
  Input  : [30, 40, 50]
  Target : [40, 50, 60]
Example 4:
  Input  : [40, 50, 60]
  Target : [50, 60, 70]
```

In `src/examples/ch12_batching_demo.py`, change `block_size = 3` to `block_size = 4` and run again. Notice how valid examples drop from `4` (`7 - 3`) to `3` (`7 - 4`).

**In Business**
Context window size (`block_size`) governs what dependencies an enterprise LLM can connect in a single prompt. If an insurance claims policy spans 20,000 tokens and a deployed model has an 8,192-token window, clauses beyond the window edge vanish completely unless chunked or retrieved properly.

**Watch Out**
Off-by-one errors in `__len__` crash data pipelines at the worst moment: returning `len(self.data) - self.block_size + 1` leaves the final index short of its target character `idx + block_size`, raising an empty slice mismatch on the last batch. Always reserve `len(data) - block_size`.

## Check Your Understanding

1. How many `(input, target)` pairs can a sliding window of `block_size = 100` extract from `1,000` tokens, and why not `901`?
2. Give both the hardware reason and the statistical reason why `batch_size = 32` beats `batch_size = 1`.
3. Why must `shuffle=True` be enabled on `train_loader` when tragedies, comedies, and histories sit sequentially inside one file?

## Discussion Questions

1. Our sliding window (`block_size = 128`) slices strictly by character count without checking scene boundaries, so a single window can end one play and immediately begin another. When an enterprise concatenates thousands of unrelated tickets or contracts into one stream without an explicit end-of-document token, what bad habits can the model learn across document seams?
2. Because adjacent windows overlap by 127 characters, an ordinary sentence in a clean archive enters 128 training windows, whereas a boilerplate legal disclaimer pasted at the bottom of 10,000 forwarded emails enters over a million windows. How can deduplication failures quietly warp what a trained model treats as normal house style?
3. Even when commercial context windows expand from 128 tokens into hundreds of thousands of tokens, every window still imposes a hard cutoff. When designing an assistant over millions of company records, how do you decide which facts belong inside the prompt window versus an external retrieval index?

## Assignment

**Assignment 12: Follow one number**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/examples/ch12_batching_demo.py` unchanged and copy the four printed examples.
2. **Change one number.** Locate `data = torch.tensor([10, 20, 30, 40, 50, 60, 70])`, replace `40` with `99`, and run the script again.
3. **Compare.** In how many examples does `99` appear inside `Input`, and in how many inside `Target`? Did the total count of examples change?
4. **Explain it.** In two or three plain sentences for a manager, explain how a sliding window reuses one document across multiple overlapping training examples.

**Hand in:** both four-example printouts, your answers to step 3, and your explanation.
