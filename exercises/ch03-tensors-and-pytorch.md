# Chapter 3: Tensors and PyTorch: Exercises

Read the chapter online: https://jackluu.io/book/section-1-foundations/ch03-tensors-and-pytorch/

## Try It

In `src/ch02_tensors.py`, change `logits = torch.tensor([1.0, 2.0, 3.0])` to `[1.0, 2.0, 10.0]` and re-run. Because softmax exponentiates each score (`exp(10)` dwarfs `exp(2)`), the top candidate captures over 99.9% of the probability mass while the total still sums to `1.0000`.

**In Business**
When a retail bank scores 50,000 customer transactions for fraud or drafts replies in a house-style assistant, records never move through the model one customer at a time. Packing batches into 3D tensors lets batched matrix multiplication evaluate thousands of cases simultaneously on ordinary hardware.

**Watch Out**
Shape mismatches are the single most informative error in deep learning. Attempting `(3, 4) @ (5, 6)` raises a `RuntimeError` immediately because `4` and `5` disagree. Whenever a neural network misbehaves, write down `(B, T, C)` shapes on paper before reading anything else.

## Check Your Understanding

1. What does a tensor shape of `(32, 128, 128)` mean in `(B, T, C)` terms?
2. If you multiply a `(4, 10, 64)` tensor by a `(64, 16)` matrix, what shape comes out, and why?
3. Why can raw scores not be interpreted directly as probabilities before applying softmax?

## Discussion Questions

1. A `(32, 128, 128)` tensor stores plain numbers with zero human column headers such as "politeness" or "topic." If nobody labels what each of the 128 channels stands for, where does useful structure inside those channels come from, and why is auditing a single channel in isolation rarely enough to explain a model's behavior?
2. Softmax forces every vector of candidate scores to sum to `1.0` even when every raw logit is poor, such as `[-50.0, -51.0, -52.0]`. When a language model encounters an unfamiliar domain, how can forcing probabilities to total 100% mislead a downstream workflow that treats a high softmax share as genuine certainty?
3. Batched matrix multiplication evaluates dozens or thousands of customer records simultaneously for hardware efficiency. In regulated workflows such as credit or compliance review, what engineering checks verify that batching never allows one customer's data to leak into another row's prediction?

## Assignment

**Assignment 3: One number, new shape**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/ch02_tensors.py` unchanged and copy the line starting with `3D matmul:`.
2. **Change one number.** Find `W = torch.randn(8, 4)`, change `4` to `6` (`W = torch.randn(8, 6)`), and run the script again.
3. **Compare.** Which numbers on the `3D matmul:` line changed, and which stayed fixed? How many numbers now describe each token in `y`?
4. **Explain it.** In two or three plain sentences for a manager, explain what the weight matrix changed about the data and why the batch and sequence lengths stayed untouched.

**Hand in:** both `3D matmul:` lines, your answers to step 3, and your explanation.
