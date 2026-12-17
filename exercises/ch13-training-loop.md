# Chapter 13: The Training Loop: Exercises

Read the chapter online: https://jackluu.io/book/section-4-training/ch13-training-loop/

## Try It

To watch **autograd** on a single number with zero black boxes, `src/examples/ch13_autograd_demo.py` fits `weight * 3.0 = 12.0` starting from `weight = 2.0` (true answer: `4.0`):

```python
for step in range(3):
    output = weight * x
    loss = (output - target) ** 2
    loss.backward()
    print(f"Step {step + 1}: Output={output.item():.2f}, Loss={loss.item():.2f}, Gradient={weight.grad.item():.2f}")
    with torch.no_grad():
        weight -= 0.05 * weight.grad
        weight.grad.zero_()
```

```console
$ python src/examples/ch13_autograd_demo.py
Initial weight: 2.00
Step 1: Output=6.00, Loss=36.00, Gradient=-36.00
Step 2: Output=11.40, Loss=0.36, Gradient=-3.60
Step 3: Output=11.94, Loss=0.00, Gradient=-0.36
Final weight: 4.00
```

Change the starting `weight` in `src/examples/ch13_autograd_demo.py` from `2.0` to `10.0`. Notice how the gradient immediately flips sign from `-36.00` to `+108.00`, pulling `weight` *downward* toward `4.00` instead of pushing it up!

**In Business**
Training and fine-tuning runs are metered per GPU-hour. Watching both the training and validation loss curves tells an AI manager immediately when to stop paying for compute: once validation loss flattens out (or ticks upward while training loss keeps falling), additional steps burn budget and degrade generalization.

**Watch Out**
PyTorch *adds* new gradients onto `.grad` buffers by default (`+=`) instead of overwriting them. Omitting `optimizer.zero_grad()` mixes today's slope with yesterday's stale slopes and sends weights careening off course.

## Check Your Understanding

1. Name the four steps inside every training iteration and state what `loss.backward()` computes.
2. Why does omitting `optimizer.zero_grad()` corrupt weight updates in PyTorch?
3. If training loss falls to `0.40` while unseen validation loss rises from `1.74` to `2.90`, what phenomenon from Chapter 4 is occurring?

## Assignment

**Assignment 13: Shrink the step**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/examples/ch13_autograd_demo.py` unchanged and copy all five printed lines.
2. **Change one number.** Locate `weight -= 0.05 * weight.grad`, replace `0.05` with `0.0003`, and run the script again.
3. **Compare.** Which printed line stayed identical across both runs? After three steps, how close did `Output` get to `12.00` in each run, and is `Loss` still moving in the right direction?
4. **Explain it.** In two or three plain sentences for a manager, explain what choosing an overly tiny learning rate costs an organization paying per training hour.

**Hand in:** both five-line outputs, your answers to step 3, and your explanation.
