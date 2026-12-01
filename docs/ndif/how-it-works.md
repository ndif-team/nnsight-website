# How NDIF works

This walkthrough follows one request from your machine to NDIF and back. Press **Next** to
step through it.

<iframe src="../assets/how-ndif-works.html" title="How NDIF serves white-box inference" loading="lazy" style="width: 100%; height: 640px; border: 1px solid var(--md-default-fg-color--lightest); border-radius: 6px;"></iframe>

[Open the walkthrough in its own tab](assets/how-ndif-works.html){ target="_blank" }

## In short

1. nnsight sends the lines of your block, the outside values they use, and the name of the
   model.
2. NDIF checks your API key and your nnsight version, and puts the request in a queue.
3. Each model has its own line. Requests from everyone wait in it, in the order they arrived.
4. A loaded copy of the model takes one request at a time and runs your block in step with its
   forward pass, on the real activations.
5. The values you saved are sent back to your variables. Every other value is dropped.
6. When the line for a model is slow, NDIF loads another copy of it. When your model has no
   copy at all, NDIF finds GPUs for it and loads it before your request joins the line, moving
   other models off the GPUs if it has to.

[Running jobs](jobs.md) lists the status you see at each of these steps, and
[Models](models.md) covers what happens when a model has to be loaded.
