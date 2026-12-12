# Blind review protocol

Review one image at a time in the local browser interface. A study coordinator
should start the server and give the reviewer the loopback URL. Keep the
repository, private ID mapping, per-sample masks, prediction tables, and
prediction-labeled galleries away from the reviewer.

## Stage A

For each image, choose your interpretation (0–9 or undecidable), optionally
choose a different plausible digit, indicate confidence and unusual
handwriting, and add notes if needed. Click **Save response** before moving on.
Use **Go to next unanswered** to find missing responses. The gallery contains
only images and review IDs. Avoid outside sources or attempts to identify the
images by matching pixels against MNIST.

You can close the browser or stop the server. Restart it from the same
repository and open the same URL to resume. Unsaved edits are discarded.
The progress file is local and should be backed up privately.

After all 114 responses are saved, declare prior exposure to prediction-labeled
examples. Choose **Yes**, **No**, or **Unsure**. Click **Lock Stage A** and
confirm. This freezes both the declaration and Stage A responses and enables
Stage B.

## Stage B

Click **Open Stage B**. For each image, compare the recorded MNIST digit with
your locked interpretation and choose one category.

| Category | Operational definition |
| --- | --- |
| genuinely_ambiguous | Multiple interpretations are plausible and the image supports no clear choice. |
| unusual_but_readable | The handwriting is atypical and the original label is reasonably interpretable. |
| probably_mislabeled | The image appears to represent a different digit with sufficient visual confidence. |
| uncertain | Evidence is insufficient for the other categories. Use this for ordinary readable images and explain why in your notes. |

Disagreement with the recorded label alone does not establish a label error.
Save each response. After all 114 are saved, click **Finalize Stage B** and
then **Download completed annotations**. Keep the downloaded
`completed_annotations.json` and the private local progress file. Return the
export to the coordinator for validation. Keep predictions and labeled
galleries withheld through finalization.

## Limitations

This is a single-reviewer workflow. It cannot establish independent inter-rater
agreement. Prior exposure and subjective handwriting judgments can influence
responses. The server hides protected study data from the browser before the
lock. Someone with access to the project files, original dataset, or prior
evaluation materials can compromise blinding, so provide reviewer access
through the browser only.
