"""
explainability/gradcam.py  [STAGE 2 -- not wired into main.py yet]

Job (once built): given a cropped fish image + the trained classifier,
produce a heatmap showing which pixels the model actually looked at to
make its species decision. This is your sanity check that the model is
learning real fish features (fins, patterns, body shape) rather than
shortcuts (e.g. "this species is always photographed against a blue
background").

Why this matters for the writeup: without this, you can't honestly claim
the model is doing what you think it's doing. A high accuracy number
alone doesn't prove that -- Grad-CAM is what turns "it works" into
"here's evidence of *why* it works."

This only makes sense to build AFTER classification/classifier.py is out
of placeholder mode and actually fine-tuned on real species data --
Grad-CAM on an untrained/placeholder model isn't meaningful.

Stub for now, per the build order (item 9, after core pipeline + tracking
+ logging are working).
"""


def generate_gradcam(model, crop, class_index, last_conv_layer_name="Conv_1"):
    """
    Input:
        model               : the fine-tuned MobileNetV2 model
        crop                : the cropped fish image (already preprocessed)
        class_index         : the predicted class index to explain
        last_conv_layer_name: MobileNetV2's last conv layer name --
                               "Conv_1" is correct for stock MobileNetV2,
                               double check if you modify the architecture
    Output: a heatmap (numpy array) you can overlay on the original crop
            with cv2.addWeighted, same size as the input image.
    (Not implemented yet -- build this once classifier.py is fine-tuned.)
    """
    raise NotImplementedError(
        "Stage 2 feature -- build after classifier.py is fine-tuned on real species data."
    )