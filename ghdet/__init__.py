"""ghdet: person (and vehicle) detection for an unattended greenhouse.

Pipeline, in the order it is used:

    detect_batch   run a D-FINE model over a list of frames, write one JSON line per frame
                   (the COCO teacher over the whole archive, or our own two-class student)
    dataset        teacher records -> leak-free train/val/test split with pseudo-labels,
                   static-clutter hard negatives and human labels
    train          fine-tune D-FINE-M on that split (class rows copied from the COCO head)
    export_onnx    checkpoint -> ONNX, checked against PyTorch
    metrics        threshold-free comparison: AUC, recall at equal false-positive rate,
                   near-duplicate cluster weights, the seed-spread rule, paired flips
    evaluate       the comparison tables from scored files
    calibrate      equal-false-positive quantile map from one model's scores to another's
    serve/         inference service skeleton: ONNX detector, temporal gate, event loop, failover

Data formats are described in README.md. Nothing here knows about a particular site.
"""
__version__ = "2.0.0"
