"""Inference service skeleton.

    detector   ONNX Runtime wrapper (pre-processing that matches training, raw-score box choice,
               optional score map, fail-safe error counter)
    gate       the temporal decision: a person is reported when a short run of frames agrees,
               with cheap features that separate people from static look-alikes (I/O free, so the
               same code runs live and in replay)
    service    the loop: frame source -> detector -> gate -> event sink, with shadow mode,
               a kill-switch file and a daily cap
    failover   a controller that decides, once a minute, whether the edge box or the standby
               serves, with fencing epochs and flap damping; dry-run by default

These are the parts of the deployed system that do not depend on our cameras, network or
notification channel. The deployed versions talk to a particular DVR, phone relay and app; those
adapters are not published.
"""
